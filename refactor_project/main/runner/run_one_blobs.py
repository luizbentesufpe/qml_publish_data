from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from refactor_project.data.blobs import _feature_names, load_blobs_pool
from refactor_project.data.util import (
    _make_search_splits_from_train_all,
    nested_cv_eval_fixed_arch,
    split_holdout,
)
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.model.arch_search import run_arch_search_end2end
from refactor_project.model.arch_train import train_final_model_end2end
from refactor_project.model.math.cost import measure_cost_from_arch
from refactor_project.model.util.util import make_cfg_for_qubits
from refactor_project.util.util import Logger, dump_run_metadata, set_seeds


def _run_one_seed_blobs(
    seed: int,
    nq: int,
    sc_name: str,
    sc_tag: str,
    cfg_base,
    sc_dir: Path,
    PERCENT_SEARCH: int,
    PERCENT_EVAL: int,
    n_features: int = 2,
    cluster_std: float = 1.0,
    data_dir: str = "data",
) -> Dict[str, Any]:
    """
    Executa um run completo (search → nested CV → holdout) para
    uma combinação (seed, nq) do dataset Blobs.

    Diferente dos demais runners: n_features e cluster_std NÃO fazem
    parte de cfg_base/Config (apply_overrides é estrito e rejeita
    chaves que não são campos reais de Config) — são passados aqui
    como parâmetros explícitos, lidos pelo main_blobs.py direto do
    dict do cenário (chaves "n_features"/"cluster_std", irmãs de
    "overrides", não dentro dele). Isso permite que o mesmo runner
    sirva tanto os cenários S0-S4 (2D) quanto os cenários de alta
    dimensionalidade (bl_hd_d4, bl_hd_d8, bl_hd_d16, bl_hd_d32).
    """

    DEVICE = "cpu"
    set_seeds(seed)

    n_features = int(n_features)
    cluster_std = float(cluster_std)
    FEATURE_NAMES: List[str] = _feature_names(n_features)

    nq_dir = sc_dir / f"nq{nq}" / f"seed{seed}"
    nq_dir.mkdir(parents=True, exist_ok=True)
    nq_logger = Logger(nq_dir / "logs")

    noise_dir = nq_dir / "noise"
    noise_dir.mkdir(parents=True, exist_ok=True)
    noise_logger = Logger(noise_dir / "logs")

    # ── Dados completos (PERCENT_EVAL) → holdout ──────────────────────────
    X_full, Y_full = load_blobs_pool(
        cfg_base,
        percent_total=int(PERCENT_EVAL),
        seed=int(seed),
        n_features=n_features,
        cluster_std=cluster_std,
        data_dir=data_dir,
    )
    tr_idx, ho_idx = split_holdout(
        X_full,
        Y_full,
        frac=float(cfg_base.holdout_frac),
        seed=seed,
    )
    X_train_all, Y_train_all = X_full[tr_idx], Y_full[tr_idx]
    X_holdout, Y_holdout = X_full[ho_idx], Y_full[ho_idx]

    # ── Dados reduzidos (PERCENT_SEARCH) — sem tocar no holdout ──────────
    (XtrS, YtrS), (XvaS, YvaS) = _make_search_splits_from_train_all(
        X_train_all,
        Y_train_all,
        percent_search=int(PERCENT_SEARCH),
        seed=int(seed),
        val_frac=float(getattr(cfg_base, "val_frac_search", 0.40)),
    )
    in_dim = int(XtrS.shape[1])  # == n_features

    # ── Config por nq ─────────────────────────────────────────────────────
    cfg_nq = make_cfg_for_qubits(cfg_base, int(nq), n_train=len(XtrS), in_dim=in_dim)

    cfg_nq.use_patch_bank = False
    cfg_nq.feature_bank_update = "none"
    cfg_nq.feature_bank_size = in_dim
    cfg_nq.feature_bank_min_size = in_dim
    cfg_nq.feature_bank_schedule = (in_dim,)
    cfg_nq.feature_bank_decay_enabled = False

    cfg_nq.start_qubits = int(nq)
    cfg_nq.min_qubits = max(4, int(nq) - 2)
    cfg_nq.max_qubits = min(10, int(nq) + 2)

    for attr in [
        "feature_bank_size",
        "n_features",
        "in_dim",
        "d_in",
        "input_dim",
        "n_inputs",
    ]:
        if hasattr(cfg_nq, attr):
            setattr(cfg_nq, attr, in_dim)

    dump_run_metadata(
        nq_logger,
        cfg_nq,
        extra={
            "scenario": sc_name,
            "seed": seed,
            "n_qubits": int(nq),
            "dataset": "blobs",
            "in_dim": in_dim,
            "feature_names": FEATURE_NAMES,
            "percent_search": PERCENT_SEARCH,
            "percent_eval": PERCENT_EVAL,
            "n_features_requested": n_features,
            "cluster_std": cluster_std,
        },
    )

    # ── RL Search ─────────────────────────────────────────────────────────
    arch_mat, best_nq, best_proxy = run_arch_search_end2end(
        XtrS,
        YtrS,
        XvaS,
        YvaS,
        cfg=cfg_nq,
        logger=nq_logger,
        seed=seed,
        device=DEVICE,
    )
    arch_mat = sanitize_architecture(arch_mat, int(best_nq))

    # ── Nested CV em TRAIN_ALL ────────────────────────────────────────────
    nested = nested_cv_eval_fixed_arch(
        arch_mat,
        X_train_all,
        Y_train_all,
        cfg=cfg_nq,
        n_qubits=int(best_nq),
        logger=nq_logger,
        seed=seed,
        device=DEVICE,
    )

    # ── Final holdout ─────────────────────────────────────────────────────
    auc_ho, sens_ho, thr_ho, acc_ho, f1_ho = train_final_model_end2end(
        arch_mat,
        int(best_nq),
        X_train_all,
        Y_train_all,
        X_holdout,
        Y_holdout,
        cfg_nq,
        nq_logger,
        device=DEVICE,
        noise=False,
    )

    # ── Final holdout (com ruído) ──────────────────────────────────────────
    auc_with_noise, sens_with_noise, thr_with_noise, acc_with_noise, f1_with_noise = train_final_model_end2end(
        arch_mat,
        int(best_nq),
        X_train_all,
        Y_train_all,
        X_holdout,
        Y_holdout,
        cfg_nq,
        noise_logger,
        device=DEVICE,
        noise=True,
    )

    # ── Lê α/β do logger isolado por seed ──────────────────────────────────
    _alpha_final: Optional[List[float]] = None
    _beta_final: Optional[List[float]] = None
    try:
        _pt_path = nq_dir / "logs" / "enc_params_final.pt"
        if _pt_path.exists():
            _enc = torch.load(str(_pt_path), map_location="cpu", weights_only=False)
            _a = _enc.get("alpha", None)
            _b = _enc.get("beta", None)
            if _a is not None:
                _alpha_final = np.asarray(_a).flatten().tolist()
                _beta_final = np.asarray(_b).flatten().tolist()
    except Exception as _e:
        nq_logger.log_to_file("enc_params", f"[WARN] could not load enc_params: {_e}")

    # ── Custo (tape-based) ────────────────────────────────────────────────
    X_ref = X_train_all[: max(64, int(cfg_nq.cost_measure_samples))]
    cost_obj = measure_cost_from_arch(arch_mat, int(best_nq), cfg_nq, X_ref, seed=seed)
    cost = float(cost_obj["cost"])
    perf = 0.5 * (nested["auc_mean"] + nested["sens_mean"])

    return {
        "seed": int(seed),
        "nq": int(nq),
        "best_nq": int(best_nq),
        "best_proxy_rl": (None if best_proxy is None else float(best_proxy)),
        "arch_mat": arch_mat.cpu().numpy().tolist(),
        "nested_cv": nested,
        "holdout": {
            "thr_star": float(thr_ho),
            "auc": float(auc_ho),
            "sens@thr*": float(sens_ho),
            "acc": float(acc_ho),
            "f1": float(f1_ho),
        },
        "holdout_noisy": {
            "thr_star": float(thr_with_noise),
            "auc": float(auc_with_noise),
            "sens@thr*": float(sens_with_noise),
            "acc": float(acc_with_noise),
            "f1": float(f1_with_noise),
            "noise_p": float(getattr(cfg_nq, "noise_p", 0.01)),
        },
        "perf": float(perf),
        "cost": float(cost),
        "measured_cost": cost_obj,
        "budgets": {
            "ENC": int(cfg_nq.ENC_budget),
            "ROT": int(cfg_nq.ROT_budget),
            "CNOT": int(cfg_nq.CNOT_budget),
        },
        "enc_params": {
            "alpha": _alpha_final,
            "beta": _beta_final,
            "mode": str(getattr(cfg_nq, "enc_affine_mode", "per_feature")),
            "feature_names": FEATURE_NAMES,
        },
        "n_features": n_features,
        "cluster_std": cluster_std,
    }
