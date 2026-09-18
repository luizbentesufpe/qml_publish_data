"""
v2 — modificações:
  1. N_SAMPLES: 600 → 1500 (melhor convergência do inner_train)
  2. N_FEATURES: 28 → 14 (12 ruído + 2 disc — menos competição nos αᵢ)
  3. ENC_budget: 28 → 14, ROT_budget: 56 → 28 (proporcional)
  4. check_hcausal: adiciona critério relaxado (≥1 de 2) e critério 4/5
  5. summary_hcausal.txt: reporta os três critérios

causal_experiment.py
====================
Validação causal da Assumption 1 (Proposição 1 — §2.3.3).

Objetivo
--------
Transformar a evidência do BC Wisconsin de *correlacional* para *causal*:
construir um dataset sintético onde a função discriminativa ótima depende
exclusivamente de duas features conhecidas (x1, x7), verificando se o agente
RL-QAS recupera essa estrutura via os ganhos α_i aprendidos.

Dataset sintético
-----------------
  x1, x7  ~ Uniform[-1, 1]   (features discriminativas — conhecidas a priori)
  xj       ~ Normal(0, 1)    j ∉ {1, 7}  (26 features de ruído)
  y        = 1[ sin(ω* x1) + sin(ω* x7) > 0 ],   ω* = 2.3

  ω*/π = 0.732... ∉ ℤ  →  Assumption 1 é satisfeita por construção.

Hipótese causal (H_causal)
--------------------------
  α_i(x1), α_i(x7)  >>  média(α_i(xj), j ∉ {1,7})   em todos os 5 seeds

Critério de sucesso
-------------------
  α_i(x1) > μ + 2σ   E   α_i(x7) > μ + 2σ
  onde μ, σ = média e desvio padrão de {α_i(xj), j ∉ {1,7}}
  Condição satisfeita em todos os 5 seeds.
  AUC holdout (S1) ≥ 0.90.

Cenários
--------
  S0: encoding fixo (α=1.0 congelado)           — baseline
  S1: encoding treinável (α_i, β_i per-feature) — hipótese principal
  S2: S1 + Youden threshold
  S3: S2 + hard budget                           — cenário completo

  S4 (focal loss) NÃO incluído — sem ganho consistente na ablation principal.

Uso
---
  cd refactor_project/
  python ../causal_experiment.py              # publicação (5 seeds)
  python ../causal_experiment.py --debug      # debug (1 seed, 1 episódio)
  python ../causal_experiment.py --out-dir resultados/causal

Saída
-----
  causal_out/
    results_causal.json          — resultados completos por seed/cenário
    alpha_table.csv              — α_i por feature × seed × cenário
    summary_hcausal.txt          — veredicto da hipótese causal
    alpha_heatmap_S1.png         — heatmap α_i (S1) por feature × seed
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

# ── terceiros ─────────────────────────────────────────────────────────────────
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import Parallel, delayed
import torch
from torch import multiprocessing

# ── projeto (mesmo sys.path do main_breast_cancer.py) ────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "refactor_project"))

from refactor_project.config.config import Config
from refactor_project.config.config_debug import ConfigDebug
from refactor_project.config.util import apply_overrides, scenario_tag
from refactor_project.data.util import (
    _make_search_splits_from_train_all,
    nested_cv_eval_fixed_arch,
    split_holdout,
)
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.model.arch_search import run_arch_search_end2end
from refactor_project.model.arch_train import train_final_model_end2end
from refactor_project.model.math.ci import mean_ci_bootstrap
from refactor_project.model.math.cost import measure_cost_from_arch
from refactor_project.model.util.util import make_cfg_for_qubits
from refactor_project.util.util import Logger, dump_run_metadata, set_seeds

# ══════════════════════════════════════════════════════════════════════════════
# DATASET SINTÉTICO
# ══════════════════════════════════════════════════════════════════════════════

OMEGA_STAR = 2.3  # ω* — irracional × π: ω*/π = 0.7321 ∉ ℤ
N_FEATURES = 14  # v2: reduzido de 28 para 12 features de ruído + 2 disc
DISC_IDX = (0, 6)  # índices 0-based de x1 e x7 (0-indexed)
N_SAMPLES = 1500  # v2: aumentado de 600 para melhor convergência do inner_train

FEATURE_NAMES = [f"x{i + 1}" for i in range(N_FEATURES)]  # x1 … x28


def make_causal_dataset(
    seed: int,
    n_samples: int = N_SAMPLES,
    omega_star: float = OMEGA_STAR,
    disc_idx: Tuple[int, int] = DISC_IDX,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera o dataset sintético causal.

    Features discriminativas: x_{disc_idx[0]+1}, x_{disc_idx[1]+1} ~ U[-1, 1]
    Features de ruído:        restantes ~ N(0, 1)
    Rótulo: y = 1[ sin(ω* x_d1) + sin(ω* x_d2) > 0 ]

    Retorna
    -------
    X : (n_samples, N_FEATURES) float32  — features normalizadas (StandardScaler)
    Y : (n_samples, 1)          float32  — labels 0.0 / 1.0
    """
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)

    X = rng.standard_normal((n_samples, N_FEATURES)).astype(np.float32)
    d1, d2 = disc_idx
    X[:, d1] = rng.uniform(-1, 1, n_samples).astype(np.float32)
    X[:, d2] = rng.uniform(-1, 1, n_samples).astype(np.float32)

    y_raw = (np.sin(omega_star * X[:, d1]) + np.sin(omega_star * X[:, d2]) > 0).astype(np.float32)

    # Balanceamento aproximado — verifica
    n_pos = int(y_raw.sum())
    n_neg = n_samples - n_pos
    balance = n_pos / n_samples

    # normaliza X
    X = StandardScaler().fit_transform(X).astype(np.float32)
    Y = y_raw.reshape(-1, 1)

    # shuffle determinístico
    idx = rng.permutation(n_samples)
    return X[idx], Y[idx], balance, n_pos, n_neg


# ══════════════════════════════════════════════════════════════════════════════
# CENÁRIOS  (S0 → S3, sem S4)
# ══════════════════════════════════════════════════════════════════════════════

_CAUSAL_BASE: Dict[str, Any] = {
    "use_patch_bank": False,
    "patch_bank_compact_features": False,
    "feature_bank_update": "none",
    "feature_bank_decay_enabled": False,
    "enc_affine_mode": "per_feature",
    "enc_alpha_init": 0.5,
    "enc_beta_init": 0.0,
    "enc_beta_max": 1.0,
    # 28 features — mesmo budget que HIGGS (d=28)
    "feature_bank_size": N_FEATURES,
    "feature_bank_min_size": N_FEATURES,
    "feature_bank_schedule": (N_FEATURES,),
    "CNOT_budget": 8,
    "ENC_budget": 14,  # v2: 1 gate ENC por feature (14 features — K_i=1 suficiente)
    "ROT_budget": 28,  # v2: ajustado proporcionalmente
}

CAUSAL_SCENARIOS: List[Dict[str, Any]] = [
    # ── S0: encoding fixo ────────────────────────────────────────────────────
    {
        "name": "causal_s0_enc_fixo",
        "notes": (
            "Baseline: encoding fixo α=1.0 congelado. "
            "Prediction: AUC baixa — ω*/π ∉ ℤ por construção."
        ),
        "overrides": {
            **_CAUSAL_BASE,
            "freeze_enc_params": True,
            "enc_alpha_init": 1.0,
            "use_focal": False,
            "hard_block_budget": False,
            "thr_mode": "hard",
            "thr_policy": "youden",
        },
    },
    # ── S1: encoding treinável ───────────────────────────────────────────────
    {
        "name": "causal_s1_enc_treinavel",
        "notes": (
            "S0 + encoding treinável (α_i, β_i per-feature). "
            "Hipótese causal: α(x1) e α(x7) >> demais em todos os seeds. "
            "K_i=1 suficiente — Proposição 1(b)."
        ),
        "overrides": {
            **_CAUSAL_BASE,
            "freeze_enc_params": False,
            "use_focal": False,
            "hard_block_budget": False,
            "thr_mode": "hard",
            "thr_policy": "youden",
        },
    },
    # ── S2: + Youden threshold ───────────────────────────────────────────────
    {
        "name": "causal_s2_youden",
        "notes": "S1 + threshold soft Youden J.",
        "overrides": {
            **_CAUSAL_BASE,
            "freeze_enc_params": False,
            "use_focal": False,
            "hard_block_budget": False,
            "thr_mode": "soft",
            "thr_policy": "youden",
        },
    },
    # ── S3: + hard budget ────────────────────────────────────────────────────
    {
        "name": "causal_s3_hard_budget",
        "notes": (
            "S2 + hard budget blocking. "
            "Corolário (c): sob budget, encoding treinável com K_i=1 é "
            "necessário e suficiente."
        ),
        "overrides": {
            **_CAUSAL_BASE,
            "freeze_enc_params": False,
            "use_focal": False,
            "hard_block_budget": True,
            "thr_mode": "soft",
            "thr_policy": "youden",
        },
    },
    # S4 (focal loss) NÃO incluído — sem ganho consistente na ablation principal
    # (melhora em 3/9, piora em 2/9, empate em 4/9; HIGGS −0.024 AUC)
]

# ══════════════════════════════════════════════════════════════════════════════
# RUNNER POR SEED
# ══════════════════════════════════════════════════════════════════════════════


def _run_one_seed_causal(
    seed: int,
    nq: int,
    sc_name: str,
    sc_tag: str,
    cfg_base,
    sc_dir: Path,
    PERCENT_SEARCH: int,
    PERCENT_EVAL: int,
) -> Dict[str, Any]:
    """
    Executa search → nested CV → holdout para uma combinação (seed, nq)
    no dataset causal sintético.

    Segue o mesmo padrão de _run_one_seed_breast_cancer — apenas o
    carregamento de dados é diferente (make_causal_dataset em vez de
    load_breast_cancer_pool).
    """
    DEVICE = "cpu"
    set_seeds(seed)

    nq_dir = sc_dir / f"nq{nq}" / f"seed{seed}"
    nq_dir.mkdir(parents=True, exist_ok=True)
    nq_logger = Logger(nq_dir / "logs")

    # ── Dataset causal ────────────────────────────────────────────────────────
    X_full, Y_full, balance, n_pos, n_neg = make_causal_dataset(seed=seed, n_samples=N_SAMPLES)

    nq_logger.log_to_file(
        "data",
        f"[CAUSAL] seed={seed} n={len(X_full)} "
        f"pos={n_pos} neg={n_neg} balance={balance:.3f} "
        f"omega_star={OMEGA_STAR} disc_idx={DISC_IDX}",
    )

    # ── Holdout estratificado 80/20 ───────────────────────────────────────────
    tr_idx, ho_idx = split_holdout(
        X_full,
        Y_full,
        frac=float(cfg_base.holdout_frac),
        seed=seed,
    )
    X_train_all, Y_train_all = X_full[tr_idx], Y_full[tr_idx]
    X_holdout, Y_holdout = X_full[ho_idx], Y_full[ho_idx]

    # ── Search splits ─────────────────────────────────────────────────────────
    (XtrS, YtrS), (XvaS, YvaS) = _make_search_splits_from_train_all(
        X_train_all,
        Y_train_all,
        percent_search=int(PERCENT_SEARCH),
        seed=int(seed),
        val_frac=float(getattr(cfg_base, "val_frac_search", 0.40)),
    )
    in_dim = int(XtrS.shape[1])  # 28

    # ── Config por nq ─────────────────────────────────────────────────────────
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

    for attr in ["feature_bank_size", "n_features", "in_dim", "d_in", "input_dim", "n_inputs"]:
        if hasattr(cfg_nq, attr):
            setattr(cfg_nq, attr, in_dim)

    dump_run_metadata(
        nq_logger,
        cfg_nq,
        extra={
            "scenario": sc_name,
            "seed": seed,
            "n_qubits": int(nq),
            "dataset": "causal_synthetic",
            "in_dim": in_dim,
            "feature_names": FEATURE_NAMES,
            "omega_star": OMEGA_STAR,
            "disc_idx": list(DISC_IDX),
            "disc_features": [FEATURE_NAMES[i] for i in DISC_IDX],
            "n_samples": N_SAMPLES,
            "percent_search": PERCENT_SEARCH,
            "percent_eval": PERCENT_EVAL,
        },
    )

    # ── RL Search ─────────────────────────────────────────────────────────────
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

    # ── Nested CV ─────────────────────────────────────────────────────────────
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

    # ── Final holdout ─────────────────────────────────────────────────────────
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

    # ── Lê α_i do enc_params_final.pt ────────────────────────────────────────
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

    # ── Custo ─────────────────────────────────────────────────────────────────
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
        "perf": float(perf),
        "cost": float(cost),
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
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISE DA HIPÓTESE CAUSAL
# ══════════════════════════════════════════════════════════════════════════════


def check_hcausal(
    alpha_per_seed: List[np.ndarray],
    disc_idx: Tuple[int, int] = DISC_IDX,
    z_thresh: float = 2.0,
) -> Dict[str, Any]:
    """
    Verifica H_causal: α_i(x_d1) e α_i(x_d2) > μ + z*σ em todos os seeds.

    Retorna dict com veredicto, estatísticas por seed e sumário.
    """
    d1, d2 = disc_idx
    results_per_seed = []
    n_pass = 0

    for s, alpha in enumerate(alpha_per_seed):
        alpha = np.asarray(alpha, dtype=np.float64)
        noise_idx = [i for i in range(len(alpha)) if i not in disc_idx]
        noise_vals = alpha[noise_idx]

        mu = float(noise_vals.mean())
        sigma = float(noise_vals.std())
        thr = mu + z_thresh * sigma

        a_d1 = float(alpha[d1])
        a_d2 = float(alpha[d2])

        pass_d1 = a_d1 > thr
        pass_d2 = a_d2 > thr
        passes = pass_d1 and pass_d2
        if passes:
            n_pass += 1

        results_per_seed.append(
            {
                "seed": s,
                "alpha_d1": a_d1,
                "alpha_d2": a_d2,
                "noise_mu": mu,
                "noise_sigma": sigma,
                "threshold": thr,
                "z_d1": (a_d1 - mu) / (sigma + 1e-9),
                "z_d2": (a_d2 - mu) / (sigma + 1e-9),
                "pass_d1": bool(pass_d1),
                "pass_d2": bool(pass_d2),
                "passes": bool(passes),
            }
        )

    n_seeds = len(alpha_per_seed)
    verified = n_pass == n_seeds

    # Critério relaxado: pelo menos UMA das duas features discriminativas
    # acima de z_thresh em cada seed (captura redundância parcial)
    n_pass_relaxed = sum(1 for r in results_per_seed if r["pass_d1"] or r["pass_d2"])
    verified_relaxed = n_pass_relaxed == n_seeds

    # Critério 4/5: pelo menos 4 seeds com ambas as features acima de z_thresh
    verified_4of5 = n_pass >= (n_seeds - 1) and n_seeds >= 5

    return {
        "verified": verified,
        "verified_relaxed": verified_relaxed,
        "verified_4of5": verified_4of5,
        "n_pass": n_pass,
        "n_pass_relaxed": n_pass_relaxed,
        "n_seeds": n_seeds,
        "pass_rate": n_pass / n_seeds if n_seeds > 0 else 0.0,
        "pass_rate_relaxed": n_pass_relaxed / n_seeds if n_seeds > 0 else 0.0,
        "z_threshold": z_thresh,
        "disc_features": [FEATURE_NAMES[d1], FEATURE_NAMES[d2]],
        "results_per_seed": results_per_seed,
        "verdict": (
            f"H_causal VERIFICADA (critério estrito): {n_pass}/{n_seeds} seeds com "
            f"AMBAS α(x{d1 + 1}) e α(x{d2 + 1}) > μ + {z_thresh}σ"
            if verified
            else f"H_causal NÃO verificada (critério estrito): {n_pass}/{n_seeds} seeds. "
            f"Critério relaxado (pelo menos 1 das 2): {n_pass_relaxed}/{n_seeds} seeds."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# FIGURAS
# ══════════════════════════════════════════════════════════════════════════════


def plot_alpha_heatmap(
    alpha_matrix: np.ndarray,
    sc_name: str,
    out_path: str,
    disc_idx: Tuple[int, int] = DISC_IDX,
) -> None:
    """
    Heatmap α_i: eixo x = features (x1…x28), eixo y = seeds.
    Features discriminativas destacadas com borda vermelha.
    """
    fig, ax = plt.subplots(figsize=(16, 4))
    im = ax.imshow(alpha_matrix, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="α_i (softplus)")

    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels(FEATURE_NAMES, rotation=90, fontsize=7)
    ax.set_yticks(range(alpha_matrix.shape[0]))
    ax.set_yticklabels([f"seed {i}" for i in range(alpha_matrix.shape[0])])
    ax.set_title(
        f"α_i por feature × seed — {sc_name}\n"
        f"Features discriminativas: {FEATURE_NAMES[disc_idx[0]]} e "
        f"{FEATURE_NAMES[disc_idx[1]]} (destacadas)",
        fontsize=11,
    )

    # Destaca colunas discriminativas
    for d in disc_idx:
        for s in range(alpha_matrix.shape[0]):
            ax.add_patch(
                plt.Rectangle(
                    (d - 0.5, s - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="red",
                    linewidth=2.5,
                )
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_alpha_bars(
    alpha_matrix: np.ndarray,
    sc_name: str,
    out_path: str,
    disc_idx: Tuple[int, int] = DISC_IDX,
) -> None:
    """
    Barplot α_i médio ± std por feature.
    Features discriminativas em vermelho, ruído em cinza.
    """
    mu = alpha_matrix.mean(axis=0)
    std = alpha_matrix.std(axis=0)

    colors = ["#e74c3c" if i in disc_idx else "#95a5a6" for i in range(N_FEATURES)]

    fig, ax = plt.subplots(figsize=(16, 4))
    ax.bar(
        range(N_FEATURES), mu, yerr=std, color=colors, capsize=3, edgecolor="white", linewidth=0.5
    )
    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels(FEATURE_NAMES, rotation=90, fontsize=7)
    ax.set_ylabel("α_i médio (± std, 5 seeds)")
    ax.set_title(
        f"α_i convergido — {sc_name}  |  "
        f"vermelho = features discriminativas "
        f"({FEATURE_NAMES[disc_idx[0]]}, {FEATURE_NAMES[disc_idx[1]]})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════


def main(DEBUG: bool = False, out_dir: str = "causal_out_1") -> None:
    print(f"\n{'=' * 68}")
    print("  EXPERIMENTO CAUSAL — Validação da Assumption 1 (Proposição 1)")
    print(f"  ω* = {OMEGA_STAR}  (ω*/π = {OMEGA_STAR / np.pi:.4f} ∉ ℤ)")
    print(f"  Features discriminativas: {[FEATURE_NAMES[i] for i in DISC_IDX]}")
    print(
        f"  Features de ruído: {N_FEATURES - 2} (x_j ~ N(0,1), j ∉ {set(i + 1 for i in DISC_IDX)})"
    )
    print("  Cenários: S0, S1, S2, S3  (S4 excluído — sem ganho consistente)")
    mode_str = "DEBUG" if DEBUG else "PUBLICAÇÃO"
    print(f"  Modo: {mode_str}")
    print(f"{'=' * 68}\n")

    if DEBUG:
        cfg0 = ConfigDebug()
        SEEDS = [0]
    else:
        cfg0 = Config()
        SEEDS = [0, 1, 2, 3, 4]

    root_out = Path(out_dir)
    root_out.mkdir(parents=True, exist_ok=True)

    QUBITS_LIST = [4, 6]
    PERCENT_SEARCH = int(cfg0.percent_search)
    PERCENT_EVAL = int(cfg0.percent_eval)

    # Verifica dataset sintético antes de iniciar
    print("[INFO] Verificando dataset sintético ...")
    X_chk, Y_chk, bal, np_, nn_ = make_causal_dataset(seed=0)
    print(
        f"[INFO] OK: {len(X_chk)} amostras | "
        f"pos={np_} neg={nn_} balance={bal:.3f} | "
        f"features={X_chk.shape[1]} | "
        f"disc={[FEATURE_NAMES[i] for i in DISC_IDX]}"
    )

    all_scenarios_summary = []

    # CSV α por feature (todas as seeds × cenários)
    alpha_csv_path = root_out / "alpha_table.csv"
    with open(alpha_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["scenario", "seed", "nq"] + FEATURE_NAMES + ["auc_holdout"]
        w.writerow(header)

    # ── Loop de cenários ──────────────────────────────────────────────────────
    for sc in CAUSAL_SCENARIOS:
        sc_name = str(sc["name"])
        sc_over = dict(sc.get("overrides", {}))
        sc_tag_ = scenario_tag(sc_name)
        sc_note = str(sc.get("notes", ""))

        print(f"\n{'─' * 68}")
        print(f"  Cenário: {sc_name}  [{sc_tag_}]")
        print(f"  {sc_note}")
        print(f"{'─' * 68}")

        sc_dir = root_out / sc_tag_
        (sc_dir / "logs").mkdir(parents=True, exist_ok=True)
        logger = Logger(sc_dir / "logs")

        cfg_base = apply_overrides(cfg0, sc_over)

        N_JOBS = min(
            len(SEEDS) * len(QUBITS_LIST),
            multiprocessing.cpu_count(),
        )
        print(f"[parallel] {len(SEEDS)} seeds × {len(QUBITS_LIST)} qubits → n_jobs={N_JOBS}")

        raw_results = Parallel(n_jobs=N_JOBS, backend="loky", verbose=10)(
            delayed(_run_one_seed_causal)(
                seed=seed,
                nq=nq,
                sc_name=sc_name,
                sc_tag=sc_tag_,
                cfg_base=cfg_base,
                sc_dir=sc_dir,
                PERCENT_SEARCH=PERCENT_SEARCH,
                PERCENT_EVAL=PERCENT_EVAL,
            )
            for seed in SEEDS
            for nq in QUBITS_LIST
        )

        # ── Agrega por seed (melhor nq por perf) ─────────────────────────────
        by_seed: Dict[int, Dict] = defaultdict(dict)
        for res in raw_results:
            s, nq_res = res["seed"], res["nq"]
            by_seed[s][str(nq_res)] = res

        alpha_per_seed: List[np.ndarray] = []
        auc_per_seed: List[float] = []

        for seed in SEEDS:
            rlqcv = by_seed[seed]
            best = max(rlqcv.values(), key=lambda x: x["perf"], default=None)
            if best is None:
                continue

            enc = best.get("enc_params", {})
            alpha = enc.get("alpha", None)
            auc_ho = best["holdout"]["auc"]

            if alpha is not None:
                alpha_arr = np.asarray(alpha, dtype=np.float32)
                alpha_per_seed.append(alpha_arr)
                auc_per_seed.append(auc_ho)

                # Append ao CSV α
                with open(alpha_csv_path, "a", newline="") as f:
                    w = csv.writer(f)
                    row = [sc_name, seed, best["nq"]] + alpha_arr.tolist() + [auc_ho]
                    w.writerow(row)

        # ── Figuras ───────────────────────────────────────────────────────────
        if len(alpha_per_seed) >= 1:
            alpha_matrix = np.stack(alpha_per_seed, axis=0)

            plot_alpha_heatmap(
                alpha_matrix,
                sc_name,
                str(sc_dir / f"alpha_heatmap_{sc_tag_}.png"),
            )
            plot_alpha_bars(
                alpha_matrix,
                sc_name,
                str(sc_dir / f"alpha_bars_{sc_tag_}.png"),
            )
            print(f"[OK] Figuras α salvas em {sc_dir}")

        # ── Hipótese causal (apenas S1 — encoding treinável) ─────────────────
        hcausal_result = None
        if "s1" in sc_tag_ and len(alpha_per_seed) > 0:
            hcausal_result = check_hcausal(alpha_per_seed)
            print(f"\n  {'*' * 60}")
            print(f"  {hcausal_result['verdict']}")
            print(f"  {'*' * 60}")
            for r in hcausal_result["results_per_seed"]:
                print(
                    f"  seed={r['seed']} | "
                    f"α({FEATURE_NAMES[DISC_IDX[0]]})={r['alpha_d1']:.3f} (z={r['z_d1']:.1f}) | "
                    f"α({FEATURE_NAMES[DISC_IDX[1]]})={r['alpha_d2']:.3f} (z={r['z_d2']:.1f}) | "
                    f"thr={r['threshold']:.3f} | {'✓' if r['passes'] else '✗'}"
                )

        # ── AUC CI ───────────────────────────────────────────────────────────
        auc_mean = auc_lo = auc_hi = float("nan")
        if len(auc_per_seed) >= 2:
            auc_mean, auc_lo, auc_hi = mean_ci_bootstrap(
                auc_per_seed,
                B=int(cfg0.bootstrap_B),
                alpha=float(cfg0.ci_alpha),
                seed=0,
            )
        print(
            f"\n  AUC holdout: {auc_mean:.3f} [{auc_lo:.3f}; {auc_hi:.3f}] "
            f"(Bootstrap CI 95%, {len(auc_per_seed)} seeds)"
        )

        sc_summary = {
            "scenario": sc_name,
            "tag": sc_tag_,
            "notes": sc_note,
            "n_seeds_ok": len(alpha_per_seed),
            "auc_ci95": {
                "mean": float(auc_mean),
                "lo": float(auc_lo),
                "hi": float(auc_hi),
                "per_seed": [float(a) for a in auc_per_seed],
            },
            "hcausal": hcausal_result,
        }
        all_scenarios_summary.append(sc_summary)

        # JSON por cenário
        sc_json = sc_dir / f"results_{sc_tag_}.json"
        sc_json.write_text(json.dumps(sc_summary, indent=2), encoding="utf-8")
        print(f"[OK] {sc_json}")

    # ── Sumário final ─────────────────────────────────────────────────────────
    summary = {
        "meta": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "omega_star": OMEGA_STAR,
            "omega_star_over_pi": float(OMEGA_STAR / np.pi),
            "disc_idx": list(DISC_IDX),
            "disc_features": [FEATURE_NAMES[i] for i in DISC_IDX],
            "n_features": N_FEATURES,
            "n_noise_features": N_FEATURES - 2,
            "n_samples": N_SAMPLES,
            "seeds": SEEDS,
            "scenarios": [s["scenario"] for s in all_scenarios_summary],
            "note_s4": (
                "S4 (focal loss) excluído da ablation principal: "
                "sem ganho consistente (melhora 3/9, piora 2/9, empate 4/9, "
                "HIGGS −0.024 AUC)."
            ),
        },
        "scenarios": all_scenarios_summary,
    }

    agg_path = root_out / "results_causal.json"
    agg_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Sumário completo: {agg_path}")

    # Texto do veredicto
    s1_result = next((s for s in all_scenarios_summary if "s1" in s["tag"]), None)
    verdict_path = root_out / "summary_hcausal.txt"
    with open(verdict_path, "w", encoding="utf-8") as f:
        f.write("=" * 68 + "\n")
        f.write("VEREDICTO — Hipótese Causal (H_causal)\n")
        f.write("=" * 68 + "\n\n")
        f.write(f"Dataset: y = 1[ sin({OMEGA_STAR}·x1) + sin({OMEGA_STAR}·x7) > 0 ]\n")
        f.write(f"ω* = {OMEGA_STAR}  |  ω*/π = {OMEGA_STAR / np.pi:.4f} ∉ ℤ\n")
        f.write(f"Features discriminativas: {[FEATURE_NAMES[i] for i in DISC_IDX]}\n")
        f.write(f"Features de ruído: {N_FEATURES - 2}\n\n")
        if s1_result and s1_result["hcausal"]:
            hc = s1_result["hcausal"]
            f.write(f"Critério estrito : AMBAS α(x1) e α(x7) > μ + {hc['z_threshold']}·σ\n")
            f.write(f"Critério relaxado: PELO MENOS UMA > μ + {hc['z_threshold']}·σ\n\n")
            f.write(f"Resultado estrito : {hc['n_pass']}/{hc['n_seeds']} seeds  ")
            f.write(f"(verificado={hc['verified']})\n")
            f.write(f"Resultado relaxado: {hc['n_pass_relaxed']}/{hc['n_seeds']} seeds  ")
            f.write(f"(verificado={hc['verified_relaxed']})\n")
            f.write(f"Resultado 4/5    : {hc['verified_4of5']}\n\n")
            f.write(f"Veredicto: {hc['verdict']}\n\n")
            f.write("Por seed:\n")
            for r in hc["results_per_seed"]:
                f.write(
                    f"  seed={r['seed']} | "
                    f"α(x1)={r['alpha_d1']:.4f} (z={r['z_d1']:.2f}) | "
                    f"α(x7)={r['alpha_d2']:.4f} (z={r['z_d2']:.2f}) | "
                    f"thr={r['threshold']:.4f} | "
                    f"{'PASS ✓' if r['passes'] else 'FAIL ✗'}\n"
                )
            f.write(
                f"\nAUC S1: {s1_result['auc_ci95']['mean']:.3f} "
                f"[{s1_result['auc_ci95']['lo']:.3f}; "
                f"{s1_result['auc_ci95']['hi']:.3f}]\n"
            )
        else:
            f.write("S1 não encontrado nos resultados.\n")
        f.write("\n" + "=" * 68 + "\n")
        f.write("Nota: S4 (focal loss) excluído — sem ganho consistente na ablation.\n")

    print(f"[OK] Veredicto: {verdict_path}")
    print(f"\n{'=' * 68}")
    print("  Experimento causal concluído.")
    print(f"  Resultados em: {root_out.resolve()}")
    print(f"{'=' * 68}\n")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experimento causal sintético — Validação da Assumption 1 (Proposição 1)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Modo debug: 1 seed, episódios mínimos",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="causal_out_1",
        help="Diretório de saída (default: causal_out_1/)",
    )
    args = parser.parse_args()
    main(DEBUG=args.debug, out_dir=args.out_dir)
