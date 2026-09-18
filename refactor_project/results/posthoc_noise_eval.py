"""
posthoc_noise_eval.py
=====================
Avaliação pós-hoc de ruído NISQ para todos os datasets já rodados.

Para cada (dataset, scenario, seed) já publicado:
  1. Carrega o JSON de resultado
  2. Carrega o .pt com (alpha, beta, theta, head_weight, head_bias, thr_star)
  3. Reconstrói o CQV_End2End com noise=True
  4. Carrega os parâmetros via load_state_dict
  5. Avalia no holdout sem re-treinar
  6. Sobrescreve holdout_noisy no JSON com resultado correto

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 posthoc_noise_eval.py [--dry-run] [--dataset banknote] [--scenario s4]

Flags:
    --dry-run     : mostra o que seria feito sem modificar JSONs
    --dataset     : filtra por dataset (ex: banknote, make_moons, cross_circle)
    --scenario    : filtra por scenario tag (ex: s4, s3)
    --overwrite   : sobrescreve mesmo se holdout_noisy já existir
"""

import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

# ── Path setup ─────────────────────────────────────────────────────────────
BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")
sys.path.insert(0, str(BASE))

from refactor_project.config.config import Config
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.model.arch_train import evaluate_final_model_posthoc_noise
from refactor_project.model.model import CQV_End2End
from refactor_project.util.util import Logger

# ── Helpers ────────────────────────────────────────────────────────────────


def load_dataset_for_holdout(dataset_name: str, seed: int, cfg: Config, base: Path):
    """
    Carrega X_holdout e Y_holdout para um dataset e seed específicos.
    Usa o mesmo protocolo de split que os runners originais.
    """
    from refactor_project.data.util import split_holdout

    ds = dataset_name.lower()

    if ds in ("cross_circle", "cc"):
        from refactor_project.data.cross_circle import load_circle_cross_pool_flatten

        X, Y = load_circle_cross_pool_flatten(cfg, percent_total=100, seed=seed)

    elif ds in ("make_moons", "mm"):
        from refactor_project.data.moons import load_make_moons_pool

        X, Y = load_make_moons_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("banknote", "banknote_authentication"):
        from refactor_project.data.banknote import load_banknote_pool

        X, Y = load_banknote_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("breast_cancer", "breast_cancer_wisconsin"):
        from refactor_project.data.breast_cancer import load_breast_cancer_pool

        X, Y = load_breast_cancer_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("iris", "iris_versicolor_virginica"):
        from refactor_project.data.iris import load_iris_pool

        X, Y = load_iris_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("blobs",):
        from refactor_project.data.blobs import load_blobs_pool

        X, Y = load_blobs_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("concentric_circles", "concentric_circles_2d"):
        from refactor_project.data.concentric_circles import load_concentric_circles_pool

        X, Y = load_concentric_circles_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("stripes",):
        from refactor_project.data.stripes import load_stripes_pool_flatten as load_stripes_pool

        X, Y = load_stripes_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("mnist", "mnist_binary"):
        from refactor_project.data.mnist import load_mnist_pool

        X, Y = load_mnist_pool(cfg, percent_total=100, seed=seed)

    elif ds in ("higgs", "higgs_boson"):
        from refactor_project.data.higgs import load_higgs_pool

        X, Y = load_higgs_pool(cfg, percent_total=100, seed=seed, data_dir=str(base / "data"))
    else:
        raise ValueError(f"Dataset desconhecido: {dataset_name}")

    # Mesmo split que os runners: frac=holdout_frac, seed=seed
    _, ho_idx = split_holdout(X, Y, frac=float(cfg.holdout_frac), seed=seed)
    return X[ho_idx], Y[ho_idx]


def reconstruct_model_from_pt(
    pt_path: Path, arch_mat_list, n_qubits: int, in_dim: int, cfg: Config, device: str
) -> CQV_End2End:
    """
    Reconstrói o CQV_End2End com noise=True e carrega os parâmetros do .pt.
    """
    DEVICE = torch.device(device)

    # Carrega .pt
    enc = torch.load(str(pt_path), weights_only=False, map_location="cpu")

    # Reconstrói arch_mat
    arch_mat = torch.tensor(arch_mat_list, dtype=torch.long)
    arch_mat = sanitize_architecture(arch_mat, int(n_qubits)).to(DEVICE)

    # Cria modelo ruidoso
    noisy_model = CQV_End2End(
        arch_mat=arch_mat,
        n_qubits=n_qubits,
        enc_lambda=float(cfg.enc_lambda),
        diff_method="adjoint",
        input_dim=in_dim,
        enc_affine_mode=str(cfg.enc_affine_mode),
        enc_alpha_init=float(cfg.enc_alpha_init),
        enc_beta_init=float(cfg.enc_beta_init),
        enc_beta_max=float(cfg.enc_beta_max),
        use_batched_qnode=bool(cfg.use_batched_qnode),
        vqc_theta_init_std=float(cfg.vqc_theta_init_std),
        noise=True,
        noise_p=float(cfg.noise_p),
    ).to(DEVICE)

    # Carrega parâmetros do .pt
    # O .pt tem: alpha, beta, theta, head_weight, head_bias, thr_star, ...
    # Precisamos construir um state_dict compatível
    state = noisy_model.state_dict()
    loaded = {
        "alpha": False,
        "beta": False,
        "theta": False,
        "head_weight": False,
        "head_bias": False,
    }
    # Alpha e beta do encoding
    if "alpha" in enc and enc["alpha"] is not None:
        alpha_t = torch.tensor(np.asarray(enc["alpha"]).flatten(), dtype=torch.float32)
        # Encontra a chave de alpha no state_dict
        for k in state:
            if "alpha" in k.lower() and state[k].shape == alpha_t.shape:
                state[k] = alpha_t
                loaded["alpha"] = True
                break

    if "beta" in enc and enc["beta"] is not None:
        beta_t = torch.tensor(np.asarray(enc["beta"]).flatten(), dtype=torch.float32)
        for k in state:
            if "beta" in k.lower() and state[k].shape == beta_t.shape:
                state[k] = beta_t
                loaded["beta"] = True
                break

    # Theta (parâmetros variacionais do VQC)
    if "theta" in enc and enc["theta"] is not None:
        theta_t = torch.tensor(np.asarray(enc["theta"]).flatten(), dtype=torch.float32)
        for k in state:
            if "theta" in k.lower() and state[k].shape == theta_t.shape:
                state[k] = theta_t
                loaded["theta"] = True
                break

    # Head weight e bias
    if "head_weight" in enc and enc["head_weight"] is not None:
        hw = torch.tensor(np.asarray(enc["head_weight"]), dtype=torch.float32)
        for k in state:
            if "head" in k.lower() and "weight" in k.lower() and state[k].shape == hw.shape:
                state[k] = hw
                loaded["head_weight"] = True
                break

    if "head_bias" in enc and enc["head_bias"] is not None:
        hb = torch.tensor(np.asarray(enc["head_bias"]), dtype=torch.float32)
        for k in state:
            if "head" in k.lower() and "bias" in k.lower() and state[k].shape == hb.shape:
                state[k] = hb
                loaded["head_bias"] = True
                break
    missing = [k for k, v in loaded.items() if not v]
    if missing:
        raise RuntimeError(
            f"Falha ao carregar parâmetros {missing} de {pt_path} — "
            f"nenhuma chave do state_dict bateu por nome/shape. "
            f"Chaves do state_dict: {list(state.keys())}"
        )
    noisy_model.load_state_dict(state, strict=False)
    noisy_model.eval()

    return noisy_model, enc.get("thr_star", None)


def find_pt_path(nq_dir: Path) -> Path | None:
    """Procura enc_params_final.pt no diretório de logs."""
    candidates = [
        nq_dir / "logs" / "enc_params_final.pt",
        nq_dir / "enc_params_final.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def apply_cfg_overrides(cfg: Config, overrides: dict) -> Config:
    """Aplica overrides do scenario ao cfg base."""
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


# ── Main logic ─────────────────────────────────────────────────────────────


def process_json(
    json_path: Path,
    dry_run: bool = False,
    overwrite: bool = False,
    device: str = "cpu",
    filter_dataset: str = None,
    filter_scenario: str = None,
) -> dict:
    """
    Processa um JSON de resultado e avalia pós-hoc se necessário.
    Retorna dict com estatísticas do processamento.
    """
    stats = {
        "path": str(json_path),
        "status": None,
        "seeds_processed": 0,
        "seeds_skipped": 0,
        "seeds_failed": 0,
    }

    try:
        with open(json_path) as f:
            data = json.load(f)
    except Exception as e:
        stats["status"] = f"ERRO_LOAD: {e}"
        return stats

    sc_info = data.get("scenario", {})
    dataset = sc_info.get("dataset", "")
    sc_tag = sc_info.get("tag", "")
    overrides = sc_info.get("overrides", {})

    # Filtros
    if filter_dataset and filter_dataset.lower() not in dataset.lower():
        stats["status"] = "SKIP_FILTER"
        return stats
    if filter_scenario and filter_scenario.lower() not in sc_tag.lower():
        stats["status"] = "SKIP_FILTER"
        return stats

    print(f"\n{'=' * 70}")
    print(f"  {dataset} / {sc_tag}")
    print(f"  {json_path}")
    print(f"{'=' * 70}")

    # Cria cfg base
    cfg = Config()
    cfg = apply_cfg_overrides(cfg, overrides)

    # Identifica o diretório raiz do scenario
    sc_dir = json_path.parent  # publication_out_<ds>/<scenario>/

    seeds_data = data.get("best_rlqcv_per_seed", [])
    modified = False

    for seed_rec in seeds_data:
        seed = seed_rec.get("seed")
        nq = seed_rec.get("n_qubits")  # nq inicial do worker
        best_nq = seed_rec.get("best_nq", nq)  # nq da melhor arquitetura
        arch_mat_list = seed_rec.get("arch_mat")

        # Verifica se já tem holdout_noisy correto
        hno_existing = seed_rec.get("holdout_noisy", {})
        if hno_existing and not overwrite:
            print(
                f"  seed={seed} nq={nq}: holdout_noisy já existe — skip "
                f"(AUC={hno_existing.get('auc', '?')})"
            )
            stats["seeds_skipped"] += 1
            continue

        # Localiza o .pt — tenta nq_dir baseado em nq inicial
        nq_dir = sc_dir / f"nq{nq}" / f"seed{seed}"
        pt_path = find_pt_path(nq_dir)

        if pt_path is None:
            # Tenta com best_nq
            nq_dir2 = sc_dir / f"nq{best_nq}" / f"seed{seed}"
            pt_path = find_pt_path(nq_dir2)
            if pt_path:
                nq_dir = nq_dir2

        if pt_path is None:
            print(f"  seed={seed} nq={nq}: .pt NÃO ENCONTRADO em {nq_dir} — skip")
            stats["seeds_failed"] += 1
            continue

        print(f"  seed={seed} nq={nq} best_nq={best_nq}: pt={pt_path.name}")

        if dry_run:
            print(f"    [DRY-RUN] avaliaria com device={device}")
            stats["seeds_processed"] += 1
            continue

        try:
            # Carrega holdout
            X_ho, Y_ho = load_dataset_for_holdout(dataset, seed, cfg, BASE)
            in_dim = int(X_ho.shape[1])

            # Logger temporário
            log_dir = nq_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            logger = Logger(log_dir)

            # Reconstrói modelo ruidoso
            noisy_model, thr_star_pt = reconstruct_model_from_pt(
                pt_path, arch_mat_list, int(best_nq), in_dim, cfg, device
            )

            # Usa thr_star do holdout limpo (protocolo pós-hoc correto)
            ho_clean = seed_rec.get("holdout", {})
            thr_star = ho_clean.get("thr_star", thr_star_pt)
            if thr_star is None:
                thr_star = 0.5
                print("    WARN: thr_star não encontrado, usando 0.5")

            # Avalia pós-hoc
            auc_no, sens_no, acc_no, f1_no = evaluate_final_model_posthoc_noise(
                trained_model=noisy_model,
                arch_mat=torch.tensor(arch_mat_list, dtype=torch.long),
                n_qubits=int(best_nq),
                X_te=X_ho,
                Y_te=Y_ho,
                cfg=cfg,
                logger=logger,
                device=device,
                thr_star=float(thr_star),
            )

            print(
                f"    → AUC_noisy={auc_no:.4f}  SENS={sens_no:.4f}  "
                f"ACC={acc_no:.4f}  F1={f1_no:.4f}"
            )

            # Preserva holdout_noisy antigo antes de sobrescrever
            if "holdout_noisy" in seed_rec:
                seed_rec["holdout_noisy_original"] = seed_rec["holdout_noisy"]
                print(
                    f"    → holdout_noisy original preservado em "
                    f"holdout_noisy_original "
                    f"(AUC={seed_rec['holdout_noisy'].get('auc', '?')})"
                )

            # Atualiza seed_rec com resultado pós-hoc correto
            seed_rec["holdout_noisy"] = {
                "thr_star": float(thr_star),
                "auc": float(auc_no),
                "sens@thr*": float(sens_no),
                "acc": float(acc_no),
                "f1": float(f1_no),
                "noise_p": float(getattr(cfg, "noise_p", 0.01)),
                "method": "posthoc",
            }
            modified = True
            stats["seeds_processed"] += 1

        except Exception as e:
            print(f"    ERRO seed={seed}: {e}")
            traceback.print_exc()
            stats["seeds_failed"] += 1

    # Salva JSON modificado
    if modified and not dry_run:
        from datetime import datetime
        import shutil

        # Backup com timestamp — nunca sobrescreve backup anterior
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = json_path.with_name(f"{json_path.stem}_bak_{ts}.json")
        shutil.copy2(json_path, backup)

        # Salva JSON atualizado
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"\n  ✓ JSON salvo ({stats['seeds_processed']} seeds atualizadas)")
        print(f"    Backup: {backup.name}")
        print("    Campos preservados: holdout_noisy_original por seed")
        stats["status"] = "OK"
        stats["backup"] = str(backup)
    elif dry_run:
        stats["status"] = "DRY_RUN"
    else:
        stats["status"] = "NO_CHANGE"

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Avaliação pós-hoc NISQ para todos os datasets publicados"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Mostra o que seria feito sem modificar JSONs"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Sobrescreve holdout_noisy mesmo se já existir"
    )
    parser.add_argument(
        "--dataset", default=None, help="Filtra por dataset (ex: banknote, make_moons)"
    )
    parser.add_argument(
        "--scenario", default=None, help="Filtra por scenario tag (ex: s4, s3, focal)"
    )
    parser.add_argument("--device", default="cpu", help="Device PyTorch (cpu ou cuda:0)")
    args = parser.parse_args()

    # Descobre todos os JSONs de resultado
    pub_dirs = sorted(BASE.glob("publication_out_*"))
    json_paths = []
    for pub_dir in pub_dirs:
        for j in sorted(pub_dir.rglob("results_*.json")):
            if "_bak_" in j.name:
                continue
            json_paths.append(j)

    print(f"Encontrados {len(json_paths)} JSONs de resultado")
    if args.dry_run:
        print("[DRY-RUN] Nenhum arquivo será modificado\n")

    # Processa cada JSON
    all_stats = []
    for jp in json_paths:
        s = process_json(
            jp,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            device=args.device,
            filter_dataset=args.dataset,
            filter_scenario=args.scenario,
        )
        all_stats.append(s)

    # Resumo final
    print(f"\n{'=' * 70}")
    print("RESUMO FINAL")
    print(f"{'=' * 70}")
    total_proc = sum(s["seeds_processed"] for s in all_stats)
    total_skip = sum(s["seeds_skipped"] for s in all_stats)
    total_fail = sum(s["seeds_failed"] for s in all_stats)
    ok_jsons = sum(1 for s in all_stats if s["status"] == "OK")
    print(f"JSONs processados:    {len(all_stats)}")
    print(f"JSONs atualizados:    {ok_jsons}")
    print(f"Seeds avaliadas:      {total_proc}")
    print(f"Seeds puladas:        {total_skip}")
    print(f"Seeds com erro:       {total_fail}")

    if total_fail > 0:
        print("\nErros:")
        for s in all_stats:
            if s["seeds_failed"] > 0:
                print(f"  {s['path']}")


if __name__ == "__main__":
    main()
