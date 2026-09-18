"""
test_pomdp_variance.py
=======================
Testa a alegacao de "marginalizacao de baixa variancia" da Secao 3.1 do paper
(resposta a Q1 da terceira review).

Pega a arquitetura JA DESCOBERTA pelo S3 no Cross/Circle (seed=0, best_nq=6)
e re-treina do zero (so a etapa FINAL, sem busca RL) K vezes, variando APENAS
a semente de inicializacao dos parametros continuos (alpha, beta, theta, w).
Os dados (X_train_all, X_holdout) sao carregados UMA VEZ com seed=0 fixo e
reutilizados em todas as repeticoes -- so o init dos parametros varia.

Se a variancia do AUC holdout entre repeticoes for baixa, isso sustenta
empiricamente a aproximacao de "estado suficiente" assumida no paper.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 test_pomdp_variance.py [--n-repeats 10] [--dataset cross_circle] [--scenario s3]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from refactor_project.config.ablation.breast_cancer import BREAST_CANCER_SCENARIOS
from refactor_project.config.config import Config
from refactor_project.config.util import apply_overrides
from refactor_project.data.breast_cancer import load_breast_cancer_pool
from refactor_project.data.util import _make_search_splits_from_train_all, split_holdout
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.model.arch_train import train_final_model_end2end
from refactor_project.model.util.util import make_cfg_for_qubits
from refactor_project.util.util import Logger, set_seeds

BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")
DATA_SEED = 0  # fixo -- mesmo split de dados em todas as repeticoes


def load_fixed_arch(dataset: str, scenario_tag: str) -> dict:
    """Carrega o arch_mat/best_nq ja descobertos, do results_*.json existente."""
    path = BASE / f"publication_out_{dataset}" / scenario_tag / f"results_{scenario_tag}.json"
    d = json.loads(path.read_text())
    best = d["best_rlqcv_per_seed"][0]  # seed 0
    return {
        "arch_mat": best["arch_mat"],
        "best_nq": int(best["best_nq"]),
        "holdout_auc_original": best["holdout"]["auc"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--dataset", default="breast_cancer")
    parser.add_argument("--scenario", default="bc_s2_hard_budget")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print(f"Carregando arquitetura fixa de {args.scenario} (seed=0)...")
    fixed = load_fixed_arch(args.dataset, args.scenario)
    print(
        f"  best_nq={fixed['best_nq']}  AUC holdout original={fixed['holdout_auc_original']:.4f}"
    )

    # ── cfg base, igual ao runner original ────────────────────────────────
    sc = next(s for s in BREAST_CANCER_SCENARIOS if s["name"] == args.scenario)
    cfg_base = apply_overrides(Config(), dict(sc["overrides"]))

    # ── dados: carregados UMA VEZ, seed fixo (nao varia entre repeticoes) ──
    set_seeds(DATA_SEED)
    X_full, Y_full = load_breast_cancer_pool(
        cfg_base, percent_total=int(cfg_base.percent_eval), seed=DATA_SEED
    )
    tr_idx, ho_idx = split_holdout(
        X_full, Y_full, frac=float(cfg_base.holdout_frac), seed=DATA_SEED
    )
    X_train_all, Y_train_all = X_full[tr_idx], Y_full[tr_idx]
    X_holdout, Y_holdout = X_full[ho_idx], Y_full[ho_idx]
    in_dim = int(X_train_all.shape[1])

    # cfg_nq configurado do mesmo jeito que o runner original (usa n_train do
    # SEARCH split so pra bater a config, mesmo que FINAL nao use n_inner)
    (XtrS, _), _ = _make_search_splits_from_train_all(
        X_train_all,
        Y_train_all,
        percent_search=int(cfg_base.percent_search),
        seed=DATA_SEED,
        val_frac=float(cfg_base.val_frac_search),
    )
    cfg_nq = make_cfg_for_qubits(cfg_base, fixed["best_nq"], n_train=len(XtrS), in_dim=in_dim)

    arch_mat = torch.tensor(fixed["arch_mat"], dtype=torch.long)
    arch_mat = sanitize_architecture(arch_mat, fixed["best_nq"])

    out_dir = BASE / "pomdp_variance_test_2" / args.scenario
    out_dir.mkdir(parents=True, exist_ok=True)

    aucs = []
    print(f"\nRodando {args.n_repeats} reinicializacoes (mesma arquitetura, mesmos dados)...")
    import time

    for rep in range(args.n_repeats):
        init_seed = 1000 + rep  # so pra inicializacao dos parametros, nao pros dados
        set_seeds(init_seed)
        t0 = time.time()
        print(f"  [iniciando rep={rep}]...", flush=True)

        rep_dir = out_dir / f"rep{rep}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        logger = Logger(rep_dir / "logs")

        auc_ho, sens_ho, thr_ho, acc_ho, f1_ho = train_final_model_end2end(
            arch_mat,
            fixed["best_nq"],
            X_train_all,
            Y_train_all,
            X_holdout,
            Y_holdout,
            cfg_nq,
            logger,
            device=args.device,
            noise=False,
        )
        aucs.append(float(auc_ho))
        print(
            f"  rep={rep:2d} (init_seed={init_seed}): AUC={auc_ho:.4f}  sens={sens_ho:.4f}  acc={acc_ho:.4f}"
        )

    print(f"  [rep={rep} terminou em {time.time() - t0:.1f}s]", flush=True)
    aucs = np.array(aucs)
    print(f"\n{'=' * 60}")
    print(f"Arquitetura fixa: {args.scenario}, best_nq={fixed['best_nq']}")
    print(f"AUC original (seed0, unica otimizacao): {fixed['holdout_auc_original']:.4f}")
    print(f"AUC across {args.n_repeats} reinicializacoes:")
    print(
        f"  mean={aucs.mean():.4f}  std={aucs.std():.4f}  min={aucs.min():.4f}  max={aucs.max():.4f}"
    )
    print(f"{'=' * 60}")

    result = {
        "dataset": args.dataset,
        "scenario": args.scenario,
        "fixed_arch_source": "seed0",
        "best_nq": fixed["best_nq"],
        "holdout_auc_original": fixed["holdout_auc_original"],
        "n_repeats": args.n_repeats,
        "aucs_per_repeat": aucs.tolist(),
        "auc_mean": float(aucs.mean()),
        "auc_std": float(aucs.std()),
        "auc_min": float(aucs.min()),
        "auc_max": float(aucs.max()),
    }
    result_path = out_dir / "pomdp_variance_result.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(f"\n[OK] Resultado salvo em: {result_path}")


if __name__ == "__main__":
    main()
