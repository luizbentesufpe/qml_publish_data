"""
test_reward_weight_sensitivity.py
===================================
Resposta a Q4 da terceira review: os pesos do reward (w_AUC=0.7, w_J=0.2,
w_s=0.25) foram fixados a priori sem analise de sensibilidade. Este script
roda S0, S1 e S3 (as duas alegacoes qualitativas em questao: "encoding
domina" via Delta01, e "hard budget induz compactness" via S3) com uma
configuracao alternativa de pesos, 5 seeds, no Cross/Circle.

Config alternativa sugerida pelo reviewer:
    search_w_auc    = 0.50  (era 0.70)
    search_w_youden = 0.40  (era 0.20)
    search_w_sep    = 0.10  (era 0.25)

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 test_reward_weight_sensitivity.py [--seeds 0 1 2 3 4]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from sklearn.calibration import Parallel, delayed
from torch import multiprocessing

from refactor_project.config.ablation.breast_cancer import BREAST_CANCER_SCENARIOS
from refactor_project.config.config import Config
from refactor_project.config.util import apply_overrides
from refactor_project.main.runner.run_one_breast_cancer import _run_one_seed_breast_cancer
from refactor_project.util.util import Logger, dump_run_metadata

BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")
DATASET = "breast_cancer"
QUBITS_LIST = [4, 6]  # igual ao protocolo original

SCENARIOS_TO_TEST = [
    "bc_s0_baseline",  # baseline: precisa continuar fraco
    "bc_s1_enc_param",  # Delta01 precisa continuar dominante
    "bc_s3_hard_budget",  # compactness precisa continuar acontecendo
]

ALT_WEIGHTS = {
    "search_w_auc": 0.50,
    "search_w_youden": 0.40,
    "search_w_sep": 0.10,
}


def load_baseline(scenario_tag: str) -> Dict[str, Any]:
    path = BASE / f"publication_out_{DATASET}" / scenario_tag / f"results_{scenario_tag}.json"
    d = json.loads(path.read_text())
    aucs = [s["holdout"]["auc"] for s in d["best_rlqcv_per_seed"]]
    costs = [s["cost"] for s in d["best_rlqcv_per_seed"]]
    return {
        "auc_per_seed": aucs,
        "auc_mean": sum(aucs) / len(aucs),
        "cost_mean": sum(costs) / len(costs),
    }


def run_scenario_with_alt_weights(sc_name: str, seeds: List[int], out_root: Path):
    sc = next(s for s in BREAST_CANCER_SCENARIOS if s["name"] == sc_name)
    sc_tag = sc_name  # scenario_tag(sc_name) tem o mesmo valor aqui

    cfg_base = apply_overrides(Config(), dict(sc["overrides"]))
    for k, v in ALT_WEIGHTS.items():
        setattr(cfg_base, k, v)

    sc_dir = out_root / sc_tag
    sc_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(sc_dir / "logs")
    dump_run_metadata(
        logger,
        cfg_base,
        extra={
            "experiment": "reward_weight_sensitivity",
            "alt_weights": ALT_WEIGHTS,
            "scenario": sc_name,
            "seeds": seeds,
            "qubits_list": QUBITS_LIST,
        },
    )

    n_jobs = min(len(seeds) * len(QUBITS_LIST), multiprocessing.cpu_count())
    print(
        f"\n[{sc_name}] pesos alternativos {ALT_WEIGHTS} -- "
        f"{len(seeds)} seeds x {len(QUBITS_LIST)} qubits (n_jobs={n_jobs})..."
    )

    raw = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_run_one_seed_breast_cancer)(
            seed=seed,
            nq=nq,
            sc_name=sc_name,
            sc_tag=sc_tag,
            cfg_base=cfg_base,
            sc_dir=sc_dir,
            PERCENT_SEARCH=int(cfg_base.percent_search),
            PERCENT_EVAL=int(cfg_base.percent_eval),
        )
        for seed in seeds
        for nq in QUBITS_LIST
    )

    by_seed: Dict[int, list] = {}
    for res in raw:
        by_seed.setdefault(res["seed"], []).append(res)

    per_seed_auc, per_seed_cost = [], []
    for seed, candidates in by_seed.items():
        best = max(candidates, key=lambda x: x["perf"])
        per_seed_auc.append(best["holdout"]["auc"])
        per_seed_cost.append(best["cost"])
        print(
            f"  seed={seed}: best_nq={best['best_nq']} AUC={best['holdout']['auc']:.4f} cost={best['cost']:.2f}"
        )

    return {
        "scenario": sc_name,
        "auc_per_seed": per_seed_auc,
        "auc_mean": sum(per_seed_auc) / len(per_seed_auc),
        "cost_mean": sum(per_seed_cost) / len(per_seed_cost),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    out_root = BASE / "reward_weight_sensitivity_test"
    out_root.mkdir(parents=True, exist_ok=True)

    print("Pesos originais: search_w_auc=0.70  search_w_youden=0.20  search_w_sep=0.25")
    print(f"Pesos alternativos: {ALT_WEIGHTS}\n")

    results = {"alt_weights": ALT_WEIGHTS, "baseline": {}, "alt": {}}
    for sc_name in SCENARIOS_TO_TEST:
        results["baseline"][sc_name] = load_baseline(sc_name)
        results["alt"][sc_name] = run_scenario_with_alt_weights(sc_name, args.seeds, out_root)

    print(f"\n{'=' * 70}")
    print("RESUMO -- sensibilidade aos pesos do reward (Cross/Circle)")
    print(f"{'=' * 70}")
    for sc_name in SCENARIOS_TO_TEST:
        b, a = results["baseline"][sc_name], results["alt"][sc_name]
        print(f"{sc_name}:")
        print(
            f"  baseline (pesos originais): AUC mean = {b['auc_mean']:.4f}  cost mean = {b['cost_mean']:.2f}"
        )
        print(
            f"  alt (pesos novos):          AUC mean = {a['auc_mean']:.4f}  cost mean = {a['cost_mean']:.2f}"
        )

    s0_b, s1_b = (
        results["baseline"]["bc_s0_baseline"],
        results["baseline"]["bc_s1_enc_param"],
    )
    s0_a, s1_a = (
        results["alt"]["bc_s0_baseline"],
        results["alt"]["bc_s1_enc_param"],
    )
    delta01_baseline = s1_b["auc_mean"] - s0_b["auc_mean"]
    delta01_alt = s1_a["auc_mean"] - s0_a["auc_mean"]
    print(f"\nDelta01 (S1-S0) com pesos originais: {delta01_baseline:+.4f}")
    print(f"Delta01 (S1-S0) com pesos alternativos: {delta01_alt:+.4f}")
    print(
        "-> Se ambos forem positivos e proximos, o dominio do encoding se sustenta"
        " independente dos pesos do reward."
    )

    out_path = out_root / "reward_weight_sensitivity_result.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[OK] Resultado salvo em: {out_path}")


if __name__ == "__main__":
    main()
