"""
test_cnot_budget_makemoons.py
================================
Resposta a Q5 da 5a review: o gap de 0.060 entre RL-QAS (0.937) e SVM (0.997)
no Make Moons e por limitacao NISQ (profundidade/CNOT) ou so precisava de
mais orcamento? Este script roda S3 (hard budget) e S4 (pipeline completo)
do Make Moons com CNOT_budget in {6, 8} (o atual e 4), 5 seeds, e compara
AUC e custo contra o resultado publicado (0.937 / CNOT_budget=4).

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 test_cnot_budget_makemoons.py [--cnot-values 6 8] [--seeds 0 1 2 3 4]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from sklearn.calibration import Parallel, delayed
from torch import multiprocessing

from refactor_project.config.ablation.make_moon import MAKE_MOONS_SCENARIOS
from refactor_project.config.config import Config
from refactor_project.config.util import apply_overrides
from refactor_project.main.runner.run_one_moons import _run_one_seed_make_moons
from refactor_project.util.util import Logger, dump_run_metadata

BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")
DATASET = "make_moons"
QUBITS_LIST = [4, 6]  # igual ao protocolo original

# ATENCAO: confirme o nome exato do scenario S3/S4 do Make Moons antes de
# rodar -- so confirmamos "mm_s0_baseline" e "mm_s1_enc_param" via ls.
# Ajuste os dois valores abaixo se o padrao real for diferente.
SCENARIO_NAME_S3 = "mm_s3_hard_budget"
SCENARIO_NAME_S4 = "mm_s4_focal"


def load_baseline(scenario_tag: str) -> Dict[str, Any]:
    """Le o AUC/custo ja publicados com CNOT_budget=4 (baseline), pra comparar direto."""
    path = BASE / f"publication_out_{DATASET}" / scenario_tag / f"results_{scenario_tag}.json"
    d = json.loads(path.read_text())
    aucs = [s["holdout"]["auc"] for s in d["best_rlqcv_per_seed"]]
    costs = [s["cost"] for s in d["best_rlqcv_per_seed"]]
    return {
        "auc_per_seed": aucs,
        "auc_mean": sum(aucs) / len(aucs),
        "cost_mean": sum(costs) / len(costs),
    }


def run_for_cnot_budget(
    cnot_value: int, seeds: List[int], sc_name: str, sc_tag: str, out_root: Path
) -> Dict[str, Any]:
    sc = next(s for s in MAKE_MOONS_SCENARIOS if s["name"] == sc_name)
    cfg_base = apply_overrides(Config(), dict(sc["overrides"]))
    cfg_base.CNOT_budget = int(cnot_value)  # <-- unico override deste experimento

    sc_dir = out_root / f"{sc_tag}_cnot{cnot_value}"
    sc_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(sc_dir / "logs")
    dump_run_metadata(
        logger,
        cfg_base,
        extra={
            "experiment": "cnot_budget_sensitivity_makemoons",
            "cnot_budget_tested": cnot_value,
            "seeds": seeds,
            "qubits_list": QUBITS_LIST,
            "scenario": sc_name,
        },
    )

    n_jobs = min(len(seeds) * len(QUBITS_LIST), multiprocessing.cpu_count())
    print(
        f"\n[{sc_name}, CNOT_budget={cnot_value}] {len(seeds)} seeds x "
        f"{len(QUBITS_LIST)} qubits (n_jobs={n_jobs})..."
    )

    raw = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_run_one_seed_make_moons)(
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
            f"  seed={seed}: best_nq={best['best_nq']} AUC={best['holdout']['auc']:.4f} "
            f"cost={best['cost']:.2f}"
        )

    return {
        "cnot_budget": cnot_value,
        "auc_per_seed": per_seed_auc,
        "auc_mean": sum(per_seed_auc) / len(per_seed_auc),
        "cost_mean": sum(per_seed_cost) / len(per_seed_cost),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnot-values", type=int, nargs="+", default=[8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--scenario",
        choices=["s3", "s4"],
        default="s3",
        help="s3=hard budget isolado, s4=pipeline completo",
    )
    args = parser.parse_args()

    sc_name = SCENARIO_NAME_S3 if args.scenario == "s3" else SCENARIO_NAME_S4
    sc_tag = sc_name  # assume tag == name; ajuste se scenario_tag() transformar o nome

    out_root = BASE / "cnot_budget_sensitivity_makemoons"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Carregando baseline publicado (CNOT_budget=4, {sc_name})...")
    baseline = load_baseline(sc_tag)
    print(f"  AUC mean = {baseline['auc_mean']:.4f}  cost mean = {baseline['cost_mean']:.2f}")
    print(f"  per-seed AUC: {[round(a, 4) for a in baseline['auc_per_seed']]}")
    print("  Referencia classica (SVM-RBF, Table 10): 0.997")

    results = {"baseline_cnot4": baseline}
    for cnot_val in args.cnot_values:
        results[f"cnot{cnot_val}"] = run_for_cnot_budget(
            cnot_val, args.seeds, sc_name, sc_tag, out_root
        )

    print(f"\n{'=' * 65}")
    print(f"RESUMO -- sensibilidade ao CNOT_budget (Make Moons, {sc_name})")
    print(f"{'=' * 65}")
    print(
        f"CNOT_budget=4 (baseline, 5 seeds): AUC mean = {baseline['auc_mean']:.4f}  "
        f"cost mean = {baseline['cost_mean']:.2f}"
    )
    for cnot_val in args.cnot_values:
        r = results[f"cnot{cnot_val}"]
        gap_to_svm = 0.997 - r["auc_mean"]
        print(
            f"CNOT_budget={cnot_val} ({len(args.seeds)} seeds): AUC mean = {r['auc_mean']:.4f}  "
            f"cost mean = {r['cost_mean']:.2f}  gap-to-SVM = {gap_to_svm:+.4f}"
        )

    out_path = out_root / "cnot_budget_sensitivity_result.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[OK] Resultado salvo em: {out_path}")


if __name__ == "__main__":
    main()
