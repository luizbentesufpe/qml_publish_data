"""
test_nstep_sensitivity.py
==========================
Resposta a Q3 da terceira review: N=15 foi tunado uma vez no Cross/Circle e
mantido fixo em todos os datasets/cenarios. Este script testa N in {5, 20}
(o baseline N=15 ja existe nos resultados publicados de cc_s4_plus_focal)
no cenario S4 (pipeline completo), com 3 seeds, mantendo tudo o resto igual
ao protocolo original (qubits_list=[4,6], mesma busca RL completa).

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 test_nstep_sensitivity.py [--n-values 5 20] [--seeds 0 1 2]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from sklearn.calibration import Parallel, delayed
from torch import multiprocessing

from refactor_project.config.ablation.breast_cancer import BREAST_CANCER_SCENARIOS
from refactor_project.config.config import Config
from refactor_project.config.util import apply_overrides
from refactor_project.main.runner.run_one_breast_cancer import _run_one_seed_breast_cancer
from refactor_project.util.util import Logger, dump_run_metadata

BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")
DATASET = "breast_cancer"
SCENARIO_NAME = "bc_s4_focal"
QUBITS_LIST = [4, 6]  # igual ao protocolo original


def load_baseline_n15(scenario_tag: str) -> Dict[str, float]:
    """Le o AUC holdout ja publicado com N=15 (baseline), pra comparar direto."""
    path = BASE / f"publication_out_{DATASET}" / scenario_tag / f"results_{scenario_tag}.json"
    d = json.loads(path.read_text())
    aucs = [s["holdout"]["auc"] for s in d["best_rlqcv_per_seed"]]
    return {"per_seed": aucs, "mean": sum(aucs) / len(aucs)}


def run_for_n(n_steps_value: int, seeds: List[int], sc_over: dict, sc_tag: str, out_root: Path):
    cfg_base = apply_overrides(Config(), dict(sc_over))
    cfg_base.n_steps = int(n_steps_value)  # <-- unico override deste experimento

    sc_dir = out_root / f"n{n_steps_value}"
    sc_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(sc_dir / "logs")
    dump_run_metadata(
        logger,
        cfg_base,
        extra={
            "experiment": "nstep_sensitivity",
            "n_steps_tested": n_steps_value,
            "seeds": seeds,
            "qubits_list": QUBITS_LIST,
        },
    )

    n_jobs = min(len(seeds) * len(QUBITS_LIST), multiprocessing.cpu_count())
    print(
        f"\n[N={n_steps_value}] rodando {len(seeds)} seeds x {len(QUBITS_LIST)} qubits (n_jobs={n_jobs})..."
    )

    raw = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_run_one_seed_breast_cancer)(
            seed=seed,
            nq=nq,
            sc_name=SCENARIO_NAME,
            sc_tag=sc_tag,
            cfg_base=cfg_base,
            sc_dir=sc_dir,
            PERCENT_SEARCH=int(cfg_base.percent_search),
            PERCENT_EVAL=int(cfg_base.percent_eval),
        )
        for seed in seeds
        for nq in QUBITS_LIST
    )

    # melhor nq por seed (mesmo criterio do runner original: maior perf)
    by_seed: Dict[int, list] = {}
    for res in raw:
        by_seed.setdefault(res["seed"], []).append(res)

    per_seed_auc = []
    for seed, candidates in by_seed.items():
        best = max(candidates, key=lambda x: x["perf"])
        per_seed_auc.append(best["holdout"]["auc"])
        print(f"  seed={seed}: best_nq={best['best_nq']} AUC={best['holdout']['auc']:.4f}")

    return {
        "n_steps": n_steps_value,
        "per_seed_auc": per_seed_auc,
        "mean_auc": sum(per_seed_auc) / len(per_seed_auc),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-values", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    sc = next(s for s in BREAST_CANCER_SCENARIOS if s["name"] == SCENARIO_NAME)
    sc_tag = "bc_s4_focal"  # scenario_tag(sc["name"]) -- mesmo valor, direto

    out_root = BASE / "nstep_sensitivity_test_1"
    out_root.mkdir(parents=True, exist_ok=True)

    baseline = load_baseline_n15(sc_tag)
    print(f"Baseline publicado (N=15, 5 seeds): mean AUC = {baseline['mean']:.4f}")
    print(f"  per-seed: {[round(a, 4) for a in baseline['per_seed']]}")

    results = {"baseline_n15": baseline}
    for n_val in args.n_values:
        results[f"n{n_val}"] = run_for_n(
            n_val, args.seeds, dict(sc["overrides"]), sc_tag, out_root
        )

    print(f"\n{'=' * 60}")
    print(f"RESUMO -- sensibilidade a N-step ({SCENARIO_NAME})")
    print(f"{'=' * 60}")
    print(f"N=15 (baseline, 5 seeds):        mean AUC = {baseline['mean']:.4f}")
    for n_val in args.n_values:
        r = results[f"n{n_val}"]
        print(f"N={n_val} ({len(args.seeds)} seeds):              mean AUC = {r['mean_auc']:.4f}")

    out_path = out_root / "nstep_sensitivity_result.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[OK] Resultado salvo em: {out_path}")


if __name__ == "__main__":
    main()
