"""
main_blobs.py  (refatorado)
===========================
Ablation S0→S4 no dataset Blobs (sklearn), incluindo varredura de
escalabilidade em alta dimensionalidade (2, 4, 8, 16, 32 features).
Mesmo padrão estrutural do main_breast_cancer.py / main_iris.py
refatorados:

  - Scenarios importados de refactor_project.config.ablation.blobs
  - Worker por seed em run_one_blobs._run_one_seed_blobs
  - Paralelismo via joblib.Parallel + loky
  - Flag DEBUG para rodar com ConfigDebug (episódios mínimos)
  - Output em publication_out_blobs/  (normal)
              ou debug_out_blobs/      (DEBUG=True)

Dataset:
  sklearn.datasets.make_blobs — classes linearmente separáveis por
  construção. Caso mais "fácil" do framework — controle de sanidade.

  Por padrão roda ALL_BLOBS_SCENARIOS (S0-S4 em 2D + bl_hd_d{4,8,16,32}
  usando a config "full pipeline" do S4). Use --scenarios para
  restringir.

Uso:
    python main_blobs.py                          # tudo (S0-S4 + high-dim)
    python main_blobs.py --debug                   # debug rápido
    python main_blobs.py --scenarios bl_s0_baseline bl_s4_focal
    python main_blobs.py --scenarios bl_hd_d4 bl_hd_d8 bl_hd_d16 bl_hd_d32
"""

# ── stdlib ────────────────────────────────────────────────────────────
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

# ── terceiros ─────────────────────────────────────────────────────────
import matplotlib

from refactor_project.config.ablation.blobs import ALL_BLOBS_SCENARIOS

matplotlib.use("Agg")
import numpy as np
from sklearn.calibration import Parallel, delayed
from torch import multiprocessing

# ── projeto — config ──────────────────────────────────────────────────
from refactor_project.config.config import Config
from refactor_project.config.config_debug import ConfigDebug
from refactor_project.config.util import apply_overrides, scenario_tag

# ── projeto — runner isolado por seed ────────────────────────────────
from refactor_project.main.runner.run_one_blobs import _run_one_seed_blobs

# ── projeto — utilitários ─────────────────────────────────────────────
from refactor_project.model.math.ci import mean_ci_bootstrap, mean_ci_t
from refactor_project.model.math.cost import pareto_front
from refactor_project.util.util import (
    Logger,
    _pearson,
    _plot_alpha_bar_blobs,
    _spearman,
    dump_run_metadata,
)

# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════


def main_blobs(
    DEBUG: bool = False,
    scenario_filter: Optional[List[str]] = None,
) -> None:
    """
    Ablation S0→S4 (+ varredura de alta dimensionalidade) no dataset Blobs.

    Protocolo idêntico ao main_breast_cancer() / main_iris():
      - 5 seeds × 5 cenários  (1 seed em DEBUG)
      - 4 qubits fixos
      - 80/20 holdout estratificado
      - 400 episódios por run  (1 em DEBUG)
      - Paralelismo via joblib.Parallel (n_jobs = n_seeds × n_qubits)

    scenario_filter : se fornecido, roda só os cenários cujo "name"
                       está nessa lista (ex.: rodar só os de alta
                       dimensionalidade separadamente).
    """
    print(f"\n{'=' * 68}")
    print("  ABLATION — Blobs (sklearn, controle linearmente separável)")
    mode_str = "DEBUG" if DEBUG else "PUBLICAÇÃO"
    print(f"  Modo: {mode_str}")
    print(f"{'=' * 68}\n")

    # ── config base ───────────────────────────────────────────────────
    if DEBUG:
        cfg0 = ConfigDebug()
        root_out = Path("debug_out_blobs")
        SEEDS = [0]
    else:
        cfg0 = Config()
        root_out = Path("publication_out_blobs")
        SEEDS = [0, 1, 2, 3, 4]

    root_out.mkdir(parents=True, exist_ok=True)

    QUBITS_LIST = [4, 6]
    PERCENT_SEARCH = int(cfg0.percent_search)
    PERCENT_EVAL = int(cfg0.percent_eval)

    scenarios = ALL_BLOBS_SCENARIOS
    if scenario_filter:
        scenarios = [sc for sc in scenarios if sc["name"] in scenario_filter]
        if not scenarios:
            raise ValueError(
                f"scenario_filter={scenario_filter} não bateu com nenhum "
                f"nome em ALL_BLOBS_SCENARIOS."
            )

    print(f"[scenarios] rodando {len(scenarios)} cenário(s): {[sc['name'] for sc in scenarios]}")

    all_scenarios_results: List[Dict[str, Any]] = []

    # ── loop de cenários ─────────────────────────────────────────────

    for sc in scenarios:
        sc_name = str(sc["name"])
        sc_over = dict(sc.get("overrides", {}))
        sc_tag_ = scenario_tag(sc_name)
        sc_sem = str(sc.get("semantics_flag", "strong"))
        sc_note = str(sc.get("notes", ""))
        # n_features/cluster_std são chaves do cenário, IRMÃS de "overrides"
        # (não fazem parte de Config — ver comentário em scenarios_blobs.py
        # e run_one_blobs.py sobre por que apply_overrides os rejeitaria)
        n_features = int(sc.get("n_features", 2))
        cluster_std = float(sc.get("cluster_std", 1.0))

        print(f"\n{'─' * 68}")
        print(f"  Cenário: {sc_name}  [{sc_tag_}]  (n_features={n_features})")
        print(f"{'─' * 68}")

        sc_dir = root_out / sc_tag_
        (sc_dir / "logs").mkdir(parents=True, exist_ok=True)
        logger = Logger(sc_dir / "logs")

        cfg_base = apply_overrides(cfg0, sc_over)

        dump_run_metadata(
            logger,
            cfg_base,
            extra={
                "scenario": sc_name,
                "scenario_tag": sc_tag_,
                "semantics_flag": sc_sem,
                "notes": sc_note,
                "overrides": sc_over,
                "dataset": "blobs",
                "n_features": n_features,
                "cluster_std": cluster_std,
                "percent_search": PERCENT_SEARCH,
                "percent_eval": PERCENT_EVAL,
                "seeds": SEEDS,
                "qubits_list": QUBITS_LIST,
            },
        )

        # CSV correlação proxy vs AUC final
        corr_csv = sc_dir / "rl_proxy_vs_final.csv"
        if not corr_csv.exists():
            with open(corr_csv, "w", newline="") as f:
                csv.writer(f).writerow(
                    [
                        "scenario_tag",
                        "seed",
                        "nq_requested",
                        "best_nq",
                        "best_proxy_rl",
                        "final_auc_nested",
                    ]
                )

        # ── Paralelismo: n_jobs = seeds × qubits ─────────────────────
        N_JOBS = min(len(SEEDS) * len(QUBITS_LIST), multiprocessing.cpu_count())
        print(f"[parallel] {len(SEEDS)} seeds × {len(QUBITS_LIST)} qubits → n_jobs={N_JOBS}")

        raw_results = Parallel(
            n_jobs=N_JOBS,
            backend="loky",
            verbose=10,
        )(
            delayed(_run_one_seed_blobs)(
                seed=seed,
                nq=nq,
                sc_name=sc_name,
                sc_tag=sc_tag_,
                cfg_base=cfg_base,
                sc_dir=sc_dir,
                PERCENT_SEARCH=PERCENT_SEARCH,
                PERCENT_EVAL=PERCENT_EVAL,
                n_features=n_features,
                cluster_std=cluster_std,
            )
            for seed in SEEDS
            for nq in QUBITS_LIST
        )

        # ── Agrega resultados dos workers ─────────────────────────────
        by_seed: Dict[int, Dict[str, Any]] = defaultdict(dict)
        all_pareto: List[Dict[str, Any]] = []

        for res in raw_results:
            s, nq_res = res["seed"], res["nq"]
            by_seed[s][str(nq_res)] = res
            all_pareto.append(
                {"seed": s, "n_qubits": nq_res, "cost": res["cost"], "perf": res["perf"]}
            )

        scenario_runs: List[Dict[str, Any]] = []

        for seed in SEEDS:
            rlqcv = by_seed[seed]
            pareto_points = [p for p in all_pareto if p["seed"] == seed]

            try:
                with open(corr_csv, "a", newline="") as f:
                    w = csv.writer(f)
                    for nq_str, obj in rlqcv.items():
                        w.writerow(
                            [
                                str(sc_tag_),
                                int(seed),
                                int(nq_str),
                                obj["best_nq"],
                                (
                                    ""
                                    if obj["best_proxy_rl"] is None
                                    else float(obj["best_proxy_rl"])
                                ),
                                float(obj["nested_cv"]["auc_mean"]),
                            ]
                        )
            except Exception as e:
                logger.log_to_file("corr", f"[WARN] corr csv: {e}")

            best: Optional[Dict[str, Any]] = max(
                rlqcv.values(),
                key=lambda x: x["perf"],
                default=None,
            )
            if best is not None:
                best = {"seed": int(seed), "n_qubits": best["nq"], **best}

            scenario_runs.append(
                {
                    "scenario": sc_name,
                    "seed": int(seed),
                    "percent_search": int(PERCENT_SEARCH),
                    "percent_eval": int(PERCENT_EVAL),
                    "holdout_frac": float(cfg_base.holdout_frac),
                    "rlqcv": {
                        k: {
                            "best_n_qubits": v["best_nq"],
                            "best_proxy_rl": v["best_proxy_rl"],
                            "arch_mat": v["arch_mat"],
                            "nested_cv": v["nested_cv"],
                            "holdout": v["holdout"],
                            "perf": v["perf"],
                            "cost": v["cost"],
                            "budgets": v["budgets"],
                            "measured_cost": v["measured_cost"],
                            "enc_params": v["enc_params"],
                        }
                        for k, v in rlqcv.items()
                    },
                    "best_rlqcv": best,
                    "pareto": pareto_points,
                }
            )

        # ── Barplot α por cenário ─────────────────────────────────────
        try:
            alpha_per_seed: List[Optional[np.ndarray]] = []
            for r in scenario_runs:
                best_r = r.get("best_rlqcv", {})
                enc = (best_r or {}).get("enc_params", {})
                a = enc.get("alpha", None)
                if a is not None:
                    alpha_per_seed.append(np.asarray(a, dtype=np.float32))

            if alpha_per_seed:
                bar_path = sc_dir / f"alpha_bar_{sc_tag_}.png"
                _plot_alpha_bar_blobs(
                    alpha_per_seed=alpha_per_seed,
                    out_path=str(bar_path),
                    title=(
                        f"α convergido — {sc_name}\n(média ± std  ·  {len(alpha_per_seed)} seeds  ·  d={n_features})"
                    ),
                )
                print(f"[OK] Barplot α: {bar_path}")
            else:
                print(f"[WARN] Sem α disponíveis para barplot: {sc_tag_}")
        except Exception as e:
            print(f"[WARN] Barplot α falhou para {sc_tag_}: {e}")

        # ── Métricas agregadas ────────────────────────────────────────
        best_per_seed = [r["best_rlqcv"] for r in scenario_runs]
        perf_list = [b["perf"] for b in best_per_seed if b is not None]

        if str(cfg_base.ci_method).lower() == "bootstrap":
            perf_mean, perf_lo, perf_hi = mean_ci_bootstrap(
                perf_list,
                B=int(cfg_base.bootstrap_B),
                alpha=float(cfg_base.ci_alpha),
                seed=0,
            )
        else:
            perf_mean, perf_lo, perf_hi = mean_ci_t(perf_list, alpha=float(cfg_base.ci_alpha))

        pf = pareto_front([p for r in scenario_runs for p in r.get("pareto", [])])

        scenario_result: Dict[str, Any] = {
            "scenario": {
                "name": sc_name,
                "tag": sc_tag_,
                "overrides": sc_over,
                "semantics_flag": sc_sem,
                "notes": sc_note,
                "dataset": "blobs",
                "n_features": n_features,
                "cluster_std": cluster_std,
            },
            "meta": {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "seeds": SEEDS,
                "percent_search": int(PERCENT_SEARCH),
                "percent_eval": int(PERCENT_EVAL),
                "holdout_frac": float(cfg_base.holdout_frac),
                "qubits_list": QUBITS_LIST,
                "ci_method": str(cfg_base.ci_method),
                "ci_alpha": float(cfg_base.ci_alpha),
                "bootstrap_B": int(cfg_base.bootstrap_B),
            },
            "best_rlqcv_per_seed": best_per_seed,
            "rlqcv_perf_ci95": {
                "mean": float(perf_mean),
                "ci95": [float(perf_lo), float(perf_hi)],
                "per_seed": [float(x) for x in perf_list],
            },
            "baselines": {},
            "pareto_front": pf,
            "runs": scenario_runs,
        }

        # ── Correlação proxy vs AUC final ─────────────────────────────
        try:
            rows = []
            with open(corr_csv, "r") as f:
                for row in csv.DictReader(f):
                    try:
                        bp = float(row["best_proxy_rl"])
                        fa = float(row["final_auc_nested"])
                        if np.isfinite(bp) and np.isfinite(fa):
                            rows.append((bp, fa))
                    except Exception:
                        pass
            if len(rows) >= 2:
                xs = [a for a, _ in rows]
                ys = [b for _, b in rows]
                pr = _pearson(xs, ys)
                sr = _spearman(xs, ys)
                logger.log_to_file(
                    "corr",
                    f"[CORR] scenario={sc_tag_} n={len(rows)} "
                    f"pearson={pr:.3f} spearman={sr:.3f} (rl_proxy vs final_auc)",
                )
                scenario_result["corr_rlproxy_vs_finalauc"] = {
                    "n": int(len(rows)),
                    "pearson": float(pr),
                    "spearman": float(sr),
                }
        except Exception as e:
            logger.log_to_file("corr", f"[WARN] correlação falhou: {e}")

        # ── Salva JSON do cenário ─────────────────────────────────────
        out_path = sc_dir / f"results_{sc_tag_}.json"
        out_path.write_text(json.dumps(scenario_result, indent=2), encoding="utf-8")
        print(f"[OK] Saved scenario: {out_path}")

        all_scenarios_results.append(
            {
                "scenario": {
                    "name": sc_name,
                    "tag": sc_tag_,
                    "overrides": sc_over,
                    "semantics_flag": sc_sem,
                    "notes": sc_note,
                },
                "summary": {
                    "rlqcv_perf_ci95": scenario_result["rlqcv_perf_ci95"],
                    "baselines": scenario_result["baselines"],
                    "pareto_front": scenario_result["pareto_front"],
                },
                "results_file": str(out_path),
            }
        )

    # End of loop de cenários

    # ── Índice agregado ───────────────────────────────────────────────
    agg = {
        "meta": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": "blobs",
            "n_scenarios": len(all_scenarios_results),
        },
        "scenarios": all_scenarios_results,
    }
    agg_path = root_out / "ALL_SCENARIOS_INDEX.json"
    agg_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"[OK] Saved aggregate index: {agg_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Ablation study on Blobs dataset (incl. testes de alta dimensionalidade)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in DEBUG mode (minimal episodes, 1 seed)",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=None,
        help="Roda só os cenários com esses nomes (default: todos, S0-S4 + high-dim)",
    )
    args = parser.parse_args()

    main_blobs(DEBUG=args.debug, scenario_filter=args.scenarios)
