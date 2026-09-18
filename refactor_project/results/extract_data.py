#!/usr/bin/env python3
"""
extract_results.py — Extrai métricas do JSON mais recente de cada subpasta
de cada publication_out_*, usando a estrutura real:
  best_rlqcv_per_seed[i].holdout / holdout_noisy
"""

import json
from pathlib import Path
import sys

import numpy as np

BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")
METRICS = ["auc", "acc", "f1", "sens@thr*", "thr_star"]


def find_latest_json(folder: Path) -> Path | None:
    candidates = list(folder.glob("results_*.json"))
    if not candidates:
        return None
    return sorted(candidates)[-1]  # timestamp no nome garante ordem lexicográfica


def extract_from_json(json_path: Path) -> dict | None:
    try:
        data = json.loads(json_path.read_text())
    except Exception as e:
        return {"error": str(e)}

    seeds_data = data.get("best_rlqcv_per_seed", [])
    if not seeds_data:
        return {"error": "best_rlqcv_per_seed não encontrado"}

    holdout_metrics = {m: [] for m in METRICS}
    holdout_noisy_metrics = {m: [] for m in METRICS}
    costs = []

    for s in seeds_data:
        for m in METRICS:
            v = s.get("holdout", {}).get(m)
            if v is not None:
                holdout_metrics[m].append(v)
            v2 = s.get("holdout_noisy", {}).get(m)
            if v2 is not None:
                holdout_noisy_metrics[m].append(v2)
        c = s.get("cost")
        if c is not None:
            costs.append(c)

    def summarize(d):
        out = {}
        for m, vals in d.items():
            if vals:
                out[m] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                    "per_seed": [round(v, 4) for v in vals],
                }
        return out

    return {
        "n_seeds": len(seeds_data),
        "holdout": summarize(holdout_metrics),
        "holdout_noisy": summarize(holdout_noisy_metrics),
        "cost": {
            "mean": round(float(np.mean(costs)), 2) if costs else None,
            "std": round(float(np.std(costs)), 2) if costs else None,
        },
        "scenario": data.get("scenario", {}).get("name", "?"),
    }


def main():
    pub_dirs = sorted(BASE.glob("publication_out_*"))
    if not pub_dirs:
        print(f"[ERRO] Nenhuma pasta publication_out_* encontrada em {BASE}")
        sys.exit(1)

    all_results = {}

    for pub_dir in pub_dirs:
        dataset = pub_dir.name.replace("publication_out_", "")
        all_results[dataset] = {}

        scenario_dirs = sorted(
            [d for d in pub_dir.iterdir() if d.is_dir() and not d.name.startswith("ALL_")]
        )

        for scenario_dir in scenario_dirs:
            latest = find_latest_json(scenario_dir)
            if latest is None:
                all_results[dataset][scenario_dir.name] = {"error": "no results_*.json"}
                continue
            result = extract_from_json(latest)
            all_results[dataset][scenario_dir.name] = {
                "file": latest.name,
                **result,
            }

    # ── Pretty print ────────────────────────────────────────────────
    print(f"\n{'=' * 95}")
    print(f"  RESULTADOS — {len(all_results)} datasets")
    print(f"{'=' * 95}")
    print(
        f"{'Dataset':<20} {'Cenário':<30} {'AUC':>8} {'±':>6} {'ACC':>8} {'±':>6} {'F1':>8} {'±':>6} {'Cost':>7}"
    )
    print("─" * 95)

    for dataset, scenarios in all_results.items():
        for scenario, info in scenarios.items():
            if "error" in info:
                print(f"  {dataset:<20} {scenario:<30}  ERRO: {info['error']}")
                continue

            h = info.get("holdout", {})
            auc = h.get("auc", {})
            acc = h.get("acc", {})
            f1 = h.get("f1", {})
            cost = info.get("cost", {})

            auc_m = f"{auc.get('mean', 0):.4f}" if auc else "  —   "
            auc_s = f"{auc.get('std', 0):.4f}" if auc else "  —   "
            acc_m = f"{acc.get('mean', 0):.4f}" if acc else "  —   "
            acc_s = f"{acc.get('std', 0):.4f}" if acc else "  —   "
            f1_m = f"{f1.get('mean', 0):.4f}" if f1 else "  —   "
            f1_s = f"{f1.get('std', 0):.4f}" if f1 else "  —   "
            cost_m = f"{cost.get('mean', 0):.1f}" if cost.get("mean") else "  —  "

            print(
                f"  {dataset:<20} {scenario:<30} {auc_m:>8} {auc_s:>6} {acc_m:>8} {acc_s:>6} {f1_m:>8} {f1_s:>6} {cost_m:>7}"
            )
        print()

    # ── Salva JSON consolidado ───────────────────────────────────────
    out_path = Path("./all_results.json")
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[OK] JSON consolidado salvo em: {out_path}")


if __name__ == "__main__":
    main()
