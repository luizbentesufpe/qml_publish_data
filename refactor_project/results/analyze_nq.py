"""
RL-QAS — Análise de nq Realizado por Dataset e Cenário
Estrutura confirmada: data["best_rlqcv_per_seed"][i]["nq"] e ["best_nq"]
                      data["runs"][i]["rlqcv"]["4"] e ["6"] (ambos os nq testados)

Uso:
    python analyze_nq_rlqas.py --root /caminho/para/publication_out/
    python analyze_nq_rlqas.py --root . --output nq_analysis.csv --verbose

O script descobre automaticamente todos os results_*.json em subpastas.
"""

import argparse
import glob
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Mapeamento de nomes ───────────────────────────────────────────────────────

DATASET_HINTS = {
    "cross_circle": "Cross/Circle",
    "cc_": "Cross/Circle",
    "banknote": "Banknote",
    "bn_": "Banknote",
    "blobs": "Blobs",
    "bl_": "Blobs",
    "bc_wisc": "BC Wisconsin",
    "bc_": "BC Wisconsin",
    "conc": "Conc. Circles",
    "cc2_": "Conc. Circles",
    "make_moons": "Make Moons",
    "mm_": "Make Moons",
    "iris": "Iris",
    "iris_": "Iris",
    "mnist": "MNIST",
    "mn_": "MNIST",
    "stripes": "Stripes",
    "st_": "Stripes",
    "higgs": "HIGGS",
}

SCENARIO_ORDER = ["s0", "s1", "s2", "s3", "s4"]


def detect_dataset(data: dict, fpath: str) -> str:
    """Tenta identificar o dataset do JSON."""
    # 1. Campo scenario.dataset
    ds = data.get("scenario", {}).get("dataset", "")
    if ds:
        for hint, name in DATASET_HINTS.items():
            if hint in ds.lower():
                return name
        return ds

    # 2. Nome do arquivo / pasta
    path_str = fpath.lower()
    for hint, name in DATASET_HINTS.items():
        if hint in path_str:
            return name

    return "unknown"


def detect_scenario(data: dict, fpath: str) -> str:
    """Tenta identificar o cenário (s0..s4) do JSON."""
    # 1. Campo scenario.name / tag
    tag = data.get("scenario", {}).get("tag", "")
    name = data.get("scenario", {}).get("name", "")
    for s in SCENARIO_ORDER:
        for src in [tag, name, fpath.lower()]:
            # Match "s0", "s1", etc., como palavra/token
            if re.search(r"(?<![a-z0-9])" + s + r"(?![a-z0-9])", src):
                return s.upper()

    # 2. Overrides como proxy
    ov = data.get("scenario", {}).get("overrides", {})
    use_focal = ov.get("use_focal", False)
    hard_block = ov.get("hard_block_budget", False)
    freeze_enc = ov.get("freeze_enc_params", True)
    thr_policy = ov.get("thr_policy", "")
    enc_mode = ov.get("enc_affine_mode", "fixed")

    if freeze_enc or enc_mode == "fixed":
        return "S0"
    if not hard_block and thr_policy != "youden":
        return "S1"
    if not hard_block and thr_policy == "youden":
        return "S2"
    if hard_block and not use_focal:
        return "S3"
    if hard_block and use_focal:
        return "S4"

    return "S?"


def parse_seeds(data: dict) -> list:
    """
    Extrai lista de dicts por seed com:
      seed, nq_chosen, best_nq_raw, auc, acc, f1, sens,
      auc_noisy, cost, depth, cnot, alpha_max, alpha_min,
      nq_4_cost, nq_4_auc, nq_6_cost, nq_6_auc
    """
    results = []
    per_seed = data.get("best_rlqcv_per_seed", [])
    runs_by_seed = {r["seed"]: r for r in data.get("runs", [])}

    for entry in per_seed:
        seed = entry.get("seed", -1)

        # nq escolhido pelo agente (melhor entre nq=4 e nq=6)
        nq_chosen = entry.get("n_qubits", entry.get("nq", None))
        # best_nq: nq realizado dentro do run nq=4 (pode ter ADD e chegar em 5)
        best_nq = entry.get("best_nq", nq_chosen)

        holdout = entry.get("holdout", {})
        h_noisy = entry.get("holdout_noisy", {})
        cost_d = entry.get("measured_cost", {})
        enc = entry.get("enc_params", {})
        alpha = enc.get("alpha", [])

        row = {
            "seed": seed,
            "nq_chosen": int(nq_chosen) if nq_chosen is not None else None,
            "best_nq_raw": int(best_nq) if best_nq is not None else None,
            "auc": holdout.get("auc", None),
            "acc": holdout.get("acc", None),
            "f1": holdout.get("f1", None),
            "sens": holdout.get("sens@thr*", None),
            "auc_noisy": h_noisy.get("auc", None),
            "cost": entry.get("cost", None),
            "depth": cost_d.get("depth_mean", None),
            "cnot": cost_d.get("cnot_mean", None),
            "alpha_max": float(max(alpha)) if alpha else None,
            "alpha_min": float(min(alpha)) if alpha else None,
            "alpha_spread": float(max(alpha) - min(alpha)) if alpha else None,
        }

        # Dados dos dois runs (nq=4 e nq=6) para análise comparativa
        run = runs_by_seed.get(seed, {})
        rlqcv = run.get("rlqcv", {})

        for nq_key in ["4", "6"]:
            nq_run = rlqcv.get(nq_key, {})
            meas = nq_run.get("measured_cost", {})
            h_run = nq_run.get("holdout", {})
            best_nq_run = nq_run.get("best_n_qubits", int(nq_key))
            row[f"nq{nq_key}_best_nq"] = int(best_nq_run)
            row[f"nq{nq_key}_cost"] = nq_run.get("cost", None)
            row[f"nq{nq_key}_depth"] = meas.get("depth_mean", None)
            row[f"nq{nq_key}_cnot"] = meas.get("cnot_mean", None)
            row[f"nq{nq_key}_auc"] = h_run.get("auc", None)
            row[f"nq{nq_key}_acc"] = h_run.get("acc", None)
            row[f"nq{nq_key}_proxy_rl"] = nq_run.get("best_proxy_rl", None)

        # Pareto
        pareto = run.get("pareto", [])
        costs_pareto = {str(p["n_qubits"]): p["cost"] for p in pareto}
        row["pareto_nq4_cost"] = costs_pareto.get("4", None)
        row["pareto_nq6_cost"] = costs_pareto.get("6", None)
        row["pareto_winner"] = (
            "nq4"
            if (row["pareto_nq4_cost"] or 999) < (row["pareto_nq6_cost"] or 999)
            else "nq6"
            if row["pareto_nq6_cost"] is not None
            else "nq4"
        )

        results.append(row)
    return results


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Analisa nq realizado em todos os datasets RL-QAS"
    )
    parser.add_argument("--root", default=".", help="Pasta raiz com subpastas de resultados")
    parser.add_argument("--output", default="nq_analysis_all.csv")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # Descoberta de arquivos
    pattern = os.path.join(args.root, "**", "results_*.json")
    files = sorted(glob.glob(pattern, recursive=True))

    if not files:
        # Tenta sem subpastas
        files = sorted(glob.glob(os.path.join(args.root, "results_*.json")))

    if not files:
        print(f"[ERRO] Nenhum results_*.json encontrado em: {args.root}")
        print("       Use --root /caminho/para/publication_out/")
        return

    print(f"Encontrados {len(files)} arquivos JSON\n")

    all_rows = []

    for fpath in files:
        with open(fpath) as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"[SKIP] {fpath}: {e}")
                continue

        dataset = detect_dataset(data, fpath)
        scenario = detect_scenario(data, fpath)
        seeds = parse_seeds(data)

        if not seeds:
            print(f"[SKIP] {fpath}: sem best_rlqcv_per_seed")
            continue

        for row in seeds:
            row["dataset"] = dataset
            row["scenario"] = scenario
            row["file"] = os.path.basename(fpath)
            all_rows.append(row)

        if args.verbose:
            nqs = [r["nq_chosen"] for r in seeds]
            bnqs = [r["best_nq_raw"] for r in seeds]
            aucs = [r["auc"] for r in seeds if r["auc"] is not None]
            print(
                f"{dataset:20s} | {scenario:4s} | nq_chosen={nqs} | best_nq_raw={bnqs} | AUC_mean={np.mean(aucs):.4f}"
            )

    if not all_rows:
        print("[ERRO] Nenhum dado extraído.")
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(args.output, index=False)
    print(f"\nCSV completo salvo: {args.output}  ({len(df)} linhas)")

    # ════════════════════════════════════════════════════════════════════════
    # ANÁLISE H5: O agente converge para nq estável por dataset?
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("H5 — NQ ESCOLHIDO (melhor entre nq=4 e nq=6) por Dataset × Cenário")
    print("=" * 72)
    print("  Formato: mode [min–max] (std)  — se std=0: 100% consistente\n")

    grp = df.groupby(["dataset", "scenario"])["nq_chosen"]
    summary = grp.agg(
        mode=lambda x: int(pd.Series(x).mode().iloc[0]),
        mean="mean",
        std="std",
        min="min",
        max="max",
        n="count",
    ).reset_index()

    # Pivot para visualização
    datasets = sorted(summary["dataset"].unique())
    scenarios = sorted(
        summary["scenario"].unique(),
        key=lambda s: SCENARIO_ORDER.index(s.lower()) if s.lower() in SCENARIO_ORDER else 99,
    )

    col_w = max(len(d) for d in datasets) + 2
    header = f"{'Dataset':<{col_w}}" + "".join(f"{sc:>18}" for sc in scenarios)
    print(header)
    print("-" * len(header))

    for ds in datasets:
        row_str = f"{ds:<{col_w}}"
        for sc in scenarios:
            sel = summary[(summary.dataset == ds) & (summary.scenario == sc)]
            if sel.empty:
                row_str += f"{'—':>18}"
            else:
                r = sel.iloc[0]
                stable = "✓" if r["std"] == 0 or pd.isna(r["std"]) else " "
                cell = f"{stable}nq={r['mode']} (σ={r['std']:.1f})"
                row_str += f"{cell:>18}"
        print(row_str)

    # ════════════════════════════════════════════════════════════════════════
    # ANÁLISE: best_nq_raw — nq realizado dentro do run (ADD pode aumentar)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("NQ REALIZADO DENTRO DO RUN (best_nq_raw) — ADD_QUBIT em ação")
    print("  Compara nq_chosen (solicitado) vs best_nq_raw (realizado pelo agente)")
    print("=" * 72)

    diverge = df[df["nq_chosen"] != df["best_nq_raw"]]
    if diverge.empty:
        print("  Nenhum caso: agente não usou ADD_QUBIT além do nq inicial em nenhum seed.")
    else:
        print(f"  {len(diverge)} seeds onde best_nq_raw ≠ nq_chosen:\n")
        for _, r in diverge.iterrows():
            print(
                f"  {r['dataset']:20s} | {r['scenario']:4s} | seed={r['seed']} | "
                f"nq_chosen={r['nq_chosen']} → best_nq_raw={r['best_nq_raw']} "
                f"(AUC={r['auc']:.4f}, cost={r['cost']:.1f})"
            )

    # ════════════════════════════════════════════════════════════════════════
    # ANÁLISE: nq=4 vs nq=6 — qual vence por proxy_rl?
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("NQ=4 vs NQ=6 — Quem vence por proxy_rl? (agente escolhe o melhor)")
    print("=" * 72)

    winner_counts = (
        df.groupby(["dataset", "scenario"])["nq_chosen"]
        .apply(lambda x: pd.Series(x).value_counts().to_dict())
        .reset_index()
    )

    wins4 = df[df["nq_chosen"] == 4].groupby(["dataset", "scenario"]).size()
    wins6 = df[df["nq_chosen"] == 6].groupby(["dataset", "scenario"]).size()
    wins5 = df[df["nq_chosen"] == 5].groupby(["dataset", "scenario"]).size()

    print(
        f"\n  {'Dataset':20s} {'Cenário':6s}  {'nq=4 wins':>10} {'nq=5 wins':>10} {'nq=6 wins':>10}  Conclusão"
    )
    print("  " + "-" * 70)
    for ds in datasets:
        for sc in scenarios:
            w4 = wins4.get((ds, sc), 0)
            w5 = wins5.get((ds, sc), 0)
            w6 = wins6.get((ds, sc), 0)
            total = w4 + w5 + w6
            if total == 0:
                continue
            if w4 == total:
                concl = "→ preferência clara por nq=4"
            elif w6 == total:
                concl = "→ preferência clara por nq=6"
            elif w4 > w6:
                concl = f"→ maioria nq=4 ({w4}/{total})"
            elif w6 > w4:
                concl = f"→ maioria nq=6 ({w6}/{total})"
            else:
                concl = "→ empate"
            print(f"  {ds:20s} {sc:6s}  {w4:>10} {w5:>10} {w6:>10}  {concl}")

    # ════════════════════════════════════════════════════════════════════════
    # ANÁLISE: Custo nq=4 vs nq=6 (ambos com AUC=1)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("CUSTO MÉDIO: nq=4 vs nq=6 (mesmo AUC — agente economiza qubits?)")
    print("=" * 72)

    cost_cols = df[
        ["dataset", "scenario", "seed", "nq4_cost", "nq6_cost", "nq4_auc", "nq6_auc"]
    ].dropna()
    if not cost_cols.empty:
        cost_grp = (
            cost_cols.groupby(["dataset", "scenario"])
            .agg(
                nq4_cost_mean=("nq4_cost", "mean"),
                nq6_cost_mean=("nq6_cost", "mean"),
                nq4_auc_mean=("nq4_auc", "mean"),
                nq6_auc_mean=("nq6_auc", "mean"),
            )
            .reset_index()
        )

        print(
            f"\n  {'Dataset':20s} {'Cenário':6s}  {'cost_nq4':>10} {'cost_nq6':>10}  "
            f"{'AUC_nq4':>8} {'AUC_nq6':>8}  Δcost(nq6-nq4)"
        )
        print("  " + "-" * 80)
        for _, r in cost_grp.iterrows():
            delta = (r.nq6_cost_mean or 0) - (r.nq4_cost_mean or 0)
            sign = (
                "↑ nq6 mais caro"
                if delta > 0.5
                else "↓ nq6 mais barato"
                if delta < -0.5
                else "≈ similar"
            )
            print(
                f"  {r.dataset:20s} {r.scenario:6s}  {r.nq4_cost_mean:>10.2f} {r.nq6_cost_mean:>10.2f}  "
                f"{r.nq4_auc_mean:>8.4f} {r.nq6_auc_mean:>8.4f}  {delta:+.2f} ({sign})"
            )

    # ════════════════════════════════════════════════════════════════════════
    # ANÁLISE: Alpha max por dataset (feature mais amplificada)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("ENCODING: Alpha_max médio e spread (max-min) por Dataset × Cenário")
    print("  Alpha perto de 0.5 = init · Alpha >> 0.5 = feature amplificada")
    print("=" * 72)

    alpha_grp = (
        df.groupby(["dataset", "scenario"])
        .agg(
            alpha_max_mean=("alpha_max", "mean"),
            alpha_min_mean=("alpha_min", "mean"),
            alpha_spread_mean=("alpha_spread", "mean"),
        )
        .reset_index()
    )

    print(
        f"\n  {'Dataset':20s} {'Cenário':6s}  {'α_max':>8} {'α_min':>8} {'α_spread':>10}  Interpretação"
    )
    print("  " + "-" * 75)
    for _, r in alpha_grp.iterrows():
        if pd.isna(r.alpha_max_mean):
            continue
        if r.alpha_max_mean > 0.8:
            interp = "→ feature discriminativa forte encontrada"
        elif r.alpha_spread_mean < 0.05:
            interp = "→ encoding uniforme (features igualmente pesadas)"
        else:
            interp = "→ diferenciação moderada entre features"
        print(
            f"  {r.dataset:20s} {r.scenario:6s}  {r.alpha_max_mean:>8.3f} "
            f"{r.alpha_min_mean:>8.3f} {r.alpha_spread_mean:>10.3f}  {interp}"
        )

    # ════════════════════════════════════════════════════════════════════════
    # ANÁLISE: Pareto — custo vs performance
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("PARETO: nq que domina na fronteira custo × AUC por dataset")
    print("=" * 72)
    pareto_wins = df.groupby(["dataset", "scenario"])["pareto_winner"].value_counts()
    pareto_df = pareto_wins.reset_index()
    pareto_df.columns = ["dataset", "scenario", "pareto_winner", "count"]
    for ds in datasets:
        for sc in scenarios:
            sel = pareto_df[(pareto_df.dataset == ds) & (pareto_df.scenario == sc)]
            if sel.empty:
                continue
            best = sel.sort_values("count", ascending=False).iloc[0]
            total = sel["count"].sum()
            print(
                f"  {ds:20s} | {sc:4s} | Pareto winner: {best.pareto_winner} "
                f"({best['count']}/{total} seeds)"
            )

    # ════════════════════════════════════════════════════════════════════════
    # SUMÁRIO H5
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("SUMÁRIO H5 — 'O agente descobre o nq ótimo autonomamente?'")
    print("=" * 72)

    consistent_total = 0
    inconsistent = []
    for ds in datasets:
        for sc in scenarios:
            sel = summary[(summary.dataset == ds) & (summary.scenario == sc)]
            if sel.empty:
                continue
            r = sel.iloc[0]
            std_val = r["std"] if not pd.isna(r["std"]) else 0.0
            if std_val == 0.0:
                consistent_total += 1
            else:
                inconsistent.append(f"{ds}/{sc} (σ={std_val:.2f})")

    total_cases = consistent_total + len(inconsistent)
    print(f"\n  Casos com nq 100% consistente entre seeds: {consistent_total}/{total_cases}")
    if inconsistent:
        print(f"  Casos com variação de nq entre seeds ({len(inconsistent)}):")
        for c in inconsistent:
            print(f"    {c}")
    else:
        print("  → H5 confirmada: nq converge deterministicamente em todos os casos.")

    print(f"\n  ADD_QUBIT ativo (best_nq_raw > nq_chosen) em {len(diverge)} seeds:")
    if not diverge.empty:
        for ds in diverge["dataset"].unique():
            cnt = len(diverge[diverge.dataset == ds])
            print(f"    {ds}: {cnt} seeds")

    print(f"\n  Arquivo CSV completo: {args.output}")
    print("  Colunas úteis para a tese: nq_chosen, best_nq_raw, nq4_cost, nq6_cost,")
    print("    nq4_auc, nq6_auc, alpha_max, alpha_spread, pareto_winner\n")


if __name__ == "__main__":
    main()
