"""
verify_higgs_by_scenario.py
==============================
Duas verificacoes, cada cenario (S0-S4) separado:

  1. Ratio HL/LL por cenario -- pra decidir entre as duas narrativas:
     (a) hard budget (S3) causa a queda no ratio, ou
     (b) capacidade do VQC (independente do budget) e o limite real.

  2. alpha_spread por cenario -- verifica a alegacao nova de que
     'media S1-S4 = 5.10' bate com o valor original citado (5.09).

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 verify_higgs_by_scenario.py
"""

import json
from pathlib import Path

import numpy as np

BASE = Path(".")
DATASET = "higgs"
LL_INDICES = list(range(0, 21))
HL_INDICES = list(range(21, 28))

SCENARIO_FILES = {
    "S0": "higgs_s0_baseline",
    "S1": "higgs_s1_enc_param",
    "S2": "higgs_s2_thr_soft_youden",
    "S3": "higgs_s3_hard_budget",
    "S4": "higgs_s4_focal",
}


def load_alphas_for_scenario(tag: str):
    path = BASE / f"publication_out_{DATASET}" / tag / f"results_{tag}.json"
    if not path.exists():
        print(f"  [AVISO] nao encontrado: {path}")
        return None
    d = json.loads(path.read_text())
    alphas = []
    for run in d.get("runs", d.get("best_rlqcv_per_seed", [])):
        entries = run.get("rlqcv", {}).values() if "rlqcv" in run else [run]
        for entry in entries:
            alpha = entry.get("enc_params", {}).get("alpha")
            if alpha and len(alpha) == 28:
                alphas.append(np.array(alpha, dtype=float))
    return np.stack(alphas) if alphas else None


def main():
    print(
        f"{'Cenario':<6} {'n':>4} {'g_LL':>8} {'g_HL':>8} {'ratio':>8} "
        f"{'spread_mean':>12} {'spread_min':>11} {'spread_max':>11}"
    )
    print("-" * 70)

    results = {}
    for label, tag in SCENARIO_FILES.items():
        alphas = load_alphas_for_scenario(tag)
        if alphas is None:
            continue
        g_ll = alphas[:, LL_INDICES].mean()
        g_hl = alphas[:, HL_INDICES].mean()
        ratio = g_hl / g_ll if g_ll > 0 else float("nan")
        spreads = alphas.max(axis=1) - alphas.min(axis=1)
        results[label] = {"ratio": ratio, "spread": spreads, "n": len(alphas)}
        print(
            f"{label:<6} {len(alphas):>4} {g_ll:>8.4f} {g_hl:>8.4f} {ratio:>8.3f} "
            f"{spreads.mean():>12.3f} {spreads.min():>11.3f} {spreads.max():>11.3f}"
        )

    print("\n" + "=" * 70)
    print("TESTE 1: ratio(S1) vs ratio(S3) -- decide a narrativa do trade-off de budget")
    if "S1" in results and "S3" in results:
        r1, r3 = results["S1"]["ratio"], results["S3"]["ratio"]
        print(f"  ratio(S1, sem hard budget) = {r1:.3f}")
        print(f"  ratio(S3, com hard budget) = {r3:.3f}")
        if r1 > r3 + 0.1:
            print("  -> S1 > S3 claramente: hard budget PARECE causar a queda no ratio.")
        elif abs(r1 - r3) <= 0.1:
            print(
                "  -> S1 aprox S3: budget NAO parece ser a causa -- e limite de capacidade do VQC."
            )
        else:
            print("  -> S3 > S1: contra-intuitivo, investigar mais.")
    else:
        print("  [nao foi possivel comparar -- confira se S1 e S3 carregaram]")

    print("\nTESTE 2: alpha_spread medio em S1-S4 (excluindo S0) -- verifica alegacao de '5.10'")
    spreads_s1_s4 = []
    for label in ["S1", "S2", "S3", "S4"]:
        if label in results:
            spreads_s1_s4.extend(results[label]["spread"].tolist())
    if spreads_s1_s4:
        media = np.mean(spreads_s1_s4)
        print(f"  media alpha_spread (S1+S2+S3+S4, n={len(spreads_s1_s4)}): {media:.3f}")
        print("  Alegacao a verificar: 5.10")
    else:
        print("  [sem dados suficientes]")


if __name__ == "__main__":
    main()
