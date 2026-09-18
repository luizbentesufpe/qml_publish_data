"""
verify_slide39_nq_dynamics.py
================================
Verifica os numeros do slide 39 da apresentacao de qualificacao:

  1. "ADD_QUBIT em 79/450 seeds (17.6%)" -- taxa geral e quebra por dataset
  2. Tabela de Pareto nq=4 vs nq=6 no S4, por dataset

Metodologia (mesma aproximacao ja usada pro HIGGS nesta conversa): como o
JSON so guarda o best_nq REALIZADO (nao o nq PEDIDO original), tratamos
como "fora da grade padrao" qualquer best_nq que NAO seja exatamente 4 ou 6
-- isso e um proxy pra uso de ADD/REM_QUBIT, nao uma contagem direta de
acoes tomadas. Resultados fora de {4,6} sao evidencia clara de dinamica de
qubit; resultados DENTRO de {4,6} podem ou nao ter usado ADD/REM (podem ter
saido e voltado), entao a taxa real pode ser SUBESTIMADA por este metodo.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 verify_slide39_nq_dynamics.py
"""

import json
from pathlib import Path

BASE = Path(".")

# dataset_label -> nome do dataset conforme aparece em publication_out_<X>
# (ajuste os valores conforme confirmado via ls nesta conversa)
DATASETS = {
    "Cross/Circle": "cross_circle",
    "Make Moons": "make_moons",
    "Blobs": "blobs",
    "Concentric Circles": "concentric_circles",
    "Stripes": "stripes",
    "Banknote": "banknote",
    "BC Wisconsin": "breast_cancer",
    "Iris": "iris",
    "MNIST": "mnist",
    "HIGGS": "higgs",
}


def find_result_jsons(pub_name: str):
    base_dir = BASE / f"publication_out_{pub_name}"
    if not base_dir.exists():
        return []
    return sorted(base_dir.glob("*/results_*.json"))


def extract_best_nq_list(json_path: Path):
    d = json.loads(json_path.read_text())
    out = []
    for run in d.get("runs", d.get("best_rlqcv_per_seed", [])):
        entries = run.get("rlqcv", {}).values() if "rlqcv" in run else [run]
        for entry in entries:
            nq = entry.get("best_n_qubits", entry.get("best_nq"))
            if nq is not None:
                out.append(int(nq))
    return out


def main():
    print(f"{'Dataset':<20} {'total':>7} {'off-grid':>9} {'%':>7}   fonte(s)")
    print("-" * 75)

    grand_total = 0
    grand_off_grid = 0
    per_dataset_nq_s4 = {}

    for label, pub_name in DATASETS.items():
        jsons = find_result_jsons(pub_name)
        if not jsons:
            print(
                f"{label:<20}  [AVISO] nenhum JSON encontrado em publication_out_{pub_name} -- confira o nome"
            )
            continue

        all_nq = []
        s4_nq = []
        for j in jsons:
            nqs = extract_best_nq_list(j)
            all_nq.extend(nqs)
            if "s4" in j.stem.lower():
                s4_nq = nqs

        off_grid = sum(1 for nq in all_nq if nq not in (4, 6))
        total = len(all_nq)
        pct = 100 * off_grid / total if total else 0.0
        per_dataset_nq_s4[label] = s4_nq

        grand_total += total
        grand_off_grid += off_grid

        print(f"{label:<20} {total:>7} {off_grid:>9} {pct:>6.1f}%   {len(jsons)} arquivo(s)")

    print("-" * 75)
    grand_pct = 100 * grand_off_grid / grand_total if grand_total else 0.0
    print(f"\nTOTAL GERAL: {grand_off_grid}/{grand_total} = {grand_pct:.1f}%")
    print("Alegacao do slide 39: 79/450 = 17.6%")

    print(f"\n{'=' * 75}")
    print("Tabela de Pareto nq=4 vs nq=6 no S4 (contagem real por dataset)")
    print(f"{'=' * 75}")
    print(
        f"{'Dataset':<20} {'n total S4':>11} {'nq=4':>6} {'nq=6':>6} {'outros':>7} {'dominante':>10}"
    )
    for label, nqs in per_dataset_nq_s4.items():
        if not nqs:
            continue
        n4 = sum(1 for x in nqs if x == 4)
        n6 = sum(1 for x in nqs if x == 6)
        outros = len(nqs) - n4 - n6
        dominante = "nq=4" if n4 >= n6 else "nq=6"
        print(f"{label:<20} {len(nqs):>11} {n4:>6} {n6:>6} {outros:>7} {dominante:>10}")


if __name__ == "__main__":
    main()
