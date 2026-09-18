"""
compute_nq_breakdown.py
=========================
Resposta a Q1 da 5a review (e Q3 da 4a review): os ganhos de encoding
(Delta01 = S1 - S0) diferem entre nq=4 e nq=6? Le os JSONs S0/S1 ja
publicados e agrupa por best_nq de cada seed -- nao precisa rodar nada novo.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 compute_nq_breakdown.py
"""

import json
from pathlib import Path

BASE = Path("/home/luizf/Desktop/projeto_refact/refactor_project")

# ajuste os tags se os nomes reais forem diferentes
DATASETS = {
    "cross_circle": ("cross_circle", "cc_s0_baseline_minimum", "cc_s1_plus_enc_parametric"),
    "make_moons": ("make_moons", "mm_s0_baseline", "mm_s1_enc_param"),
    "blobs": ("blobs", "bl_s0_baseline", "bl_s1_enc_param"),
    "concentric_circles": ("concentric_circles", "cc2_s0_baseline", "cc2_s1_enc_param"),
    "stripes": ("stripes", "st_s0_baseline", "st_s1_enc_param"),
    "banknote": ("banknote", "bn_s0_baseline", "bn_s1_enc_param"),
    "breast_cancer": ("breast_cancer", "bc_s0_baseline", "bc_s1_enc_param"),
    "iris": ("iris", "iris_s0_baseline", "iris_s1_enc_param"),
    "mnist": ("mnist", "mn_s0_baseline", "mn_s1_enc_param"),
}


def load_auc_by_nq(folder, tag):
    path = BASE / f"publication_out_{folder}" / tag / f"results_{tag}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    by_nq = {}
    for s in d["best_rlqcv_per_seed"]:
        nq = int(s["best_nq"])
        by_nq.setdefault(nq, []).append(s["holdout"]["auc"])
    return by_nq


def main():
    print(f"{'Dataset':<20} {'nq':>4} {'n_seeds':>8} {'S0_mean':>9} {'S1_mean':>9} {'Delta01':>9}")
    print("-" * 65)

    for ds, (folder, s0_tag, s1_tag) in DATASETS.items():
        s0_by_nq = load_auc_by_nq(folder, s0_tag)
        s1_by_nq = load_auc_by_nq(folder, s1_tag)
        if s0_by_nq is None or s1_by_nq is None:
            print(f"{ds:<20}  [AVISO] JSON nao encontrado -- confira os tags")
            continue

        all_nqs = sorted(set(s0_by_nq) | set(s1_by_nq))
        for nq in all_nqs:
            s0_vals = s0_by_nq.get(nq, [])
            s1_vals = s1_by_nq.get(nq, [])
            if not s0_vals or not s1_vals:
                print(f"{ds:<20} {nq:>4}   (so um lado tem dados nesse nq, pulando)")
                continue
            s0_mean = sum(s0_vals) / len(s0_vals)
            s1_mean = sum(s1_vals) / len(s1_vals)
            delta = s1_mean - s0_mean
            print(
                f"{ds:<20} {nq:>4} {len(s1_vals):>8} {s0_mean:>9.4f} {s1_mean:>9.4f} {delta:>+9.4f}"
            )


if __name__ == "__main__":
    main()
