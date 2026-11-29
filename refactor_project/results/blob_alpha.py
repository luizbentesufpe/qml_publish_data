"""
Extrai αᵢ por feature dos enc_params_final.pt
para os experimentos de alta dimensionalidade do Blobs.

Uso: python3 export_blobs_hd_alpha.py
Saída: /home/luizf/Desktop/blobs_hd_alpha.json
"""

import torch, json, numpy as np
from pathlib import Path
from itertools import combinations

BASE  = Path("/home/luizf/Pictures/resultados_finais_doc/publication_out_blobs")
OUT   = Path("/home/luizf/Desktop/blobs_hd_alpha.json")
SEEDS = [0, 1, 2, 3, 4]
NQ    = 4   # usar nq4 por padrão

# ── Extração ──────────────────────────────────────────────────────────────────

def load_alpha(d, seed, nq=NQ):
    path = BASE / f"bl_hd_d{d}" / f"nq{nq}" / f"seed{seed}" / "logs" / "enc_params_final.pt"
    if not path.exists():
        return None
    p = torch.load(path, map_location='cpu', weights_only=False)
    alpha = np.array(p['alpha'])
    beta  = np.array(p['beta'])
    auc   = float(p.get('auc_te', float('nan')))
    thr   = float(p.get('thr_star', float('nan')))
    return {'alpha': alpha.tolist(), 'beta': beta.tolist(),
            'auc_te': auc, 'thr_star': thr}

# ── Z-scores entre pares ──────────────────────────────────────────────────────

def compute_zscores(alpha_matrix):
    """
    alpha_matrix: (n_seeds, d) — αᵢ por feature por seed
    Retorna lista de (i, j, gap, z) ordenada por |z|
    """
    mat   = np.array(alpha_matrix)
    n, d  = mat.shape
    means = mat.mean(axis=0)
    stds  = mat.std(axis=0, ddof=1)

    results = []
    for i, j in combinations(range(d), 2):
        gap = means[i] - means[j]
        se  = np.sqrt(stds[i]**2 + stds[j]**2) / np.sqrt(n)
        z   = gap / se if se > 1e-12 else 0.0
        results.append({'i': i, 'j': j, 'gap': float(gap), 'z': float(z)})

    results.sort(key=lambda x: -abs(x['z']))
    return results

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    data = {}

    for d in [4, 8, 16, 32]:
        key = f"bl_hd_d{d}"
        print(f"\n[{key}]")

        # Carregar αᵢ de todas as seeds
        alpha_matrix = []
        seed_data    = {}
        for seed in SEEDS:
            r = load_alpha(d, seed)
            if r is None:
                print(f"  seed{seed}: não encontrado")
                continue
            alpha_matrix.append(r['alpha'])
            seed_data[f"seed{seed}"] = r
            print(f"  seed{seed}: alpha={np.round(r['alpha'],3)}  auc={r['auc_te']:.4f}")

        if not alpha_matrix:
            continue

        mat   = np.array(alpha_matrix)
        means = mat.mean(axis=0)
        stds  = mat.std(axis=0, ddof=1)
        cvs   = stds / (means + 1e-12)

        print(f"\n  alpha_mean por feature: {np.round(means, 3)}")
        print(f"  alpha_std  por feature: {np.round(stds,  3)}")
        print(f"  CV         por feature: {np.round(cvs,   3)}")

        zscores = compute_zscores(alpha_matrix)
        n_sig   = sum(1 for z in zscores if abs(z['z']) > 2)
        print(f"\n  Pares |z|>2: {n_sig} de {len(zscores)}")
        print(f"  Top 5 separações:")
        for z in zscores[:5]:
            d_sym = '>' if z['gap'] > 0 else '<'
            mark  = ' *' if abs(z['z']) > 2 else ''
            print(f"    f{z['i']} {d_sym} f{z['j']}: Δ={z['gap']:+.3f}  z={z['z']:.2f}{mark}")

        data[key] = {
            'd': d,
            'n_seeds': len(alpha_matrix),
            'feature_names': [f"x{i}" for i in range(d)],
            'alpha_mean': means.tolist(),
            'alpha_std':  stds.tolist(),
            'alpha_cv':   cvs.tolist(),
            'auc_mean':   float(np.mean([seed_data[s]['auc_te']
                                         for s in seed_data])),
            'auc_std':    float(np.std([seed_data[s]['auc_te']
                                        for s in seed_data])),
            'zscores': zscores,
            'n_sig_z2': n_sig,
            'z_max': float(max(abs(z['z']) for z in zscores)) if zscores else 0.0,
            'seeds': seed_data,
        }

    # ── Resumo comparativo ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("RESUMO — ESCALABILIDADE COM d CRESCENTE")
    print("="*60)
    print(f"{'Config':<12} {'d':>3} {'n':>3} {'AUC':>8} "
          f"{'sig/total':>10} {'z_max':>8} {'CV_médio':>10}")
    print("-"*60)
    for key, v in data.items():
        total = len(list(combinations(range(v['d']), 2)))
        cv_m  = float(np.mean(v['alpha_cv']))
        print(f"{key:<12} {v['d']:>3} {v['n_seeds']:>3} "
              f"{v['auc_mean']:>8.4f} "
              f"{v['n_sig_z2']:>5}/{total:<5} "
              f"{v['z_max']:>8.2f} "
              f"{cv_m:>10.3f}")

    with open(OUT, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\nSalvo: {OUT}")

if __name__ == "__main__":
    main()