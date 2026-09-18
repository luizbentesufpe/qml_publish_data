"""
BC Wisconsin MI Analysis — v2
Protocolo exato do framework:
  - wdbc.data (UCI original)
  - Colunas 2:11  → 9 features (mean values only)
  - StandardScaler (μ=0, σ=1)
  - Labels: M=1 (malignant), B=0 (benign)
"""

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path("/home/luizf/Desktop/projeto_refact/refactor_project")

FEATURE_NAMES = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
]
D = len(FEATURE_NAMES)  # 9

# ── 1. Carrega dataset — protocolo idêntico ao loader do framework ─────────
print("[INFO] Carregando BC Wisconsin (wdbc.data, 9 features, StandardScaler)...")

wdbc_path = ROOT / "data" / "wdbc.data"
if not wdbc_path.exists():
    # tenta path alternativo
    alt = pathlib.Path("data") / "wdbc.data"
    if alt.exists():
        wdbc_path = alt
    else:
        raise FileNotFoundError(
            f"wdbc.data não encontrado em {wdbc_path}\n"
            "Faça o download de:\n"
            "  https://archive.ics.uci.edu/ml/machine-learning-databases"
            "/breast-cancer-wisconsin/wdbc.data\n"
            f"e salve em: {wdbc_path}"
        )

import pandas as pd

df = pd.read_csv(str(wdbc_path), header=None)
X_raw = df.iloc[:, 2:11].values.astype(np.float32)  # 9 mean features
y_raw = (df.iloc[:, 1].values == "M").astype(np.int32)  # M=1, B=0

# StandardScaler — mesmo do create_breast_cancer_dataset
X = StandardScaler().fit_transform(X_raw).astype(np.float32)

print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
print(f"Balance: {y_raw.mean() * 100:.1f}% malignant / {(1 - y_raw.mean()) * 100:.1f}% benign")
print(f"Features: {FEATURE_NAMES}")

# ── 2. Mutual Information ──────────────────────────────────────────────────
print("\n[INFO] Calculando Mutual Information...")
mi = mutual_info_classif(X, y_raw, random_state=42, n_neighbors=5)
mi_norm = mi / mi.sum()

print(f"\n{'Feature':<20} {'MI':>8} {'MI_norm':>9}")
print("-" * 40)
for i, name in enumerate(FEATURE_NAMES):
    print(f"{name:<20} {mi[i]:>8.4f} {mi_norm[i]:>9.4f}")

# ── 3. Carrega α do VQC (BC Wisconsin S4) ─────────────────────────────────
print("\n[INFO] Carregando α do VQC (S4)...")
pub_dir = ROOT / "publication_out_breast_cancer"
alpha_list = []
ki_list = []

for j in sorted(pub_dir.rglob("results_*.json")):
    if "s4" not in j.stem.lower():
        continue
    data = json.loads(j.read_text())
    for s in data.get("best_rlqcv_per_seed", []):
        alpha = s.get("enc_params", {}).get("alpha")
        arch = s.get("arch_mat")
        if not alpha:
            continue
        # aceita d=9 OU d=30 (detecta automaticamente)
        if len(alpha) not in (D, 30):
            continue

        alpha_arr = np.array(alpha, dtype=np.float32)
        # se d=30 foi salvo por engano, pega só as 9 primeiras
        if len(alpha_arr) == 30:
            alpha_arr = alpha_arr[:D]
            print(f"[WARN] α com 30 features detectado — truncando para {D}")

        # Conta Ki
        ki = np.zeros(D, dtype=int)
        if arch is not None:
            arch_arr = np.array(arch)
            for col in range(arch_arr.shape[1]):
                gtype = int(arch_arr[2, col]) if arch_arr.shape[0] > 2 else 0
                fidx = int(arch_arr[4, col]) if arch_arr.shape[0] > 4 else 0
                if gtype == 1 and 0 <= fidx < D:
                    ki[fidx] += 1

        alpha_list.append(alpha_arr)
        ki_list.append(ki)

if not alpha_list:
    raise SystemExit(f"[ERROR] Nenhum arquivo S4 encontrado em: {pub_dir}")

alpha_all = np.stack(alpha_list)
ki_all = np.stack(ki_list)
alpha_mean = alpha_all.mean(axis=0)
alpha_std = alpha_all.std(axis=0)
ki_mean = ki_all.mean(axis=0)

print(f"Seeds carregadas: {len(alpha_list)}")
print(f"\n{'Feature':<20} {'α_mean':>8} {'α_std':>7} {'Ki_mean':>8}")
print("-" * 48)
for i, name in enumerate(FEATURE_NAMES):
    print(f"{name:<20} {alpha_mean[i]:>8.4f} {alpha_std[i]:>7.4f} {ki_mean[i]:>8.2f}")

# ── 4. Correlações principais ──────────────────────────────────────────────
rho_mi_a, p_mi_a = spearmanr(mi, alpha_mean)
rho_ki_a, p_ki_a = spearmanr(ki_mean, alpha_mean)

ki_safe = np.where(ki_mean > 0, ki_mean, 1.0)
alpha_over_ki = alpha_mean / ki_safe
rho_mi_ak, p_mi_ak = spearmanr(mi, alpha_over_ki)

# ── 5. SHAP (se disponível) ────────────────────────────────────────────────
shap_abs = None
shap_norm = None
for shap_name in [
    "shap_results_breast_cancer_s4.json",
    "shap_results_bc_s4.json",
    "shap_bc_s4.json",
]:
    shap_json = ROOT / "results" / "shap" / shap_name
    if shap_json.exists():
        shap_d = json.loads(shap_json.read_text())
        raw = np.array(shap_d.get("shap_abs_mean", []))
        if len(raw) in (D, 30):
            shap_abs = raw[:D]
            shap_norm = shap_abs / shap_abs.sum()
            print(f"\n[INFO] SHAP carregado de: {shap_json.name}")
            break

if shap_abs is not None:
    rho_shap_a, p_shap_a = spearmanr(shap_abs, alpha_mean)
    rho_mi_sh, p_mi_sh = spearmanr(mi, shap_abs)
    rho_shap_ak, p_shap_ak = spearmanr(shap_abs, alpha_over_ki)
else:
    print("[WARN] SHAP não disponível — análise parcial.")

# ── 6. Sumário de correlações ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("CORRELAÇÕES SUMÁRIO")
print("=" * 60)
print(f"{'Métrica':<30} {'ρ':>8} {'p':>8}  {'sig':>5}")
print("-" * 55)


def sig_label(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "†"
    return "n.s."


rows = [
    ("MI vs α_mean", rho_mi_a, p_mi_a),
    ("Ki vs α_mean", rho_ki_a, p_ki_a),
    ("MI vs α/Ki", rho_mi_ak, p_mi_ak),
]
if shap_abs is not None:
    rows += [
        ("SHAP vs α_mean", rho_shap_a, p_shap_a),
        ("MI vs SHAP", rho_mi_sh, p_mi_sh),
        ("SHAP vs α/Ki", rho_shap_ak, p_shap_ak),
    ]

for label, rho, p in rows:
    print(f"{label:<30} {rho:>+8.3f} {p:>8.4f}  {sig_label(p):>5}")

# ── 7. Tabela completa por feature (ordenada por MI) ──────────────────────
mi_rank = np.argsort(mi)[::-1]

print("\n" + "=" * 70)
print("TABELA POR FEATURE (ordem decrescente de MI)")
print("=" * 70)
header = f"{'Rank':<5} {'Feature':<20} {'MI_norm':>8} {'α_mean':>8} {'Ki':>5}"
if shap_norm is not None:
    header += f" {'SHAP_n':>8}"
print(header)
print("-" * 60)

for k, idx in enumerate(mi_rank):
    row = (
        f"{k + 1:<5} {FEATURE_NAMES[idx]:<20} "
        f"{mi_norm[idx]:>8.4f} {alpha_mean[idx]:>8.4f} {ki_mean[idx]:>5.1f}"
    )
    if shap_norm is not None:
        row += f" {shap_norm[idx]:>8.4f}"
    print(row)

# ── 8. Ki confound — mesma conclusão do MNIST ─────────────────────────────
print("\n" + "=" * 60)
print("CONTROLE CONFOUND Ki")
print("=" * 60)
print(f"ρ(α_mean, Ki)    = {rho_ki_a:+.3f}  p={p_ki_a:.4f}  {sig_label(p_ki_a)}")
print(f"ρ(MI, α_mean)    = {rho_mi_a:+.3f}  p={p_mi_a:.4f}  {sig_label(p_mi_a)}")
print(f"ρ(MI, α/Ki)      = {rho_mi_ak:+.3f}  p={p_mi_ak:.4f}  {sig_label(p_mi_ak)}")
if shap_abs is not None:
    print(f"ρ(SHAP, α_mean)  = {rho_shap_a:+.3f}  p={p_shap_a:.4f}  {sig_label(p_shap_a)}")
    print(f"ρ(SHAP, α/Ki)    = {rho_shap_ak:+.3f}  p={p_shap_ak:.4f}  {sig_label(p_shap_ak)}")
    better = "MELHORA" if abs(rho_shap_ak) > abs(rho_shap_a) else "NÃO melhora"
    print(f"\n→ Normalizar por Ki {better} correlação com SHAP")
    if abs(rho_shap_ak) <= abs(rho_shap_a):
        print("  Mesma conclusão do MNIST: α_mean é proxy mais fiel que α/Ki")

# ── 9. Gradient starvation diagnostic ─────────────────────────────────────
alpha_init = 0.5
tol = 0.05
frozen = np.abs(alpha_mean - alpha_init) < tol

print("\n" + "=" * 60)
print("GRADIENT STARVATION (α ≈ α_init = 0.5 ± 0.05)")
print("=" * 60)
if frozen.any():
    for i in np.where(frozen)[0]:
        print(
            f"  [{i}] {FEATURE_NAMES[i]:<20}  α={alpha_mean[i]:.4f}  "
            f"Ki={ki_mean[i]:.2f}  MI={mi_norm[i]:.4f}"
        )
else:
    print("  Nenhuma feature com gradient starvation — todas foram codificadas.")

# ── 10. Grupos clínicos (concavity vs outros) ─────────────────────────────
print("\n" + "=" * 60)
print("ANÁLISE CLÍNICA: concavity-group vs resto")
print("=" * 60)

concavity_group = ["concavity", "concave_points", "compactness"]
other_group = [f for f in FEATURE_NAMES if f not in concavity_group]

cg_idx = [FEATURE_NAMES.index(f) for f in concavity_group]
og_idx = [FEATURE_NAMES.index(f) for f in other_group]

print(f"\nConcavity group {concavity_group}:")
print(f"  α_mean = {alpha_mean[cg_idx].mean():.4f} ± {alpha_mean[cg_idx].std():.4f}")
print(f"  MI_norm = {mi_norm[cg_idx].mean():.4f} ± {mi_norm[cg_idx].std():.4f}")

print(f"\nOther features {other_group}:")
print(f"  α_mean = {alpha_mean[og_idx].mean():.4f} ± {alpha_mean[og_idx].std():.4f}")
print(f"  MI_norm = {mi_norm[og_idx].mean():.4f} ± {mi_norm[og_idx].std():.4f}")

# ── 11. JSON de saída para copiar no paper ────────────────────────────────
output = {
    "d": D,
    "n_seeds": len(alpha_list),
    "feature_names": FEATURE_NAMES,
    "mi": mi.tolist(),
    "mi_norm": mi_norm.tolist(),
    "alpha_mean": alpha_mean.tolist(),
    "alpha_std": alpha_std.tolist(),
    "ki_mean": ki_mean.tolist(),
    "correlations": {
        "rho_mi_alpha": round(float(rho_mi_a), 4),
        "p_mi_alpha": round(float(p_mi_a), 4),
        "rho_ki_alpha": round(float(rho_ki_a), 4),
        "p_ki_alpha": round(float(p_ki_a), 4),
        "rho_mi_alpha_ki": round(float(rho_mi_ak), 4),
        "p_mi_alpha_ki": round(float(p_mi_ak), 4),
    },
}

if shap_abs is not None:
    output["shap_abs_mean"] = shap_abs.tolist()
    output["correlations"].update(
        {
            "rho_shap_alpha": round(float(rho_shap_a), 4),
            "p_shap_alpha": round(float(p_shap_a), 4),
            "rho_mi_shap": round(float(rho_mi_sh), 4),
            "p_mi_shap": round(float(p_mi_sh), 4),
        }
    )

out_path = ROOT / "results" / "bc_mi_analysis.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(output, indent=2))
print(f"\n[INFO] Resultados salvos em: {out_path}")
