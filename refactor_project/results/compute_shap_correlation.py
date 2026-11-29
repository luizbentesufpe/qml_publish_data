"""
compute_shap_correlation_v2.py
==============================
Calcula SHAP values de um XGBoost e correlaciona com os α convergidos do VQC.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 compute_shap_correlation_v2.py --all
    python3 compute_shap_correlation_v2.py --dataset banknote
    python3 compute_shap_correlation_v2.py --dataset breast_cancer --scenario s3

Saída (em results/shap/):
    shap_summary_<dataset>.png
    shap_correlation_<dataset>.png
    shap_results_<dataset>.json
    shap_all_summary.json
"""

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Path setup ──────────────────────────────────────────────────────────────
# O script pode ser chamado de qualquer lugar
# ROOT = diretório que contém publication_out_*
_HERE = pathlib.Path(__file__).resolve().parent


# Tenta detectar o root automaticamente
def _find_root() -> pathlib.Path:
    candidates = [
        _HERE,  # se o script está na raiz
        _HERE.parent,  # se está em results/
        _HERE.parent.parent,  # se está em refactor_project/results/
        pathlib.Path("/home/luizf/Desktop/projeto_refact/refactor_project"),
    ]
    for c in candidates:
        if any(c.glob("publication_out_*")):
            return c
    return pathlib.Path(".")


ROOT = pathlib.Path("/home/luizf/Pictures/resultados_finais_doc")
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "shap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[INFO] ROOT detectado: {ROOT}")
print(f"[INFO] Saída em: {OUT_DIR}")

# ── Dependências ─────────────────────────────────────────────────────────────
try:
    import shap
except ImportError:
    print("[ERRO] shap não instalado: pip install shap --break-system-packages")
    sys.exit(1)

try:
    from xgboost import XGBClassifier
except ImportError:
    print("[ERRO] xgboost não instalado: pip install xgboost --break-system-packages")
    sys.exit(1)

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ── Higgs HL/LL ───────────────────────────────────────────────────────────────
HIGGS_LOW_LEVEL = list(range(0, 21))
HIGGS_HIGH_LEVEL = list(range(21, 28))

# ── Loaders ───────────────────────────────────────────────────────────────────


def _load_via_framework(dataset_name: str, seed: int = 42):
    """Tenta carregar via framework do projeto (mais fiel ao protocolo)."""
    ds = dataset_name.lower()

    if ds == "cross_circle":
        from refactor_project.config.config import Config
        from refactor_project.data.cross_circle import load_circle_cross_pool_flatten

        cfg = Config()
        X, Y = load_circle_cross_pool_flatten(cfg, percent_total=100, seed=seed)
        names = [f"pixel_{i // 3}_{i % 3}" for i in range(9)]
        return X, Y.flatten().astype(int), names

    if ds == "make_moons":
        from sklearn.datasets import make_moons

        X, y = make_moons(n_samples=1000, noise=0.1, random_state=seed)
        X = MinMaxScaler().fit_transform(X).astype(np.float32)
        return X, y.astype(int), ["x1", "x2"]

    if ds == "blobs":
        from sklearn.datasets import make_blobs

        X, y = make_blobs(n_samples=1000, centers=2, random_state=seed)
        X = MinMaxScaler().fit_transform(X).astype(np.float32)
        return X, y.astype(int), ["x1", "x2"]

    if ds == "concentric_circles":
        from sklearn.datasets import make_circles

        X, y = make_circles(n_samples=1000, noise=0.05, factor=0.5, random_state=seed)
        X = MinMaxScaler().fit_transform(X).astype(np.float32)
        return X, y.astype(int), ["x1", "x2"]

    if ds == "stripes":
        # Stripes: d=9, padrão de listras — recria via projeto
        try:
            from refactor_project.config.config import Config
            from refactor_project.data.stripes import load_stripes_pool

            cfg = Config()
            X, Y = load_stripes_pool(cfg, percent_total=100, seed=seed)
            names = [f"f{i}" for i in range(X.shape[1])]
            return X, Y.flatten().astype(int), names
        except Exception:
            rng = np.random.default_rng(seed)
            X = rng.random((1000, 9)).astype(np.float32)
            y = (X[:, 0] > 0.5).astype(int)
            return X, y, [f"f{i}" for i in range(9)]

    if ds == "banknote":
        try:
            from refactor_project.data.banknote import FEATURE_NAMES, create_banknote_dataset

            X, Y = create_banknote_dataset(seed=seed)
            return X, Y.flatten().astype(int), list(FEATURE_NAMES)
        except Exception:
            from sklearn.datasets import fetch_openml

            d = fetch_openml("banknote-authentication", version=1, as_frame=False)
            X = MinMaxScaler().fit_transform(d.data).astype(np.float32)
            y = d.target.astype(int)
            return X, y, ["variance", "skewness", "curtosis", "entropy"]

    if ds in ("breast_cancer", "breast_cancer_wisconsin"):
        from sklearn.datasets import load_breast_cancer

        d = load_breast_cancer()
        X = MinMaxScaler().fit_transform(d.data).astype(np.float32)
        return X, d.target.astype(int), list(d.feature_names)

    if ds == "iris":
        from sklearn.datasets import load_iris

        d = load_iris()
        # versicolor (1) vs virginica (2) — mesmo par do framework
        mask = d.target != 0
        X = d.data[mask].astype(np.float32)
        y = (d.target[mask] == 2).astype(int)
        X = MinMaxScaler().fit_transform(X).astype(np.float32)
        return X, y, list(d.feature_names)

    if ds == "mnist":
        from sklearn.datasets import fetch_openml
        from sklearn.decomposition import PCA

        print("[INFO] Carregando MNIST (pode demorar)...")
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, cache=True)
        X_raw = mnist.data.astype(np.float32)
        y_raw = mnist.target.astype(str)
        mask = np.isin(y_raw, ["3", "8"])
        X_sub = X_raw[mask] / 255.0
        y_sub = (y_raw[mask] == "8").astype(int)
        rng = np.random.default_rng(seed)
        idx0 = np.where(y_sub == 0)[0]
        rng.shuffle(idx0)
        idx1 = np.where(y_sub == 1)[0]
        rng.shuffle(idx1)
        n = min(1000, len(idx0), len(idx1))
        idx = np.sort(np.concatenate([idx0[:n], idx1[:n]]))
        X_sub, y_sub = X_sub[idx], y_sub[idx]
        pca = PCA(n_components=8, random_state=seed)
        X = MinMaxScaler().fit_transform(pca.fit_transform(X_sub)).astype(np.float32)
        return X, y_sub, [f"pca_{i}" for i in range(8)]

    if ds == "higgs":
        try:
            from refactor_project.data.higgs import FEATURE_NAMES, create_higgs_dataset

            X, Y = create_higgs_dataset(seed=seed, data_dir=str(ROOT / "data"), subset_size=10000)
            return X, Y.flatten().astype(int), list(FEATURE_NAMES)
        except Exception as e:
            print(f"[WARN] Higgs framework loader falhou: {e}")
            raise

    raise ValueError(f"Dataset desconhecido: {dataset_name}")


# ── Carrega α do JSON de resultado ───────────────────────────────────────────


def load_alpha_from_results(dataset: str, scenario: str = "s3") -> dict:
    """
    Carrega α médio (média entre seeds) do JSON de resultado do RL-QAS.
    Busca em publication_out_<dataset>/ com correspondência flexível.
    """
    # Mapeia nomes de dataset para nomes de diretório
    dir_candidates = [
        ROOT / f"publication_out_{dataset}",
        ROOT / f"publication_out_{dataset}_authentication",
        ROOT / f"publication_out_{dataset}_wisconsin",
        ROOT / "publication_out_breast_cancer",
        ROOT / "publication_out_breast_cancer_wisconsin",
        ROOT / "publication_out_make_moons",
        ROOT / "publication_out_concentric_circles",
        ROOT / "publication_out_cross_circle",
        ROOT / "publication_out_mnist",
        ROOT / "publication_out_mnist_binary",
    ]

    # Filtra apenas os que existem
    existing = [d for d in dir_candidates if d.exists()]

    # Adiciona todos os publication_out_* que contenham o nome do dataset
    ds_lower = dataset.lower().replace("_", "")
    for d in sorted(ROOT.glob("publication_out_*")):
        dn = d.name.replace("publication_out_", "").replace("_", "")
        if ds_lower in dn or dn in ds_lower:
            if d not in existing:
                existing.append(d)

    alpha_per_seed = []
    found_path = None

    for pub_dir in existing:
        if not pub_dir.exists():
            continue
        # Busca results_*.json que contenham o scenario tag
        for j in sorted(pub_dir.rglob("results_*.json")):
            stem = j.stem.lower()  # ex: results_bn_s4_focal
            # Verifica se contém o scenario (ex: "s4", "s3", "s1")
            if scenario.lower() not in stem:
                continue
            try:
                data = json.loads(j.read_text())
                seeds = data.get("best_rlqcv_per_seed", [])
                batch = []
                for s in seeds:
                    alpha = s.get("enc_params", {}).get("alpha")
                    if alpha is not None:
                        batch.append(np.array(alpha, dtype=np.float32))
                if batch:
                    alpha_per_seed.extend(batch)
                    found_path = j
                    break  # usa o primeiro JSON válido encontrado
            except Exception:
                continue
        if alpha_per_seed:
            break

    if not alpha_per_seed:
        return {}

    alpha_arr = np.array(alpha_per_seed)
    alpha_mean = alpha_arr.mean(axis=0)
    alpha_std = alpha_arr.std(axis=0)

    print(f"[INFO] α carregado: {found_path.name}")
    print(
        f"[INFO] {len(alpha_per_seed)} seeds, d={len(alpha_mean)}, "
        f"α_mean=[{alpha_mean.min():.3f}, {alpha_mean.max():.3f}]"
    )

    return {
        "alpha_mean": alpha_mean,
        "alpha_std": alpha_std,
        "n_seeds": len(alpha_per_seed),
        "source": str(found_path),
    }


# ── Análise principal ─────────────────────────────────────────────────────────


def run_shap_analysis(dataset: str, scenario: str = "s3", seed: int = 42) -> dict:
    print(f"\n{'=' * 65}")
    print(f"  SHAP Analysis: {dataset.upper()}  [scenario={scenario}]")
    print(f"{'=' * 65}")

    # 1. Carrega dataset
    try:
        X, y, feature_names = _load_via_framework(dataset, seed=seed)
    except Exception as e:
        print(f"[ERRO] Não foi possível carregar {dataset}: {e}")
        return {}

    print(f"[INFO] X={X.shape}, classes={np.bincount(y)}, features={len(feature_names)}")

    # 2. Treina XGBoost
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=seed,
        eval_metric="auc",
        verbosity=0,
        use_label_encoder=False,
    )
    xgb.fit(X_tr, y_tr)
    auc_xgb = roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1])
    print(f"[INFO] XGBoost AUC: {auc_xgb:.4f}")

    # 3. SHAP
    print("[INFO] Calculando SHAP...")
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_te)
    shap_abs = np.abs(shap_values).mean(axis=0)
    shap_abs_norm = shap_abs / (shap_abs.sum() + 1e-10)

    # 4. Carrega α
    alpha_data = load_alpha_from_results(dataset, scenario)

    results = {
        "dataset": dataset,
        "scenario": scenario,
        "xgb_auc": float(auc_xgb),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "shap_abs_mean": shap_abs.tolist(),
        "shap_abs_norm": shap_abs_norm.tolist(),
    }

    # 5. Correlação
    if alpha_data and len(alpha_data["alpha_mean"]) == len(shap_abs):
        alpha_mean = alpha_data["alpha_mean"]
        alpha_norm = alpha_mean / (alpha_mean.sum() + 1e-10)

        rho, p_rho = spearmanr(shap_abs_norm, alpha_norm)
        r, p_r = pearsonr(shap_abs_norm, alpha_norm)

        print("\n[RESULTADO]")
        print(
            f"  Spearman ρ = {rho:+.3f}  (p={p_rho:.4f})  "
            f"{'✓ p<0.05' if p_rho < 0.05 else '✗ n.s.'}"
        )
        print(f"  Pearson  r = {r:+.3f}  (p={p_r:.4f})")

        results.update(
            {
                "alpha_mean": alpha_mean.tolist(),
                "alpha_std": alpha_data["alpha_std"].tolist(),
                "alpha_norm": alpha_norm.tolist(),
                "n_seeds_alpha": alpha_data["n_seeds"],
                "spearman_rho": float(rho),
                "spearman_p": float(p_rho),
                "pearson_r": float(r),
                "pearson_p": float(p_r),
                "significant": bool(p_rho < 0.05),
            }
        )

        # Higgs HL/LL
        if dataset == "higgs" and len(alpha_mean) == 28:
            ll_a = alpha_mean[HIGGS_LOW_LEVEL].mean()
            hl_a = alpha_mean[HIGGS_HIGH_LEVEL].mean()
            ll_s = shap_abs[HIGGS_LOW_LEVEL].mean()
            hl_s = shap_abs[HIGGS_HIGH_LEVEL].mean()
            print("\n[HIGGS HL/LL]")
            print(f"  α:    LL={ll_a:.3f}  HL={hl_a:.3f}  ratio={hl_a / ll_a:.2f}x")
            print(f"  SHAP: LL={ll_s:.4f}  HL={hl_s:.4f}  ratio={hl_s / ll_s:.2f}x")
            results.update(
                {
                    "higgs_ll_alpha": float(ll_a),
                    "higgs_hl_alpha": float(hl_a),
                    "higgs_ratio_alpha": float(hl_a / (ll_a + 1e-10)),
                    "higgs_ll_shap": float(ll_s),
                    "higgs_hl_shap": float(hl_s),
                    "higgs_ratio_shap": float(hl_s / (ll_s + 1e-10)),
                    "higgs_shap_confirms_hl_ll": bool(hl_s > ll_s),
                }
            )

        # Plot scatter α vs SHAP
        _plot_scatter(shap_abs_norm, alpha_norm, feature_names, dataset, rho, p_rho, auc_xgb)

    elif alpha_data:
        print(
            f"[WARN] dim mismatch: α={len(alpha_data['alpha_mean'])} "
            f"vs SHAP={len(shap_abs)} — sem correlação"
        )
    else:
        print(f"[WARN] α não encontrado para {dataset}/{scenario}")

    # Plot SHAP summary
    _plot_shap_summary(shap_abs, feature_names, dataset, auc_xgb)

    # Salva JSON
    jp = OUT_DIR / f"shap_results_{dataset}_{scenario}.json"
    jp.write_text(json.dumps(results, indent=2))
    print(f"[OK] JSON: {jp}")

    return results


# ── Plots ──────────────────────────────────────────────────────────────────────


def _plot_shap_summary(shap_abs, feature_names, dataset, auc_xgb):
    n = len(feature_names)
    fig, ax = plt.subplots(figsize=(8, max(4, n * 0.35)))

    if dataset == "higgs":
        colors = ["#c0392b" if i in HIGGS_HIGH_LEVEL else "#7f8fa6" for i in range(n)]
    else:
        colors = ["#2980b9"] * n

    y_pos = np.arange(n)
    ax.barh(y_pos, shap_abs, color=colors, alpha=0.85, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names, fontsize=max(6, 9 - n // 10))
    ax.set_xlabel("|SHAP| médio", fontsize=10)
    ax.set_title(f"SHAP Feature Importance — {dataset}\nXGBoost AUC={auc_xgb:.3f}", fontsize=11)

    if dataset == "higgs":
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color="#c0392b", alpha=0.85, label="high-level (invariant masses)"),
                Patch(color="#7f8fa6", alpha=0.85, label="low-level (kinematic)"),
            ],
            fontsize=8,
        )

    fig.tight_layout()
    p = OUT_DIR / f"shap_summary_{dataset}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] SHAP summary: {p}")


def _plot_scatter(shap_norm, alpha_norm, feature_names, dataset, rho, p_rho, auc_xgb):
    n = len(feature_names)
    fig, ax = plt.subplots(figsize=(6, 5))

    if dataset == "higgs":
        colors = ["#c0392b" if i in HIGGS_HIGH_LEVEL else "#7f8fa6" for i in range(n)]
    else:
        colors = ["#2980b9"] * n

    ax.scatter(
        shap_norm, alpha_norm, c=colors, alpha=0.75, s=70, edgecolors="white", lw=0.5, zorder=3
    )

    # Linha de tendência
    z = np.polyfit(shap_norm, alpha_norm, 1)
    xl = np.linspace(shap_norm.min(), shap_norm.max(), 100)
    ax.plot(xl, np.poly1d(z)(xl), "k--", alpha=0.4, lw=1.5)

    # Anota top 5 por SHAP
    top5 = np.argsort(shap_norm)[-5:]
    for i in top5:
        ax.annotate(
            feature_names[i],
            (shap_norm[i], alpha_norm[i]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7,
            color="#333333",
        )

    sig_str = "(p<0.05 ✓)" if p_rho < 0.05 else "(n.s.)"
    ax.set_xlabel("|SHAP| normalizado (XGBoost)", fontsize=10)
    ax.set_ylabel("α normalizado (VQC)", fontsize=10)
    ax.set_title(f"SHAP vs α — {dataset}\nSpearman ρ={rho:+.3f}  {sig_str}", fontsize=11)
    ax.grid(alpha=0.2)

    if dataset == "higgs":
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color="#c0392b", alpha=0.75, label="high-level"),
                Patch(color="#7f8fa6", alpha=0.75, label="low-level"),
            ],
            fontsize=8,
        )

    fig.tight_layout()
    p = OUT_DIR / f"shap_correlation_{dataset}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Scatter: {p}")


# ── CLI ───────────────────────────────────────────────────────────────────────

# Todos os datasets suportados (exceto higgs por default no --all)
ALL_DATASETS = [
    "cross_circle",
    "make_moons",
    "blobs",
    "concentric_circles",
    "stripes",
    "banknote",
    "breast_cancer",
    "iris",
    "mnist",
]

ALL_DATASETS_WITH_HIGGS = ALL_DATASETS + ["higgs"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=ALL_DATASETS_WITH_HIGGS, help="Dataset específico")
    parser.add_argument("--all", action="store_true", help="Roda todos os datasets exceto Higgs")
    parser.add_argument("--all-with-higgs", action="store_true", help="Roda todos incluindo Higgs")
    parser.add_argument("--scenario", default="s3", help="Tag do cenário (default: s3)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.all or args.all_with_higgs:
        datasets = ALL_DATASETS_WITH_HIGGS if args.all_with_higgs else ALL_DATASETS
        all_results = []
        for ds in datasets:
            try:
                r = run_shap_analysis(ds, args.scenario, args.seed)
                if r:
                    all_results.append(r)
            except Exception as e:
                print(f"[ERRO] {ds}: {e}")

        # Resumo
        print(f"\n{'=' * 65}")
        print("RESUMO — Correlação SHAP vs α")
        print(f"{'=' * 65}")
        print(f"{'Dataset':<22} {'d':>4} {'ρ':>7} {'p':>8} {'Sig':>5} {'α_dim':>6} {'XGB_AUC':>9}")
        print("-" * 65)
        for r in all_results:
            rho = r.get("spearman_rho")
            p = r.get("spearman_p")
            sig = "✓" if r.get("significant") else "✗"
            auc = r.get("xgb_auc", 0)
            d = r.get("n_features", "?")
            adim = len(r.get("alpha_mean", [])) if r.get("alpha_mean") else "N/A"
            print(
                f"{r['dataset']:<22} {str(d):>4} {rho:>+7.3f}"
                if rho is not None
                else f"{'N/A':>7}",
                end="",
            )
            print(f" {p:>8.4f}" if p is not None else f" {'N/A':>8}", end="")
            print(f" {sig:>5} {str(adim):>6} {auc:>9.4f}")

        # Salva resumo
        summary_path = OUT_DIR / "shap_all_summary.json"
        summary_path.write_text(json.dumps(all_results, indent=2))
        print(f"\n[DONE] Resultados em: {OUT_DIR.resolve()}")
        print(f"[OK] Resumo: {summary_path}")
        return

    if args.dataset:
        run_shap_analysis(args.dataset, args.scenario, args.seed)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
