"""
PennyLane Baselines Integrados — EQAS Comparação
=================================================
Dois baselines de encoding FIXO contra EQAS S0/S1.

BASELINE 1 — Variational Classifier (Tutorial 1)
  Paper:    Farhi & Neven (2018); Schuld et al. (2018)
  Encoding: Amplitude encoding (StatePrep + L2) — FIXO
  Topologia: Fixa — 6 layers Rot + CNOT em anel, multi-qubit
  Otimizador: NesterovMomentumOptimizer (lr=0.01)

BASELINE 2 — Data Re-uploading (Tutorial 2 / Pérez-Salinas 2019)
  Paper:    Pérez-Salinas et al. (2019) — arXiv:1907.02085
  Encoding: Angle encoding com RE-UPLOADING — parâmetros FIXOS
  Topologia: Single-qubit, 3 layers, fidelidade como loss
  Otimizador: AdamOptimizer (lr=0.6)
  Nota: Pérez-Salinas prova universalidade com re-uploading;
        aqui os parâmetros de scaling são treináveis mas
        não são per-feature como no EQAS S1.

PROTOCOLO: Hold-out 80/20 estratificado, 5 seeds
MÉTRICAS:  Accuracy (original) + AUC (adicional)
DATASETS:  9 datasets do projeto EQAS (via loaders + Config)
"""

import json
import math
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.expanduser("~/Desktop/projeto_refact/refactor_project")
sys.path.insert(0, PROJECT_ROOT)

import pennylane as qml
from pennylane import numpy as np_pl
from pennylane.optimize import NesterovMomentumOptimizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from refactor_project.config.config import Config

CFG = Config()

# ── Parâmetros gerais ─────────────────────────────────────────────────────────
SEEDS = [0, 1, 2, 3, 4]
MAX_QUBITS = 4  # 2^4=16 — limite para amplitude encoding

# ── Parâmetros Baseline 1 (Tutorial variational classifier) ───────────────────
B1_NUM_LAYERS = 6
B1_BATCH_SIZE = 5
B1_N_EPOCHS = 60
B1_LR = 0.01

# ── Parâmetros Baseline 2 (Tutorial re-uploading / Pérez-Salinas) ─────────────
B2_NUM_LAYERS = 3
B2_EPOCHS = 10
B2_BATCH_SIZE = 32
B2_LR = 0.6

# ── Loaders dos datasets ──────────────────────────────────────────────────────
DATASET_LOADERS = {
    "breast_cancer": ("refactor_project.data.breast_cancer", "load_breast_cancer_pool"),
    "banknote": ("refactor_project.data.banknote", "load_banknote_pool"),
    "iris": ("refactor_project.data.iris", "load_iris_pool"),
    "make_moons": ("refactor_project.data.moons", "load_make_moons_pool"),
    "mnist": ("refactor_project.data.mnist", "load_mnist_pool"),
    "concentric_circles": (
        "refactor_project.data.concentric_circles",
        "load_concentric_circles_pool",
    ),
    "stripes": ("refactor_project.data.stripes", "load_stripes_pool_flatten"),
    "blobs": ("refactor_project.data.blobs", "load_blobs_pool"),
    "cross_circle": ("refactor_project.data.cross_circle", "load_circle_cross_pool_flatten"),
}


def load_dataset(name: str, seed: int):
    """Carrega dataset do projeto e faz holdout 80/20 estratificado."""
    import importlib

    mod_name, fn_name = DATASET_LOADERS[name]
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    try:
        X, Y = fn(CFG, percent_total=100, seed=seed)
    except TypeError:
        X, Y = fn(cfg=CFG, percent_total=100, seed=seed)
    y = Y.flatten().astype(int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(sss.split(X, y))
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]


# ══════════════════════════════════════════════════════════════════════════════
# BASELINE 1 — Variational Classifier (amplitude encoding fixo)
# ══════════════════════════════════════════════════════════════════════════════


def b1_get_n_qubits(n_features):
    return min(max(2, math.ceil(math.log2(max(n_features, 2)))), MAX_QUBITS)


def b1_preprocess(X_raw, n_qubits):
    """Padding + normalização L2 para amplitude encoding."""
    dim = 2**n_qubits
    n, d = X_raw.shape
    if d < dim:
        pad = np.ones((n, dim - d)) * 0.1
        X_pad = np.concatenate([X_raw, pad], axis=1)
    else:
        X_pad = X_raw[:, :dim]
    norms = np.linalg.norm(X_pad, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (X_pad / norms).astype(float)


def b1_layer(lw, n_q):
    for w in range(n_q):
        qml.Rot(*lw[w], wires=w)
    for i in range(n_q):
        qml.CNOT(wires=[i, (i + 1) % n_q])


def b1_make_circuit(n_qubits, n_layers):
    dev = qml.device("lightning.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(weights, x):
        qml.StatePrep(x, wires=range(n_qubits))  # amplitude encoding FIXO
        for W in weights:
            b1_layer(W, n_qubits)
        return qml.expval(qml.PauliZ(0))

    return circuit


def b1_sq_loss(y, preds):
    return np_pl.mean((y - qml.math.stack(preds)) ** 2)


def b1_run_seed(X_tr_raw, y_tr, X_te_raw, y_te, seed, n_qubits):
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw.astype(float))
    X_te_sc = scaler.transform(X_te_raw.astype(float))
    X_tr_enc = b1_preprocess(X_tr_sc, n_qubits)
    X_te_enc = b1_preprocess(X_te_sc, n_qubits)

    y_pm_tr = np_pl.array(y_tr * 2 - 1, dtype=float, requires_grad=False)
    circuit = b1_make_circuit(n_qubits, B1_NUM_LAYERS)

    rng = np.random.default_rng(seed)
    weights = np_pl.array(
        0.01 * rng.standard_normal((B1_NUM_LAYERS, n_qubits, 3)), requires_grad=True
    )
    bias = np_pl.array(0.0, requires_grad=True)
    opt = NesterovMomentumOptimizer(B1_LR)

    n_tr = len(X_tr_enc)
    for _ in range(B1_N_EPOCHS):
        bi = rng.integers(0, n_tr, B1_BATCH_SIZE)
        Xb = np_pl.array(X_tr_enc[bi], requires_grad=False)
        yb = y_pm_tr[bi]

        def cost(w, b):
            return b1_sq_loss(yb, [circuit(w, x) + b for x in Xb])

        weights, bias = opt.step(cost, weights, bias)[:2]

    scores = np.array([float(circuit(weights, x) + bias) for x in X_te_enc])
    preds = np.sign(scores)
    acc = float(np.mean(preds == (y_te * 2 - 1)))
    try:
        auc = float(roc_auc_score(y_te, scores))
    except:
        auc = float("nan")
    return {"seed": seed, "acc": acc, "auc": auc}


# ══════════════════════════════════════════════════════════════════════════════
# BASELINE 2 -- Data Re-uploading / Perez-Salinas 2019
# ======================================================================

B2_NUM_LAYERS = 3
B2_EPOCHS = 10
B2_BATCH_SIZE = 32
B2_LR = 0.01


class _AdamNP:
    def __init__(self, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, grad, params):
        g = np.array(grad)
        if self.m is None:
            self.m = np.zeros_like(g)
            self.v = np.zeros_like(g)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g**2
        mh = self.m / (1 - self.b1**self.t)
        vh = self.v / (1 - self.b2**self.t)
        return params - self.lr * mh / (np.sqrt(vh) + self.eps)


def b2_preprocess(X_raw):
    n, d = X_raw.shape
    n_uploads = math.ceil(d / 3)
    dim = n_uploads * 3
    if d < dim:
        X_pad = np.concatenate([X_raw, np.zeros((n, dim - d))], axis=1)
    else:
        X_pad = X_raw[:, :dim]
    return X_pad.astype(float), n_uploads


def b2_make_circuit(n_total, n_uploads, dev):
    @qml.qnode(dev, interface="autograd")
    def circuit(params, x_np, label):
        for i in range(n_total):
            up = i % n_uploads
            o = up * 3
            qml.Rot(float(x_np[o]), float(x_np[o + 1]), float(x_np[o + 2]), wires=0)
            qml.Rot(params[i * 3], params[i * 3 + 1], params[i * 3 + 2], wires=0)
        dm = label * np.conj(label).T
        return qml.expval(qml.Hermitian(dm, wires=[0]))

    return circuit


def b2_run_seed(X_tr_raw, y_tr, X_te_raw, y_te, seed):
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw.astype(float))
    X_te_sc = scaler.transform(X_te_raw.astype(float))
    X_tr_enc, n_uploads = b2_preprocess(X_tr_sc)
    X_te_enc, _ = b2_preprocess(X_te_sc)
    label_0 = np_pl.array([[1], [0]], requires_grad=False)
    label_1 = np_pl.array([[0], [1]], requires_grad=False)
    labels = [label_0, label_1]
    dev = qml.device("lightning.qubit", wires=1)
    n_total = B2_NUM_LAYERS * n_uploads
    circuit = b2_make_circuit(n_total, n_uploads, dev)
    rng = np.random.default_rng(seed)
    params = np_pl.array(rng.uniform(0, 2 * np.pi, n_total * 3), requires_grad=True)
    adam = _AdamNP(lr=B2_LR)
    n_tr = len(X_tr_enc)
    for _epoch in range(B2_EPOCHS):
        idx_perm = rng.permutation(n_tr)
        for start in range(0, n_tr - B2_BATCH_SIZE + 1, B2_BATCH_SIZE):
            bi = idx_perm[start : start + B2_BATCH_SIZE]
            Xb = X_tr_enc[bi]
            yb = y_tr[bi]

            def batch_cost(p, Xb=Xb, yb=yb):
                loss = 0.0
                for i in range(len(Xb)):
                    f = circuit(p, Xb[i], labels[int(yb[i])])
                    loss = loss + (1 - f) ** 2
                return loss / len(Xb)

            g = qml.grad(batch_cost)(params)
            params = np_pl.array(adam.step(g, np.array(params)), requires_grad=True)
    preds, scores = [], []
    for x in X_te_enc:
        fids = [float(circuit(params, x, lb)) for lb in labels]
        preds.append(int(np.argmax(fids)))
        scores.append(fids[1])
    acc = float(np.mean(np.array(preds) == y_te))
    try:
        auc = float(roc_auc_score(y_te, scores))
    except:
        auc = float("nan")
    return {"seed": seed, "acc": acc, "auc": auc}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════


def run_baseline(name, fn_seed, datasets, extra_args=None):
    """Loop genérico para rodar qualquer baseline em todos os datasets."""
    results = {}
    for ds_name in datasets:
        print(f"\n  [{ds_name}]")
        try:
            X_tr0, y_tr0, X_te0, y_te0 = load_dataset(ds_name, seed=0)
        except Exception as e:
            print(f"    ERRO ao carregar: {e}")
            results[ds_name] = {"error": str(e)}
            continue

        n_features = X_tr0.shape[1]
        n_total = len(X_tr0) + len(X_te0)
        p_pos = float(np.concatenate([y_tr0, y_te0]).mean())
        print(f"    n={n_total}, d={n_features}, p_pos={p_pos:.3f}")

        seed_res = []
        for seed in SEEDS:
            try:
                X_tr, y_tr, X_te, y_te = load_dataset(ds_name, seed=seed)
                if extra_args:
                    r = fn_seed(X_tr, y_tr, X_te, y_te, seed, **extra_args(n_features))
                else:
                    r = fn_seed(X_tr, y_tr, X_te, y_te, seed)
                seed_res.append(r)
                print(f"    seed={seed}: acc={r['acc']:.4f}  auc={r['auc']:.4f}")
            except Exception as e:
                print(f"    seed={seed}: ERRO — {e}")
                seed_res.append({"seed": seed, "acc": float("nan"), "auc": float("nan")})

        accs = [r["acc"] for r in seed_res if not math.isnan(r["acc"])]
        aucs = [r["auc"] for r in seed_res if not math.isnan(r["auc"])]
        results[ds_name] = {
            "n_features": n_features,
            "n_samples": n_total,
            "p_pos": p_pos,
            "acc_mean": float(np.mean(accs)) if accs else float("nan"),
            "acc_std": float(np.std(accs)) if accs else float("nan"),
            "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "auc_std": float(np.std(aucs)) if aucs else float("nan"),
            "seeds": seed_res,
        }
        r = results[ds_name]
        print(
            f"    → ACC={r['acc_mean']:.4f}±{r['acc_std']:.4f}  "
            f"AUC={r['auc_mean']:.4f}±{r['auc_std']:.4f}"
        )
    return results


def print_table(title, results):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"{'Dataset':<22} {'d':>4} {'n':>6} {'ACC':>8} {'AUC':>8}")
    print("-" * 70)
    for ds, r in results.items():
        if "error" in r:
            print(f"{ds:<22}  ERRO: {r['error'][:30]}")
            continue
        print(
            f"{ds:<22} {r['n_features']:>4} {r['n_samples']:>6} "
            f"{r['acc_mean']:>8.4f} {r['auc_mean']:>8.4f}"
        )


def main():
    datasets = list(DATASET_LOADERS.keys())

    # ── BASELINE 1 — Amplitude encoding fixo ─────────────────────────────────
    print("\n" + "=" * 70)
    print("BASELINE 1 — Variational Classifier (Amplitude Encoding FIXO)")
    print("Farhi & Neven (2018); Schuld et al. (2018)")
    print("=" * 70)

    def b1_extra(n_features):
        return {"n_qubits": b1_get_n_qubits(n_features)}

    results_b1 = run_baseline("B1", b1_run_seed, datasets, extra_args=b1_extra)
    print_table("RESUMO B1 — Amplitude Encoding FIXO", results_b1)

    # ── BASELINE 2 — Re-uploading / Pérez-Salinas ─────────────────────────────
    print("\n" + "=" * 70)
    print("BASELINE 2 — Data Re-uploading (Pérez-Salinas et al. 2019)")
    print("arXiv:1907.02085 — single-qubit universal classifier")
    print("=" * 70)

    results_b2 = run_baseline("B2", b2_run_seed, datasets, extra_args=None)
    print_table("RESUMO B2 — Re-uploading (Pérez-Salinas 2019)", results_b2)

    # ── Salvar tudo ───────────────────────────────────────────────────────────
    out = {
        "baseline_1_amplitude_fixo": results_b1,
        "baseline_2_reuploading_perez_salinas": results_b2,
        "meta": {
            "b1": {
                "paper": "Farhi & Neven (2018); Schuld et al. (2018)",
                "encoding": "Amplitude encoding (StatePrep L2) — FIXO",
                "topology": f"{B1_NUM_LAYERS} layers Rot+CNOT — FIXA",
                "protocol": f"Hold-out 80/20, {B1_N_EPOCHS} epochs, {len(SEEDS)} seeds",
            },
            "b2": {
                "paper": "Pérez-Salinas et al. (2019) arXiv:1907.02085",
                "encoding": "Angle encoding com re-uploading — parâmetros FIXOS por gate",
                "topology": f"Single-qubit, {B2_NUM_LAYERS} layers — FIXA",
                "protocol": f"Hold-out 80/20, {B2_EPOCHS} epochs, {len(SEEDS)} seeds",
            },
        },
    }
    out_path = os.path.join(os.path.expanduser("~/Desktop"), "pennylane_baselines_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResultados salvos em: {out_path}")

    # ── Tabela comparativa final ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("COMPARAÇÃO FINAL — AUC")
    print("=" * 70)
    print(f"{'Dataset':<22} {'B1 AUC':>8} {'B2 AUC':>8}")
    print("-" * 70)
    for ds in datasets:
        r1 = results_b1.get(ds, {})
        r2 = results_b2.get(ds, {})
        a1 = f"{r1['auc_mean']:.4f}" if "auc_mean" in r1 else "ERRO"
        a2 = f"{r2['auc_mean']:.4f}" if "auc_mean" in r2 else "ERRO"
        print(f"{ds:<22} {a1:>8} {a2:>8}")


if __name__ == "__main__":
    main()
