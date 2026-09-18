#!/usr/bin/env python3
"""
benchmark_9datasets.py — Benchmark handcrafted para todos os 9 datasets.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 benchmark_9datasets.py --seeds 0 1 2 3 4
    python3 benchmark_9datasets.py --datasets cross_circle banknote mnist
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn.functional as F

from refactor_project.config.config import Config
from refactor_project.data.banknote import create_banknote_dataset
from refactor_project.data.blobs import create_blobs_dataset
from refactor_project.data.breast_cancer import create_breast_cancer_dataset
from refactor_project.data.concentric_circles import create_concentric_circles_dataset
from refactor_project.data.cross_circle import create_circle_cross_dataset
from refactor_project.data.iris import create_iris_dataset
from refactor_project.data.mnist import create_mnist_dataset
from refactor_project.data.moons import create_make_moons_dataset
from refactor_project.data.stripes import create_stripes_dataset
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.environments.states_encode.threshold import find_threshold
from refactor_project.model.model import CQV_End2End
from refactor_project.rl.actions import OpType

# ════════════════════════════════════════════════════════════════════
# UTILITÁRIOS
# ════════════════════════════════════════════════════════════════════


def make_arch_mat(ops, n_qubits=4, L_max=20):
    arch = np.zeros((5, L_max), dtype=np.int64)
    for col, op in enumerate(ops):
        if col >= L_max:
            break
        kind = op["type"]
        if kind == "ENC":
            arch[1, col] = op["qubit"] + 1
            arch[2, col] = OpType.ENC.value
            arch[3, col] = op.get("axis", 2)
            arch[4, col] = op["feature"] + 1
        elif kind == "ROT":
            arch[1, col] = op["qubit"] + 1
            arch[2, col] = OpType.ROT.value
            arch[3, col] = op.get("axis", 2)
        elif kind == "CNOT":
            arch[0, col] = op["ctrl"] + 1
            arch[1, col] = op["qubit"] + 1
            arch[2, col] = OpType.CNOT.value
    mat = torch.tensor(arch, dtype=torch.int64)
    return sanitize_architecture(mat, n_qubits)


def count_ops(arch_mat):
    ops = arch_mat[2, :].numpy()
    nonzero = np.where(ops > 0)[0]
    return {
        "n_enc": int(np.sum(ops == OpType.ENC.value)),
        "n_rot": int(np.sum(ops == OpType.ROT.value)),
        "n_cnot": int(np.sum(ops == OpType.CNOT.value)),
        "n_total": int(np.sum(ops > 0)),
        "depth": int(nonzero[-1] + 1) if len(nonzero) > 0 else 0,
    }


def hw_efficient(n_qubits, n_features, L_max=20):
    """Circuito HW-efficient genérico: ENC round-robin → ROT → CNOT chain → ROT."""
    ops = []
    for q in range(n_qubits):
        ops.append({"type": "ENC", "qubit": q, "axis": 2, "feature": q % n_features})
    for q in range(n_qubits):
        ops += [{"type": "ROT", "qubit": q, "axis": 1}, {"type": "ROT", "qubit": q, "axis": 2}]
    for q in range(n_qubits - 1):
        ops.append({"type": "CNOT", "qubit": q + 1, "ctrl": q})
    for q in range(n_qubits):
        ops += [{"type": "ROT", "qubit": q, "axis": 2}, {"type": "ROT", "qubit": q, "axis": 3}]
    return make_arch_mat(ops, n_qubits=n_qubits, L_max=L_max)


def train_and_eval(
    arch_mat,
    X_tr,
    Y_tr,
    X_va,
    Y_va,
    n_qubits,
    cfg,
    freeze_alpha=False,
    n_epochs=200,
    device="cpu",
    seed=0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CQV_End2End(
        arch_mat=arch_mat,
        n_qubits=n_qubits,
        enc_lambda=float(cfg.enc_lambda),
        diff_method="adjoint",
        input_dim=int(X_tr.shape[1]),
        enc_affine_mode=str(cfg.enc_affine_mode),
        enc_alpha_init=float(cfg.enc_alpha_init),
        enc_beta_init=float(cfg.enc_beta_init),
        enc_beta_max=float(cfg.enc_beta_max),
        use_batched_qnode=bool(cfg.use_batched_qnode),
    ).to(device)

    if freeze_alpha:
        model.enc_alpha_raw.requires_grad_(False)
        model.enc_beta_raw.requires_grad_(False)

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Ytr_t = torch.tensor(Y_tr.reshape(-1), dtype=torch.float32, device=device)
    Xva_t = torch.tensor(X_va, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.02)

    n_inner = min(Xtr_t.shape[0], max(8 * cfg.batch_size, min(2048, int(0.30 * Xtr_t.shape[0]))))
    print(f"    [n_inner={n_inner} de {Xtr_t.shape[0]} amostras, {n_epochs} epocas]", flush=True)
    import time

    t_start = time.time()

    for ep in range(n_epochs):
        model.train()
        if n_inner < Xtr_t.shape[0]:
            idx = torch.randperm(Xtr_t.shape[0])[:n_inner]
            Xb, Yb = Xtr_t[idx], Ytr_t[idx]
        else:
            Xb, Yb = Xtr_t, Ytr_t
        optimizer.zero_grad()
        logits = model(Xb).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, Yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if ep % 20 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (ep + 1) * (n_epochs - ep - 1)
            print(
                f"      epoca {ep}/{n_epochs}  ({elapsed:.1f}s passados, ~{eta:.1f}s restantes)",
                flush=True,
            )

    model.eval()
    with torch.no_grad():
        probs_tr = torch.sigmoid(model(Xtr_t).squeeze(-1)).cpu().numpy()
        probs_va = torch.sigmoid(model(Xva_t).squeeze(-1)).cpu().numpy()

    y_tr_int = (Y_tr.reshape(-1) > 0.5).astype(int)
    y_va_int = (Y_va.reshape(-1) > 0.5).astype(int)

    thr = find_threshold(y_tr_int, probs_tr, mode="soft")
    auc = float(roc_auc_score(y_va_int, probs_va)) if len(np.unique(y_va_int)) > 1 else 0.5

    alpha_vals = None
    if hasattr(model, "enc_alpha_raw"):
        alpha_vals = F.softplus(model.enc_alpha_raw).detach().cpu().numpy().tolist()

    return {"auc": round(auc, 4), "thr_star": round(float(thr), 4), "alpha": alpha_vals}


def run_benchmark(name, baselines, X, Y, cfg, args):
    print(f"\n{'=' * 65}")
    print(f"  {name}")
    print(f"{'=' * 65}")

    results = {}
    for circuit_name, arch_mat in baselines.items():
        ops = count_ops(arch_mat)
        print(
            f"\n[{circuit_name}]  ENC={ops['n_enc']} ROT={ops['n_rot']} "
            f"CNOT={ops['n_cnot']} depth={ops['depth']}"
        )

        frozen_aucs, train_aucs = [], []
        alphas_all = []

        for seed in args.seeds:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            y_int = (Y.reshape(-1) > 0.5).astype(int)
            tr_idx, va_idx = next(sss.split(X, y_int))
            X_tr, Y_tr = X[tr_idx], Y[tr_idx]
            X_va, Y_va = X[va_idx], Y[va_idx]

            r_fr = train_and_eval(
                arch_mat,
                X_tr,
                Y_tr,
                X_va,
                Y_va,
                n_qubits=args.n_qubits,
                cfg=cfg,
                freeze_alpha=True,
                n_epochs=args.n_epochs,
                device="cpu",
                seed=seed,
            )
            r_tr = train_and_eval(
                arch_mat,
                X_tr,
                Y_tr,
                X_va,
                Y_va,
                n_qubits=args.n_qubits,
                cfg=cfg,
                freeze_alpha=False,
                n_epochs=args.n_epochs,
                device="cpu",
                seed=seed,
            )

            frozen_aucs.append(r_fr["auc"])
            train_aucs.append(r_tr["auc"])
            if r_tr["alpha"]:
                alphas_all.append(r_tr["alpha"])

            alpha_str = ""
            if r_tr["alpha"]:
                a = np.array(r_tr["alpha"])
                alpha_str = f"  g_mean={a.mean():.3f}±{a.std():.3f}"

            print(
                f"  seed={seed}  frozen={r_fr['auc']:.4f}  "
                f"train={r_tr['auc']:.4f}  "
                f"Δ={r_tr['auc'] - r_fr['auc']:+.4f}{alpha_str}"
            )

        f_mean = np.mean(frozen_aucs)
        t_mean = np.mean(train_aucs)
        print(
            f"  → frozen {f_mean:.4f}±{np.std(frozen_aucs):.4f}  "
            f"train {t_mean:.4f}±{np.std(train_aucs):.4f}  "
            f"Δ={t_mean - f_mean:+.4f}"
        )

        # Alpha médio global por feature
        alpha_mean = None
        if alphas_all:
            alpha_mean = np.mean(alphas_all, axis=0).tolist()

        results[circuit_name] = {
            "circuit": ops,
            "frozen_auc": round(f_mean, 4),
            "frozen_std": round(float(np.std(frozen_aucs)), 4),
            "trainable_auc": round(t_mean, 4),
            "trainable_std": round(float(np.std(train_aucs)), 4),
            "delta_auc": round(t_mean - f_mean, 4),
            "alpha_mean": [round(x, 4) for x in alpha_mean] if alpha_mean else None,
            "per_seed": [
                {"seed": s, "frozen": f, "trainable": t}
                for s, f, t in zip(args.seeds, frozen_aucs, train_aucs)
            ],
        }
    return results


# ════════════════════════════════════════════════════════════════════
# BUILDERS DOS 9 DATASETS
# ════════════════════════════════════════════════════════════════════


def build_cross_circle(nq=4, L=20):
    b = {}
    # B0: centro (f4) + canto (f0), 1 CNOT
    b["B0_center_corner"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 4},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 0},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    # B1: 4 bordas (f1,f3,f5,f7), 2 CNOTs
    b["B1_borders"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 1},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 3},
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 5},
            {"type": "ENC", "qubit": 3, "axis": 2, "feature": 7},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "ROT", "qubit": 3, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 3, "ctrl": 2},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "ROT", "qubit": 2, "axis": 3},
            {"type": "ROT", "qubit": 3, "axis": 3},
        ],
        nq,
        L,
    )
    # B2: HW-efficient 9 features
    b["B2_hw_efficient"] = hw_efficient(nq, 9, L)
    return b


def build_make_moons(nq=4, L=20):
    b = {}
    b["B0_minimal"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_bidirectional"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "CNOT", "qubit": 0, "ctrl": 1},
        ],
        nq,
        L,
    )
    b["B2_reupload"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "ENC", "qubit": 0, "axis": 1, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 1, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
        ],
        nq,
        L,
    )
    return b


def build_blobs(nq=4, L=20):
    b = {}
    # Blobs d=2, gaussianos — minimal e HW
    b["B0_minimal"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_bidirectional"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "CNOT", "qubit": 0, "ctrl": 1},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 2, L)
    return b


def build_concentric_circles(nq=4, L=20):
    b = {}
    # d=2, fronteira circular — requer entanglement
    b["B0_minimal"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_reupload"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "ENC", "qubit": 0, "axis": 1, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 1, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "CNOT", "qubit": 0, "ctrl": 1},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 2, L)
    return b


def build_stripes(nq=4, L=20):
    b = {}
    # d=9, colunas centrais discriminativas (f1,f4,f7)
    b["B0_central_col"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 1},  # p01
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 4},  # p11 (centro)
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 7},  # p21
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 2, "ctrl": 1},
        ],
        nq,
        L,
    )
    b["B1_all_cols"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 2},
            {"type": "ENC", "qubit": 3, "axis": 2, "feature": 3},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "ROT", "qubit": 3, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 3, "ctrl": 2},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "ROT", "qubit": 2, "axis": 3},
            {"type": "ROT", "qubit": 3, "axis": 3},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 9, L)
    return b


def build_banknote(nq=4, L=20):
    b = {}
    b["B0_var_curt"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},  # variance
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 2},  # curtosis
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_all_features"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 2},
            {"type": "ENC", "qubit": 3, "axis": 2, "feature": 3},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "ROT", "qubit": 3, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 3, "ctrl": 2},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "ROT", "qubit": 2, "axis": 3},
            {"type": "ROT", "qubit": 3, "axis": 3},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 4, L)
    return b


def build_breast_cancer(nq=4, L=20):
    b = {}
    b["B0_concavity"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 6},  # concavity
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 7},  # concave_points
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_clinical"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 6},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 7},
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 2},  # perimeter
            {"type": "ENC", "qubit": 3, "axis": 2, "feature": 0},  # radius
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "ROT", "qubit": 3, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 3, "ctrl": 2},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "ROT", "qubit": 2, "axis": 3},
            {"type": "ROT", "qubit": 3, "axis": 3},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 9, L)
    return b


def build_iris(nq=4, L=20):
    b = {}
    # d=4: sepal_length, sepal_width, petal_length, petal_width
    b["B0_petals"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 2},  # petal_length
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 3},  # petal_width
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_all_features"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 2},
            {"type": "ENC", "qubit": 3, "axis": 2, "feature": 3},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "ROT", "qubit": 3, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 3, "ctrl": 2},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "ROT", "qubit": 2, "axis": 3},
            {"type": "ROT", "qubit": 3, "axis": 3},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 4, L)
    return b


def build_mnist(nq=4, L=20):
    b = {}
    # d=8 PCA components
    b["B0_top2_pca"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},  # pca_0 (maior var)
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 4},  # pca_4 (maior MI)
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        nq,
        L,
    )
    b["B1_top4_pca"] = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ENC", "qubit": 2, "axis": 2, "feature": 4},  # pca_4 alta MI
            {"type": "ENC", "qubit": 3, "axis": 2, "feature": 5},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "ROT", "qubit": 2, "axis": 2},
            {"type": "ROT", "qubit": 3, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
            {"type": "CNOT", "qubit": 3, "ctrl": 2},
            {"type": "ROT", "qubit": 0, "axis": 3},
            {"type": "ROT", "qubit": 1, "axis": 3},
            {"type": "ROT", "qubit": 2, "axis": 3},
            {"type": "ROT", "qubit": 3, "axis": 3},
        ],
        nq,
        L,
    )
    b["B2_hw_efficient"] = hw_efficient(nq, 8, L)
    return b


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n_qubits", type=int, default=4)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--datasets", type=str, nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS
    )
    args = parser.parse_args()

    cfg = Config()

    loaders = {
        "cross_circle": lambda: create_circle_cross_dataset(
            n_samples_per_class=200, noise_std=0.1, seed=42
        ),
        "make_moons": lambda: create_make_moons_dataset(n_samples=400, noise=0.15, seed=42),
        "blobs": lambda: create_blobs_dataset(seed=42),
        "concentric_circles": lambda: create_concentric_circles_dataset(seed=42),
        "stripes": lambda: create_stripes_dataset(seed=42),
        "banknote": lambda: create_banknote_dataset(seed=42),
        "breast_cancer": lambda: create_breast_cancer_dataset(seed=42, data_dir=args.data_dir),
        "iris": lambda: create_iris_dataset(seed=42),
        "mnist": lambda: create_mnist_dataset(seed=42, data_dir=args.data_dir),
    }

    builders = {
        "cross_circle": lambda: build_cross_circle(args.n_qubits),
        "make_moons": lambda: build_make_moons(args.n_qubits),
        "blobs": lambda: build_blobs(args.n_qubits),
        "concentric_circles": lambda: build_concentric_circles(args.n_qubits),
        "stripes": lambda: build_stripes(args.n_qubits),
        "banknote": lambda: build_banknote(args.n_qubits),
        "breast_cancer": lambda: build_breast_cancer(args.n_qubits),
        "iris": lambda: build_iris(args.n_qubits),
        "mnist": lambda: build_mnist(args.n_qubits),
    }

    labels = {
        "cross_circle": "Cross/Circle",
        "make_moons": "Make Moons",
        "blobs": "Blobs",
        "concentric_circles": "Conc. Circles",
        "stripes": "Stripes",
        "banknote": "Banknote",
        "breast_cancer": "BC Wisconsin",
        "iris": "Iris",
        "mnist": "MNIST 3v8",
    }

    all_results = {}

    for ds_key in args.datasets:
        print(f"\n[LOADING] {labels[ds_key]}...")
        X, Y = loaders[ds_key]()
        Y = Y.reshape(-1)
        print(
            f"  X={X.shape}  pos={int(Y.sum())}  neg={int((1 - Y).sum())}  "
            f"balance={float(Y.mean()):.3f}"
        )

        baselines = builders[ds_key]()
        all_results[labels[ds_key]] = run_benchmark(labels[ds_key], baselines, X, Y, cfg, args)

    # ── Tabela consolidada ────────────────────────────────────────────
    print(f"\n\n{'=' * 85}")
    print("  TABELA CONSOLIDADA — 9 Datasets")
    print(f"{'=' * 85}")
    print(
        f"{'Dataset':<16} {'Circuito':<22} {'CNOT':>4} {'Gates':>5} "
        f"{'Frozen':>8} {'Train':>8} {'Δ':>7} {'g_mean':>7}"
    )
    print("─" * 85)

    for ds_label, ds_results in all_results.items():
        for circuit_name, r in ds_results.items():
            c = r["circuit"]
            gm = np.mean(r["alpha_mean"]) if r["alpha_mean"] else None
            gm_str = f"{gm:.3f}" if gm is not None else "  —  "
            print(
                f"{ds_label:<16} {circuit_name:<22} {c['n_cnot']:>4} "
                f"{c['n_total']:>5} {r['frozen_auc']:>8.4f} "
                f"{r['trainable_auc']:>8.4f} {r['delta_auc']:>+7.4f} "
                f"{gm_str:>7}"
            )
        print()

    # ── Resumo por dataset: melhor circuito ──────────────────────────
    print(f"\n{'=' * 65}")
    print("  RESUMO: melhor circuito por dataset (trainable AUC)")
    print(f"{'=' * 65}")
    for ds_label, ds_results in all_results.items():
        best = max(ds_results.items(), key=lambda x: x[1]["trainable_auc"])
        r = best[1]
        print(
            f"  {ds_label:<16} → {best[0]:<22}  "
            f"frozen={r['frozen_auc']:.4f}  "
            f"train={r['trainable_auc']:.4f}  "
            f"Δ={r['delta_auc']:+.4f}"
        )

    # ── Salva JSON acumulando resultados anteriores ──────────────────
    out = Path("benchmark_9datasets_results.json")
    import json as _json

    existing = {}
    if out.exists():
        try:
            existing = _json.loads(out.read_text())
        except Exception:
            existing = {}
    existing.update(all_results)
    out.write_text(_json.dumps(existing, indent=2))
    print(f"\n[OK] Resultados salvos: {out} ({len(existing)} datasets total)")
    print("[DONE]")


if __name__ == "__main__":
    main()
