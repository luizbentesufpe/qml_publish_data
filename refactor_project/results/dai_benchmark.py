"""
dai_benchmark.py
================
Roda o motor Dai et al. (RL-QMLAS) em todos os 10 datasets do doutorado
e gera tabela comparativa com o seu RL-QAS S4.

Uso:
    cd ~/Desktop/projeto_refact/refactor_project/refactor_project
    python3 results/dai_benchmark.py [--quick] [--seeds 0 1 2 3 4]

Saída:
    results/dai_benchmark_results.json
    results/dai_benchmark_table.txt
"""

import argparse
from collections import deque, namedtuple
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import random
import sys
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# Seleciona o device PennyLane disponível no ambiente.
# Tenta lightning.gpu → lightning.qubit → default.qubit (sempre disponível).
def _pick_pennylane_device(n_wires: int):
    import pennylane as qml

    for dev_name in ("lightning.gpu", "lightning.qubit", "default.qubit"):
        try:
            dev = qml.device(dev_name, wires=n_wires)
            print(f"Usando device PennyLane: {dev_name} (wires={n_wires})")
            return dev_name
        except Exception:
            continue
    raise RuntimeError(
        "Nenhum device PennyLane disponível (lightning.gpu / lightning.qubit / default.qubit)."
    )


# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════


@dataclass
class DaiConfig:
    n_qubits: int = 4
    L_max: int = 20
    episodes: int = 1200  # adaptive search (melhor resultado do paper)
    n_steps: int = 3
    target_sync_steps: int = 512
    replay_capacity: int = 16384
    batch_size: int = 128
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_steps: int = 12000
    inner_epochs: int = 15
    lr_vqc: float = 0.05
    y_target_init: float = 0.80  # adaptive search

    def gamma(self):
        return 0.0051 ** (1.0 / self.L_max)


def make_quick_config(cfg: DaiConfig) -> DaiConfig:
    cfg.L_max = 6
    cfg.episodes = 15
    cfg.inner_epochs = 2
    cfg.target_sync_steps = 20
    cfg.replay_capacity = 512
    cfg.batch_size = 16
    cfg.eps_decay_steps = 100
    return cfg


# ══════════════════════════════════════════════════════════════════════
# GATE / STATE
# ══════════════════════════════════════════════════════════════════════


class GateType(Enum):
    RX = 0
    RY = 1
    RZ = 2
    CNOT = 3


def build_actions(n_qubits):
    actions = []
    for q in range(n_qubits):
        for g in [GateType.RX, GateType.RY, GateType.RZ]:
            actions.append((g, q, None))
    for i in range(n_qubits):
        actions.append((GateType.CNOT, i, (i + 1) % n_qubits))
    return actions


def empty_state(L_max):
    return np.zeros((4, L_max), dtype=np.int64)


def encode_action(state, step, action_idx, actions):
    g, a, b = actions[action_idx]
    if g == GateType.CNOT:
        ctrl, tgt = int(a), int(b)
        if ctrl == tgt:
            state[:, step] = 0
            return
        state[0, step] = ctrl + 1
        state[1, step] = tgt + 1
        state[2, step] = 0
        state[3, step] = 0
    else:
        axis_map = {GateType.RX: 1, GateType.RY: 2, GateType.RZ: 3}
        tgt = int(a)
        state[0, step] = 0
        state[1, step] = tgt + 1
        state[2, step] = 1
        state[3, step] = axis_map[g]


def state_to_vec(state, last_acc, L_max):
    flat = state.flatten().astype(np.float32)
    return np.append(flat, np.float32(last_acc))


# ══════════════════════════════════════════════════════════════════════
# QUANTUM CLASSIFIER
# ══════════════════════════════════════════════════════════════════════


def build_vqc(n_qubits, L_max):
    import pennylane as qml

    dev_name = _pick_pennylane_device(n_qubits)

    # lightning.gpu suporta backprop; default.qubit usa parameter-shift
    diff_method = (
        "backprop" if dev_name in ("lightning.gpu", "default.qubit") else "parameter-shift"
    )

    dev = qml.device(dev_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(X, arch, theta):
        # X tem shape (batch, n_qubits) — uma única chamada para o batch todo
        for i in range(n_qubits):
            qml.RY(torch.atan(X[:, i]), wires=i)
            qml.RZ(torch.atan(X[:, i] ** 2), wires=i)
        for l in range(L_max):
            c = int(arch[0, l])
            t = int(arch[1, l])
            rq = int(arch[2, l])
            ax = int(arch[3, l])
            if c == 0 and t == 0 and rq == 0 and ax == 0:
                continue
            ctrl = c - 1 if c > 0 else None
            tgt = t - 1 if t > 0 else None
            if tgt is not None and not (0 <= tgt < n_qubits):
                continue
            if ctrl is not None and not (0 <= ctrl < n_qubits):
                continue
            if ctrl is not None and tgt is not None and ctrl == tgt:
                continue
            if rq > 0 and ax > 0 and tgt is not None:
                param = theta[l, tgt, 0]
                if ax == 1:
                    qml.RX(param, wires=tgt)
                elif ax == 2:
                    qml.RY(param, wires=tgt)
                elif ax == 3:
                    qml.RZ(param, wires=tgt)
            elif rq == 0 and ctrl is not None and tgt is not None:
                qml.CNOT(wires=[ctrl, tgt])
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(n_qubits))

    return circuit


class QClassifier(nn.Module):
    def __init__(self, n_qubits, L_max):
        super().__init__()
        self.n_qubits = n_qubits
        self.L_max = L_max
        self.theta = nn.Parameter(0.01 * torch.randn(L_max, n_qubits, 1))
        self.circuit = build_vqc(n_qubits, L_max)
        self.head = nn.Linear(n_qubits, 1)

    def forward(self, X, arch):
        z = self.circuit(X, arch, self.theta)
        z_batch = torch.stack(z, dim=-1).to(torch.float32)
        return self.head(z_batch).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════
# ENVIRONMENT
# ══════════════════════════════════════════════════════════════════════


class DaiEnv:
    def __init__(self, Xtr, ytr, Xte, yte, cfg: DaiConfig):
        self.cfg = cfg
        nq = cfg.n_qubits
        self.Xtr = torch.tensor(Xtr[:, :nq], dtype=torch.float32)
        self.ytr = torch.tensor(ytr, dtype=torch.float32).view(-1, 1)
        self.Xte = torch.tensor(Xte[:, :nq], dtype=torch.float32)
        self.yte = torch.tensor(yte, dtype=torch.float32).view(-1, 1)
        self.model = QClassifier(nq, cfg.L_max)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr_vqc)
        self.dl = DataLoader(
            TensorDataset(self.Xtr, self.ytr), batch_size=32, shuffle=True, drop_last=False
        )
        self.y_target = cfg.y_target_init
        self.actions = build_actions(nq)
        self._success_window = deque(maxlen=12)
        self._test_success_window = deque(maxlen=5)
        self.reset()

    def reset(self):
        self.step_idx = 0
        self.state = empty_state(self.cfg.L_max)
        self.model = QClassifier(self.cfg.n_qubits, self.cfg.L_max)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr_vqc)
        self.prev_tr_acc = 1e-6
        self.prev_te_acc = 1e-6
        return self.state.copy()

    def _train_step(self, arch):
        arch_t = torch.tensor(arch, dtype=torch.int64)
        has_trainable = bool((arch_t[2, :] > 0).any())
        if not has_trainable:
            return 0.0
        best_loss, patience, bad = None, 2, 0
        for _ in range(self.cfg.inner_epochs):
            for Xb, yb in self.dl:
                self.opt.zero_grad()
                logits = self.model(Xb, arch_t)
                loss = F.binary_cross_entropy_with_logits(logits, yb.squeeze())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
            with torch.no_grad():
                logits = self.model(self.Xtr, arch_t)
                loss_val = F.binary_cross_entropy_with_logits(logits, self.ytr.squeeze()).item()
            if best_loss is None or loss_val < best_loss - 1e-4:
                best_loss = loss_val
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        with torch.no_grad():
            logits = self.model(self.Xtr, arch_t)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            acc = (preds == self.ytr.squeeze()).float().mean().item()
        return acc

    def _eval_test(self, arch):
        arch_t = torch.tensor(arch, dtype=torch.int64)
        with torch.no_grad():
            logits = self.model(self.Xte, arch_t)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            acc = (preds == self.yte.squeeze()).float().mean().item()
        return acc

    def step(self, action_idx):
        encode_action(self.state, self.step_idx, action_idx, self.actions)
        self.step_idx += 1
        done = self.step_idx >= self.cfg.L_max

        tr_acc = self._train_step(self.state)
        te_acc = self._eval_test(self.state)

        # Reward function (Eq. 7 Dai et al.)
        l = self.step_idx
        L = self.cfg.L_max
        yt = self.y_target
        if tr_acc >= yt and l < L:
            r = 0.2 * (tr_acc / max(yt, 1e-6)) * (L - l)
            done = True
            self._success_window.append(1)
        elif tr_acc < 0.5 and l == L:
            r = -0.2 * ((yt - tr_acc) / max(yt, 1e-6)) * l
            self._success_window.append(0)
        else:
            delta = (tr_acc - self.prev_tr_acc) / max(self.prev_tr_acc, 1e-6)
            r = float(np.clip(delta - 0.01 * l, -1.5, 1.5))
            if done:
                self._success_window.append(int(tr_acc >= yt))

        # Adaptive target update
        if done and len(self._success_window) == 12:
            if sum(self._success_window) >= 10:
                self.y_target = min(1.0, self.y_target + 0.01)

        self.prev_tr_acc = tr_acc
        self.prev_te_acc = te_acc

        return self.state.copy(), r, done, {"tr_acc": tr_acc, "te_acc": te_acc}

    def full_eval(self, arch=None):
        """Avalia no teste com métricas completas."""
        if arch is None:
            arch = self.state
        arch_t = torch.tensor(arch, dtype=torch.int64)
        with torch.no_grad():
            logits = self.model(self.Xte, arch_t)
            probs = torch.sigmoid(logits).numpy()
            preds = (probs >= 0.5).astype(int)
        yte = self.yte.squeeze().numpy().astype(int)
        acc = accuracy_score(yte, preds)
        f1 = f1_score(yte, preds, zero_division=0)
        try:
            auc = roc_auc_score(yte, probs)
        except Exception:
            auc = 0.5
        n_gates = int((arch_t[2, :] > 0).sum() + (arch_t[0, :] > 0).sum())
        return {"acc": acc, "f1": f1, "auc": auc, "n_gates": n_gates}


# ══════════════════════════════════════════════════════════════════════
# AGENT
# ══════════════════════════════════════════════════════════════════════

StepT = namedtuple("StepT", "s a r s1 done")
Transition = namedtuple("Transition", "s a r s1 done")


class NStepBuf:
    def __init__(self, n):
        self.n = n
        self.buf = deque()

    def push(self, *a):
        self.buf.append(StepT(*a))

    def is_ready(self):
        return len(self.buf) >= self.n

    def pop(self, gamma):
        R, s1, done = 0.0, None, False
        for i, tr in enumerate(self.buf):
            if i >= self.n:
                break
            R += (gamma**i) * tr.r
            s1, done = tr.s1, tr.done
            if done:
                break
        first = self.buf[0]
        self.buf.popleft()
        return first.s, first.a, R, s1, done


class ReplayBuf:
    def __init__(self, cap):
        self.buf = deque(maxlen=cap)

    def push(self, *a):
        self.buf.append(Transition(*a))

    def sample(self, bs):
        idx = np.random.choice(len(self.buf), min(bs, len(self.buf)), replace=False)
        batch = [self.buf[i] for i in idx]
        s = torch.tensor(np.stack([b.s for b in batch]), dtype=torch.float32)
        a = torch.tensor([b.a for b in batch], dtype=torch.int64).unsqueeze(1)
        r = torch.tensor([b.r for b in batch], dtype=torch.float32).unsqueeze(1)
        s1 = torch.tensor(np.stack([b.s1 for b in batch]), dtype=torch.float32)
        d = torch.tensor([b.done for b in batch], dtype=torch.float32).unsqueeze(1)
        return s, a, r, s1, d

    def __len__(self):
        return len(self.buf)


class QNet(nn.Module):
    def __init__(self, in_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DDQNAgent:
    def __init__(self, cfg: DaiConfig, n_actions):
        in_dim = 4 * cfg.L_max + 1
        self.online = QNet(in_dim, n_actions)
        self.target = QNet(in_dim, n_actions)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=1e-3)
        self.replay = ReplayBuf(cfg.replay_capacity)
        self.nbuf = NStepBuf(cfg.n_steps)
        self.eps = cfg.eps_start
        self.eps_decay = (cfg.eps_start - cfg.eps_end) / cfg.eps_decay_steps
        self.step_count = 0
        self.cfg = cfg
        self.n_actions = n_actions

    def act(self, s_vec, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s_t = torch.tensor(s_vec.reshape(1, -1), dtype=torch.float32)
            return int(self.online(s_t).argmax(dim=1).item())

    def update(self, gamma):
        if len(self.replay) < self.cfg.batch_size:
            return
        s, a, r, s1, d = self.replay.sample(self.cfg.batch_size)
        with torch.no_grad():
            a_sel = self.online(s1).argmax(dim=1, keepdim=True)
            q_tgt = self.target(s1).gather(1, a_sel)
            y = r + (1 - d) * gamma * q_tgt
        q = self.online(s).gather(1, a)
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.step_count += 1
        if self.step_count % self.cfg.target_sync_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        if self.eps > self.cfg.eps_end:
            self.eps = max(self.cfg.eps_end, self.eps - self.eps_decay)


# ══════════════════════════════════════════════════════════════════════
# DATASET LOADERS
# ══════════════════════════════════════════════════════════════════════


def load_dataset(name: str, seed: int, root: Path):
    """Carrega dataset do projeto e faz holdout 80/20 estratificado."""
    from refactor_project.config.config import Config

    cfg = Config()

    loaders = {
        "cross_circle": ("refactor_project.data.cross_circle", "load_circle_cross_pool_flatten"),
        "make_moons": ("refactor_project.data.moons", "load_make_moons_pool"),
        "banknote": ("refactor_project.data.banknote", "load_banknote_pool"),
        "breast_cancer": ("refactor_project.data.breast_cancer", "load_breast_cancer_pool"),
        "iris": ("refactor_project.data.iris", "load_iris_pool"),
        "blobs": ("refactor_project.data.blobs", "load_blobs_pool"),
        "concentric_circles": (
            "refactor_project.data.concentric_circles",
            "load_concentric_circles_pool",
        ),
        "stripes": ("refactor_project.data.stripes", "load_stripes_pool_flatten"),
        "mnist": ("refactor_project.data.mnist", "load_mnist_pool"),
    }
    mod_name, fn_name = loaders[name]
    import importlib

    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)

    if name == "higgs":
        X, Y = fn(
            cfg, percent_total=100, seed=seed, data_dir=str(root / "data"), subset_size=10000
        )
    else:
        X, Y = fn(cfg, percent_total=100, seed=seed)

    y = Y.flatten().astype(int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(sss.split(X, y))
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]


# ══════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════


def run_one(dataset: str, seed: int, cfg: DaiConfig, root: Path, verbose: bool = True) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    Xtr, ytr, Xte, yte = load_dataset(dataset, seed, root)
    env = DaiEnv(Xtr, ytr, Xte, yte, cfg)
    n_actions = len(env.actions)
    agent = DDQNAgent(cfg, n_actions)
    gamma = cfg.gamma()

    best_te_acc = 0.0
    best_arch = None

    for ep in range(cfg.episodes):
        s = env.reset()
        done = False
        last_te = 0.0

        while not done:
            s_vec = state_to_vec(s, last_te, cfg.L_max)
            a = agent.act(s_vec)
            s1, r, done, info = env.step(a)
            last_te = info["te_acc"]
            s1_vec = state_to_vec(s1, last_te, cfg.L_max)

            agent.nbuf.push(s_vec, a, r, s1_vec, done)
            if agent.nbuf.is_ready():
                ns = agent.nbuf.pop(gamma)
                agent.replay.push(*ns)
                agent.update(gamma)
            s = s1

        if last_te > best_te_acc:
            best_te_acc = last_te
            best_arch = env.state.copy()

        print(
            f"  ep={ep + 1:4d} te_acc={last_te:.3f} "
            f"best={best_te_acc:.3f} eps={agent.eps:.3f} "
            f"y_target={env.y_target:.3f}"
        )

    # Avaliação final com métricas completas
    metrics = env.full_eval(best_arch)
    metrics["seed"] = seed
    metrics["dataset"] = dataset
    return metrics


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

DATASETS = [
    # "cross_circle",
    "make_moons",
    "banknote",
    "breast_cancer",
    "iris",
    "blobs",
    "concentric_circles",
    "stripes",
    "mnist",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Modo rápido para testar pipeline")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--out", default="results/dai_benchmark_results.json")
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for ds in args.datasets:
        print(f"\n{'=' * 60}")
        print(f"  Dataset: {ds.upper()}")
        print(f"{'=' * 60}")

        cfg = DaiConfig()
        if args.quick:
            cfg = make_quick_config(cfg)

        seed_results = []
        for seed in args.seeds:
            print(f"  seed={seed} ...", end=" ", flush=True)
            try:
                m = run_one(ds, seed, cfg, root, verbose=True)
                seed_results.append(m)
                print(
                    f"acc={m['acc']:.3f} auc={m['auc']:.3f} f1={m['f1']:.3f} gates={m['n_gates']}"
                )
            except Exception as e:
                print(f"ERRO: {e}")
                seed_results.append({"error": str(e), "seed": seed})

        # Agrega métricas
        valid = [r for r in seed_results if "error" not in r]
        if valid:
            agg = {}
            for k in ["acc", "auc", "f1", "n_gates"]:
                vals = [r[k] for r in valid]
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals))
            agg["n_seeds"] = len(valid)
            agg["seeds_detail"] = valid
        else:
            agg = {"error": "all seeds failed"}

        all_results[ds] = agg

        if "error" not in agg:
            print(f"\n  RESUMO {ds}:")
            print(f"  ACC  = {agg['acc_mean']:.3f} ± {agg['acc_std']:.3f}")
            print(f"  AUC  = {agg['auc_mean']:.3f} ± {agg['auc_std']:.3f}")
            print(f"  F1   = {agg['f1_mean']:.3f} ± {agg['f1_std']:.3f}")
            print(f"  Gates= {agg['n_gates_mean']:.1f} ± {agg['n_gates_std']:.1f}")

    # Salva JSON
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[OK] Resultados salvos em: {out_path}")

    # Gera tabela texto
    table_path = out_path.with_suffix(".txt")
    lines = [
        "Dai et al. (RL-QMLAS) — Baseline em 10 Datasets",
        "=" * 70,
        f"{'Dataset':<22} {'ACC':>8} {'AUC':>8} {'F1':>8} {'Gates':>8}",
        "-" * 70,
    ]
    for ds in args.datasets:
        r = all_results.get(ds, {})
        if "error" in r:
            lines.append(f"{ds:<22} {'ERRO':>8}")
        else:
            lines.append(
                f"{ds:<22} "
                f"{r['acc_mean']:.3f}±{r['acc_std']:.2f}  "
                f"{r['auc_mean']:.3f}±{r['auc_std']:.2f}  "
                f"{r['f1_mean']:.3f}±{r['f1_std']:.2f}  "
                f"{r['n_gates_mean']:.1f}±{r['n_gates_std']:.1f}"
            )
    lines.append("=" * 70)
    table_str = "\n".join(lines)
    table_path.write_text(table_str)
    print(f"[OK] Tabela salva em: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
