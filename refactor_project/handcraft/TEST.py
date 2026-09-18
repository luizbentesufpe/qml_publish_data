"""
diagnose_single_call.py
=========================
Testa o MINIMO possivel: construcao do modelo + UM forward + UM backward,
com batch de so 4 amostras, medindo cada etapa separadamente. Se ate isso
travar ou demorar muito, o problema NAO e diff_method nem batch size --
e algo na construcao do modelo/circuito em si.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 diagnose_single_call.py
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

from refactor_project.config.config import Config
from refactor_project.data.banknote import create_banknote_dataset
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.model.model import CQV_End2End
from refactor_project.rl.actions import OpType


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


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    cfg = Config()
    stamp("Carregando Banknote...")
    X, Y = create_banknote_dataset(seed=42)
    Y = Y.reshape(-1)
    stamp(f"X={X.shape}")

    # SO 4 amostras -- o minimo possivel
    X_tiny = X[:4]
    Y_tiny = Y[:4]

    arch_mat = make_arch_mat(
        [
            {"type": "ENC", "qubit": 0, "axis": 2, "feature": 0},
            {"type": "ENC", "qubit": 1, "axis": 2, "feature": 1},
            {"type": "ROT", "qubit": 0, "axis": 2},
            {"type": "ROT", "qubit": 1, "axis": 2},
            {"type": "CNOT", "qubit": 1, "ctrl": 0},
        ],
        n_qubits=4,
    )
    stamp("arch_mat pronto")

    stamp("Construindo CQV_End2End (diff_method=adjoint)...")
    t0 = time.time()
    model = CQV_End2End(
        arch_mat=arch_mat,
        n_qubits=4,
        enc_lambda=float(cfg.enc_lambda),
        diff_method="adjoint",
        input_dim=int(X_tiny.shape[1]),
        enc_affine_mode=str(cfg.enc_affine_mode),
        enc_alpha_init=float(cfg.enc_alpha_init),
        enc_beta_init=float(cfg.enc_beta_init),
        enc_beta_max=float(cfg.enc_beta_max),
    )
    stamp(f"Modelo construido em {time.time() - t0:.2f}s")

    Xt = torch.tensor(X_tiny, dtype=torch.float32)
    Yt = torch.tensor(Y_tiny, dtype=torch.float32)

    stamp("Chamando model.forward() com 4 amostras (1a vez)...")
    t0 = time.time()
    with torch.no_grad():
        out1 = model(Xt).squeeze(-1)
    stamp(f"1a forward call: {time.time() - t0:.2f}s  -- out={out1}")

    stamp("Chamando model.forward() de novo (2a vez, ve se cacheia)...")
    t0 = time.time()
    with torch.no_grad():
        out2 = model(Xt).squeeze(-1)
    stamp(f"2a forward call: {time.time() - t0:.2f}s")

    stamp("Testando backward (forward COM grad + loss.backward())...")
    t0 = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    optimizer.zero_grad()
    logits = model(Xt).squeeze(-1)
    stamp(f"  forward com grad: {time.time() - t0:.2f}s")
    t1 = time.time()
    loss = F.binary_cross_entropy_with_logits(logits, Yt)
    loss.backward()
    stamp(f"  backward: {time.time() - t1:.2f}s")
    optimizer.step()
    stamp(f"TOTAL 1 step completo: {time.time() - t0:.2f}s")

    stamp("Rodando 5 steps seguidos, pra ver se o tempo cresce ou fica estavel...")
    for i in range(5):
        t0 = time.time()
        optimizer.zero_grad()
        logits = model(Xt).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, Yt)
        loss.backward()
        optimizer.step()
        stamp(f"  step {i}: {time.time() - t0:.3f}s")

    stamp("DIAGNOSTICO COMPLETO -- se chegou aqui, o problema e de ESCALA (N grande),")
    stamp("nao de trava/deadlock. Se travou antes disso, o problema e na construcao")
    stamp("do modelo ou no forward em si, independente do tamanho dos dados.")


if __name__ == "__main__":
    main()
