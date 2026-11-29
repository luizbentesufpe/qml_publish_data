"""
scale_control_experiment.py
============================
Controle de escala do S0 — experimento 7 da lista de pendências.

Objetivo
--------
Isolar se o gap S0→S1 no dataset causal sintético é efeito espectral
(frequência base ωᵢ incompatível com ω*) ou simplesmente escala mal
ajustada (enc_alpha_init muito alto para os dados z-score).

Hipótese
--------
Se o gap for puramente espectral, nenhuma escala fixa (nenhum valor de
enc_alpha_init) deve aproximar S1. Se o gap for de escala, algum valor
fixo de alpha vai fechar a diferença.

Protocolo
---------
  1. Gera o dataset sintético causal (mesmo do causal_experiment.py)
  2. Roda busca RL + nested CV + holdout para cada variante de S0:

     | Variante    | enc_alpha_init | freeze | Regime (z-score ±3) |
     |-------------|---------------|--------|---------------------|
     | S0_g100     | 1.000         | True   | longa (Regime 2)    |
     | S0_g050     | 0.500         | True   | intermediário       |
     | S0_g033     | 0.333         | True   | casada (Regime 1)   |
     | S0_g016     | 0.159 ≈1/(2π) | True   | sub-casada          |
     | S0_minmax   | 1.000         | True   | min-max → [-1,1]    |
     | S1_ref      | 0.500         | False  | treinável — ref.    |

  3. Compara AUC holdout entre variantes
  4. Verifica se α convergido em S1 ≈ ω*/π ≈ 0.732 para features disc.

Predições (pré-registradas)
---------------------------
  P1: AUC(S0_g100) < AUC(S0_g033) < AUC(S1_ref)
      → se espectral, nenhuma escala fixa fecha o gap
  P2: AUC(S0_minmax) < AUC(S1_ref)
      → mesmo com janela casada, encoding fixo perde para treinável
  P3: α convergido em S1 para features disc ≈ ω*/π = 0.732
  P4: AUC(S0_g033) - AUC(S0_g100) < AUC(S1_ref) - AUC(S0_g033)
      → ganho de escala < ganho de treinabilidade

Uso
---
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 ../scale_control_experiment.py
    python3 ../scale_control_experiment.py --debug
    python3 ../scale_control_experiment.py --out-dir resultados/escala
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import argparse
from collections import defaultdict
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

# ── terceiros ─────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch import multiprocessing

# ── projeto ───────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "refactor_project"))

from refactor_project.config.config import Config
from refactor_project.config.config_debug import ConfigDebug
from refactor_project.config.util import apply_overrides, scenario_tag
from refactor_project.data.util import (
    _make_search_splits_from_train_all,
    nested_cv_eval_fixed_arch,
    split_holdout,
)
from refactor_project.environments.states_encode.state_encoder import sanitize_architecture
from refactor_project.model.arch_search import run_arch_search_end2end
from refactor_project.model.arch_train import train_final_model_end2end
from refactor_project.model.math.ci import mean_ci_bootstrap
from refactor_project.model.math.cost import measure_cost_from_arch
from refactor_project.model.util.util import make_cfg_for_qubits
from refactor_project.util.util import Logger, dump_run_metadata, set_seeds

# ══════════════════════════════════════════════════════════════════════════════
# PARÂMETROS DO DATASET SINTÉTICO (idênticos ao causal_experiment.py)
# ══════════════════════════════════════════════════════════════════════════════

OMEGA_STAR = 2.3          # ω* — ω*/π = 0.7321 ∉ ℤ
N_FEATURES  = 14          # 12 ruído + 2 discriminativas
DISC_IDX    = (0, 6)      # x1 e x7 (0-based)
N_SAMPLES   = 1500
FEATURE_NAMES = [f"x{i+1}" for i in range(N_FEATURES)]

OMEGA_STAR_OVER_PI = OMEGA_STAR / np.pi  # 0.7321 — valor esperado de α em S1


# ══════════════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════════════

def make_causal_dataset(
    seed: int,
    scaler_type: str = "standard",   # "standard" ou "minmax"
    n_samples: int = N_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Gera o dataset sintético causal com pré-processamento configurável.

    scaler_type:
        "standard" → StandardScaler (z-score, x em ≈[-3,+3])
        "minmax"   → MinMaxScaler([-1,1]) (x exatamente em [-1,+1])

    Retorna X (n,14) float32, Y (n,1) float32, info dict.
    """
    rng = np.random.default_rng(seed)

    X = rng.standard_normal((n_samples, N_FEATURES)).astype(np.float32)
    d1, d2 = DISC_IDX
    X[:, d1] = rng.uniform(-1, 1, n_samples).astype(np.float32)
    X[:, d2] = rng.uniform(-1, 1, n_samples).astype(np.float32)

    y_raw = (
        np.sin(OMEGA_STAR * X[:, d1]) + np.sin(OMEGA_STAR * X[:, d2]) > 0
    ).astype(np.float32)

    n_pos = int(y_raw.sum())
    n_neg = n_samples - n_pos
    balance = n_pos / n_samples

    # Pré-processamento
    if scaler_type == "minmax":
        scaler = MinMaxScaler(feature_range=(-1, 1))
    else:
        scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # Estatísticas da janela efetiva
    x_min = float(X_scaled.min())
    x_max = float(X_scaled.max())
    x_std = float(X_scaled.std())

    Y = y_raw.reshape(-1, 1)
    idx = rng.permutation(n_samples)

    info = {
        "scaler_type": scaler_type,
        "x_min": x_min,
        "x_max": x_max,
        "x_std": x_std,
        "balance": balance,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }
    return X_scaled[idx], Y[idx], info


# ══════════════════════════════════════════════════════════════════════════════
# CENÁRIOS
# ══════════════════════════════════════════════════════════════════════════════

_BASE: Dict[str, Any] = {
    "use_patch_bank": False,
    "patch_bank_compact_features": False,
    "feature_bank_update": "none",
    "feature_bank_decay_enabled": False,
    "enc_affine_mode": "per_feature",
    "enc_beta_init": 0.0,
    "enc_beta_max": 1.0,
    "feature_bank_size": N_FEATURES,
    "feature_bank_min_size": N_FEATURES,
    "feature_bank_schedule": (N_FEATURES,),
    "CNOT_budget": 8,
    "ENC_budget": 14,
    "ROT_budget": 28,
    "use_focal": False,
    "hard_block_budget": False,
    "thr_mode": "hard",
    "thr_policy": "youden",
}

SCALE_SCENARIOS: List[Dict[str, Any]] = [
    # ── S0 original — Regime 2 ────────────────────────────────────────────
    {
        "name": "scale_s0_g100",
        "scaler": "standard",
        "notes": (
            "S0 original: α=1.0 fixo, z-score. "
            f"Argumento do gate: α·x ∈ ≈[-3,+3]. "
            f"ω*/π = {OMEGA_STAR_OVER_PI:.4f}. "
            "Predição: AUC baixa — Regime 2 (barreira genuína)."
        ),
        "overrides": {
            **_BASE,
            "enc_alpha_init": 1.000,
            "freeze_enc_params": True,
        },
    },
    # ── S0 com g=0.5 — Regime intermediário ──────────────────────────────
    {
        "name": "scale_s0_g050",
        "scaler": "standard",
        "notes": (
            "S0 com α=0.5 fixo, z-score. "
            "Argumento do gate: α·x ∈ ≈[-1.5,+1.5]. "
            "Predição: AUC moderada — Regime 1 (barreira de recurso)."
        ),
        "overrides": {
            **_BASE,
            "enc_alpha_init": 0.500,
            "freeze_enc_params": True,
        },
    },
    # ── S0 com g=1/3 — Regime 1 casado ───────────────────────────────────
    {
        "name": "scale_s0_g033",
        "scaler": "standard",
        "notes": (
            "S0 com α=0.333 fixo, z-score. "
            "Argumento do gate: α·x ∈ ≈[-1,+1]. "
            "Janela casada — critério ℓ·g ≤ 2 satisfeito. "
            "Predição: AUC melhor que g100 mas ainda < S1."
        ),
        "overrides": {
            **_BASE,
            "enc_alpha_init": 0.333,
            "freeze_enc_params": True,
        },
    },
    # ── S0 com g=1/(2π) — sub-casado ─────────────────────────────────────
    {
        "name": "scale_s0_g016",
        "scaler": "standard",
        "notes": (
            "S0 com α=0.159≈1/(2π) fixo, z-score. "
            "Argumento do gate: α·x ∈ ≈[-0.5,+0.5]. "
            "Sub-casado — ω* efetivo muito pequeno. "
            "Predição: AUC cai — escala insuficiente."
        ),
        "overrides": {
            **_BASE,
            "enc_alpha_init": 0.159,
            "freeze_enc_params": True,
        },
    },
    # ── S0 com min-max [-1,1] — melhor caso para fixo ────────────────────
    {
        "name": "scale_s0_minmax",
        "scaler": "minmax",
        "notes": (
            "S0 com α=1.0 fixo, min-max [-1,1]. "
            "Janela exatamente [-1,+1] — melhor caso para encoding fixo. "
            "Predição: AUC ≤ S1 — mesmo com janela perfeita, "
            "encoding fixo perde para treinável."
        ),
        "overrides": {
            **_BASE,
            "enc_alpha_init": 1.000,
            "freeze_enc_params": True,
            "thr_mode": "soft",   # soft para evitar colapso com min-max
        },
    },
    # ── S1 referência — encoding treinável ───────────────────────────────
    {
        "name": "scale_s1_ref",
        "scaler": "standard",
        "notes": (
            "S1 referência: α treinável, z-score. "
            f"Predição: α convergido para features disc ≈ ω*/π = {OMEGA_STAR_OVER_PI:.4f}. "
            "AUC > todas as variantes S0."
        ),
        "overrides": {
            **_BASE,
            "enc_alpha_init": 0.500,
            "freeze_enc_params": False,
            "thr_mode": "soft",
        },
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# RUNNER POR SEED
# ══════════════════════════════════════════════════════════════════════════════

def _run_one_seed(
    seed: int,
    nq: int,
    sc_name: str,
    sc_tag: str,
    cfg_base,
    sc_dir: Path,
    scaler_type: str,
    PERCENT_SEARCH: int,
    PERCENT_EVAL: int,
) -> Dict[str, Any]:
    """Runner isolado por (seed, nq) — mesmo padrão do causal_experiment.py."""
    DEVICE = "cpu"
    set_seeds(seed)

    nq_dir = sc_dir / f"nq{nq}" / f"seed{seed}"
    nq_dir.mkdir(parents=True, exist_ok=True)
    nq_logger = Logger(nq_dir / "logs")

    # Dataset com scaler configurável por cenário
    X_full, Y_full, ds_info = make_causal_dataset(seed=seed, scaler_type=scaler_type)

    nq_logger.log_to_file("data",
        f"[SCALE] seed={seed} scaler={scaler_type} "
        f"x_min={ds_info['x_min']:.3f} x_max={ds_info['x_max']:.3f} "
        f"balance={ds_info['balance']:.3f} omega_star={OMEGA_STAR}"
    )

    tr_idx, ho_idx = split_holdout(X_full, Y_full,
                                    frac=float(cfg_base.holdout_frac), seed=seed)
    X_train_all, Y_train_all = X_full[tr_idx], Y_full[tr_idx]
    X_holdout,   Y_holdout   = X_full[ho_idx], Y_full[ho_idx]

    (XtrS, YtrS), (XvaS, YvaS) = _make_search_splits_from_train_all(
        X_train_all, Y_train_all,
        percent_search=int(PERCENT_SEARCH),
        seed=int(seed),
        val_frac=float(getattr(cfg_base, "val_frac_search", 0.40)),
    )
    in_dim = int(XtrS.shape[1])

    cfg_nq = make_cfg_for_qubits(cfg_base, int(nq), n_train=len(XtrS), in_dim=in_dim)
    cfg_nq.use_patch_bank = False
    cfg_nq.feature_bank_update = "none"
    cfg_nq.feature_bank_size = in_dim
    cfg_nq.feature_bank_min_size = in_dim
    cfg_nq.feature_bank_schedule = (in_dim,)
    cfg_nq.feature_bank_decay_enabled = False
    cfg_nq.start_qubits = int(nq)
    cfg_nq.min_qubits = max(4, int(nq) - 2)
    cfg_nq.max_qubits = min(10, int(nq) + 2)

    for attr in ["feature_bank_size","n_features","in_dim","d_in","input_dim","n_inputs"]:
        if hasattr(cfg_nq, attr):
            setattr(cfg_nq, attr, in_dim)

    # RL Search
    arch_mat, best_nq, best_proxy = run_arch_search_end2end(
        XtrS, YtrS, XvaS, YvaS,
        cfg=cfg_nq, logger=nq_logger, seed=seed, device=DEVICE,
    )
    arch_mat = sanitize_architecture(arch_mat, int(best_nq))

    # Nested CV
    nested = nested_cv_eval_fixed_arch(
        arch_mat, X_train_all, Y_train_all,
        cfg=cfg_nq, n_qubits=int(best_nq),
        logger=nq_logger, seed=seed, device=DEVICE,
    )

    # Holdout final
    auc_ho, sens_ho, thr_ho, acc_ho, f1_ho = train_final_model_end2end(
        arch_mat, int(best_nq),
        X_train_all, Y_train_all,
        X_holdout, Y_holdout,
        cfg_nq, nq_logger, device=DEVICE, noise=False,
    )

    # Parâmetros de encoding aprendidos
    _alpha_final: Optional[List[float]] = None
    _beta_final:  Optional[List[float]] = None
    try:
        pt = nq_dir / "logs" / "enc_params_final.pt"
        if pt.exists():
            enc = torch.load(str(pt), map_location="cpu", weights_only=False)
            a = enc.get("alpha", None)
            b = enc.get("beta",  None)
            if a is not None:
                _alpha_final = np.asarray(a).flatten().tolist()
                _beta_final  = np.asarray(b).flatten().tolist()
    except Exception as e:
        nq_logger.log_to_file("enc_params", f"[WARN] {e}")

    X_ref = X_train_all[:max(64, int(cfg_nq.cost_measure_samples))]
    cost_obj = measure_cost_from_arch(arch_mat, int(best_nq), cfg_nq, X_ref, seed=seed)
    perf = 0.5 * (nested["auc_mean"] + nested["sens_mean"])

    return {
        "seed":          int(seed),
        "nq":            int(nq),
        "best_nq":       int(best_nq),
        "best_proxy_rl": (None if best_proxy is None else float(best_proxy)),
        "arch_mat":      arch_mat.cpu().numpy().tolist(),
        "nested_cv":     nested,
        "holdout": {
            "thr_star":  float(thr_ho),
            "auc":       float(auc_ho),
            "sens@thr*": float(sens_ho),
            "acc":       float(acc_ho),
            "f1":        float(f1_ho),
        },
        "perf":    float(perf),
        "cost":    float(cost_obj["cost"]),
        "budgets": {
            "ENC":  int(cfg_nq.ENC_budget),
            "ROT":  int(cfg_nq.ROT_budget),
            "CNOT": int(cfg_nq.CNOT_budget),
        },
        "enc_params": {
            "alpha":         _alpha_final,
            "beta":          _beta_final,
            "mode":          str(getattr(cfg_nq, "enc_affine_mode", "per_feature")),
            "feature_names": FEATURE_NAMES,
            "alpha_init":    float(getattr(cfg_nq, "enc_alpha_init", -1)),
            "freeze":        bool(getattr(cfg_nq, "freeze_enc_params", True)),
        },
        "dataset_info": ds_info,
    }


# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISE
# ══════════════════════════════════════════════════════════════════════════════

def analyze_scale_control(results: List[Dict]) -> Dict:
    """
    Verifica as 4 predições pré-registradas e calcula o confundidor de escala.
    """
    auc = {r["scenario"]: r["auc_mean"] for r in results}
    alpha_disc = {r["scenario"]: r["alpha_disc_mean"] for r in results
                  if r["alpha_disc_mean"] is not None}

    s0_g100  = auc.get("scale_s0_g100",  None)
    s0_g050  = auc.get("scale_s0_g050",  None)
    s0_g033  = auc.get("scale_s0_g033",  None)
    s0_g016  = auc.get("scale_s0_g016",  None)
    s0_minmax = auc.get("scale_s0_minmax", None)
    s1_ref   = auc.get("scale_s1_ref",   None)

    verdicts = {}

    # P1: AUC(g100) < AUC(g033) < AUC(S1)
    if all(v is not None for v in [s0_g100, s0_g033, s1_ref]):
        p1 = s0_g100 < s0_g033 < s1_ref
        verdicts["P1_escala_nao_fecha_gap"] = {
            "verified": bool(p1),
            "values": {"g100": s0_g100, "g033": s0_g033, "s1": s1_ref},
            "interpretation": (
                "Escala melhora mas não fecha o gap → efeito espectral confirmado"
                if p1 else
                "Escala fecha o gap → gap pode ser confundidor de escala"
            ),
        }

    # P2: AUC(minmax) < AUC(S1)
    if all(v is not None for v in [s0_minmax, s1_ref]):
        p2 = s0_minmax < s1_ref
        verdicts["P2_minmax_nao_fecha_gap"] = {
            "verified": bool(p2),
            "values": {"minmax": s0_minmax, "s1": s1_ref},
            "interpretation": (
                "Mesmo janela perfeita, encoding fixo perde → efeito espectral"
                if p2 else
                "Janela perfeita fecha o gap → confundidor de escala"
            ),
        }

    # P3: α(features disc) em S1 ≈ ω*/π = 0.732
    if "scale_s1_ref" in alpha_disc:
        a_disc = alpha_disc["scale_s1_ref"]
        tol = 0.15   # tolerância ±0.15
        p3 = abs(a_disc - OMEGA_STAR_OVER_PI) < tol
        verdicts["P3_alpha_converge_omega_star"] = {
            "verified": bool(p3),
            "alpha_disc_mean": float(a_disc),
            "omega_star_over_pi": float(OMEGA_STAR_OVER_PI),
            "delta": float(abs(a_disc - OMEGA_STAR_OVER_PI)),
            "tolerance": tol,
            "interpretation": (
                f"α convergido ({a_disc:.4f}) ≈ ω*/π ({OMEGA_STAR_OVER_PI:.4f}) → "
                "casamento espectral confirmado"
                if p3 else
                f"α convergido ({a_disc:.4f}) ≠ ω*/π ({OMEGA_STAR_OVER_PI:.4f}) → "
                "mecanismo não é casamento espectral direto"
            ),
        }

    # P4: ganho de escala < ganho de treinabilidade
    if all(v is not None for v in [s0_g100, s0_g033, s1_ref]):
        ganho_escala       = s0_g033  - s0_g100
        ganho_treinabilidade = s1_ref - s0_g033
        p4 = ganho_escala < ganho_treinabilidade
        verdicts["P4_treinabilidade_domina"] = {
            "verified": bool(p4),
            "ganho_escala":         float(ganho_escala),
            "ganho_treinabilidade": float(ganho_treinabilidade),
            "ratio":                float(ganho_treinabilidade / (ganho_escala + 1e-6)),
            "interpretation": (
                f"Treinabilidade ({ganho_treinabilidade:.4f}) > escala ({ganho_escala:.4f}) → "
                "encoding treinável é o fator dominante"
                if p4 else
                "Escala explica mais que treinabilidade → revisar argumento"
            ),
        }

    return verdicts


# ══════════════════════════════════════════════════════════════════════════════
# FIGURAS
# ══════════════════════════════════════════════════════════════════════════════

def plot_scale_comparison(results: List[Dict], out_dir: Path) -> None:
    """Barplot AUC por variante + linha S1."""
    labels = [r["scenario"].replace("scale_", "") for r in results]
    aucs   = [r["auc_mean"] for r in results]
    stds   = [r["auc_std"]  for r in results]
    colors = ["#c0392b" if "s0" in r["scenario"] else "#2980b9" for r in results]

    s1_auc = next((r["auc_mean"] for r in results if "s1_ref" in r["scenario"]), None)

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(range(len(labels)), aucs, yerr=stds,
                  color=colors, capsize=4, edgecolor="white", linewidth=0.5)

    if s1_auc is not None:
        ax.axhline(s1_auc, color="#2980b9", ls="--", lw=1.5,
                   label=f"S1 referência ({s1_auc:.3f})")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("AUC holdout (média ± std, 5 seeds)", fontsize=11)
    ax.set_title(
        f"Controle de escala — dataset causal sintético\n"
        f"ω* = {OMEGA_STAR}, ω*/π = {OMEGA_STAR_OVER_PI:.4f}  "
        f"(vermelho = fixo, azul = treinável)",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.set_ylim(0.45, 1.02)

    # Anota valores
    for i, (a, s) in enumerate(zip(aucs, stds)):
        ax.text(i, a + s + 0.01, f"{a:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "scale_control_auc.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Figura AUC: {out_dir / 'scale_control_auc.png'}")


def plot_alpha_comparison(results: List[Dict], out_dir: Path) -> None:
    """
    Barplot α médio por feature para S0 g100, S0 g033, S0 minmax e S1.
    Destaca features discriminativas em vermelho.
    """
    sc_names = ["scale_s0_g100", "scale_s0_g033", "scale_s0_minmax", "scale_s1_ref"]
    fig, axes = plt.subplots(1, len(sc_names), figsize=(18, 4), sharey=False)

    for ax, sc_name in zip(axes, sc_names):
        r = next((r for r in results if r["scenario"] == sc_name), None)
        if r is None or r["alpha_matrix"] is None:
            ax.set_title(sc_name.replace("scale_", ""))
            ax.text(0.5, 0.5, "sem dados", transform=ax.transAxes, ha="center")
            continue

        alpha_matrix = np.array(r["alpha_matrix"])
        mu  = alpha_matrix.mean(axis=0)
        std = alpha_matrix.std(axis=0)
        colors = ["#e74c3c" if i in DISC_IDX else "#95a5a6"
                  for i in range(N_FEATURES)]

        ax.bar(range(N_FEATURES), mu, yerr=std, color=colors,
               capsize=2, edgecolor="white", linewidth=0.3)
        ax.axhline(OMEGA_STAR_OVER_PI, color="#2c3e50", ls="--", lw=1.2,
                   label=f"ω*/π={OMEGA_STAR_OVER_PI:.3f}")
        ax.set_xticks(range(N_FEATURES))
        ax.set_xticklabels(FEATURE_NAMES, rotation=90, fontsize=6)
        ax.set_title(sc_name.replace("scale_", ""), fontsize=9)
        ax.set_ylabel("α_i médio" if ax == axes[0] else "")
        ax.legend(fontsize=7)

    fig.suptitle(
        "α convergido por variante  |  vermelho = features discriminativas "
        f"({FEATURE_NAMES[DISC_IDX[0]]}, {FEATURE_NAMES[DISC_IDX[1]]})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "scale_control_alpha.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Figura α: {out_dir / 'scale_control_alpha.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(DEBUG: bool = False, out_dir: str = "scale_control_out") -> None:
    print(f"\n{'=' * 68}")
    print("  CONTROLE DE ESCALA — Isolamento do efeito espectral vs escala")
    print(f"  ω* = {OMEGA_STAR}  (ω*/π = {OMEGA_STAR_OVER_PI:.4f} ∉ ℤ)")
    print(f"  Dataset causal: {N_FEATURES} features, {N_SAMPLES} amostras")
    print(f"  Predições pré-registradas: P1, P2, P3, P4")
    mode_str = "DEBUG" if DEBUG else "PUBLICAÇÃO"
    print(f"  Modo: {mode_str}")
    print(f"{'=' * 68}\n")

    if DEBUG:
        cfg0  = ConfigDebug()
        SEEDS = [0]
    else:
        cfg0  = Config()
        SEEDS = [0, 1, 2, 3, 4]

    root_out = Path(out_dir)
    root_out.mkdir(parents=True, exist_ok=True)

    QUBITS_LIST   = [4, 6]
    PERCENT_SEARCH = int(cfg0.percent_search)
    PERCENT_EVAL   = int(cfg0.percent_eval)

    all_results = []

    for sc in SCALE_SCENARIOS:
        sc_name   = str(sc["name"])
        sc_over   = dict(sc.get("overrides", {}))
        sc_tag_   = scenario_tag(sc_name)
        sc_scaler = str(sc.get("scaler", "standard"))
        sc_note   = str(sc.get("notes", ""))

        print(f"\n{'─' * 68}")
        print(f"  Cenário: {sc_name}  [{sc_tag_}]")
        print(f"  {sc_note}")
        print(f"{'─' * 68}")

        sc_dir = root_out / sc_tag_
        (sc_dir / "logs").mkdir(parents=True, exist_ok=True)

        cfg_base = apply_overrides(cfg0, sc_over)

        N_JOBS = min(len(SEEDS) * len(QUBITS_LIST), multiprocessing.cpu_count())
        print(f"[parallel] {len(SEEDS)} seeds × {len(QUBITS_LIST)} qubits → n_jobs={N_JOBS}")

        raw = Parallel(n_jobs=N_JOBS, backend="loky", verbose=10)(
            delayed(_run_one_seed)(
                seed=seed, nq=nq,
                sc_name=sc_name, sc_tag=sc_tag_,
                cfg_base=cfg_base, sc_dir=sc_dir,
                scaler_type=sc_scaler,
                PERCENT_SEARCH=PERCENT_SEARCH,
                PERCENT_EVAL=PERCENT_EVAL,
            )
            for seed in SEEDS
            for nq in QUBITS_LIST
        )

        # Agrega — melhor nq por perf por seed
        by_seed = defaultdict(dict)
        for res in raw:
            by_seed[res["seed"]][str(res["nq"])] = res

        aucs_ho     = []
        alpha_seeds = []

        for seed in SEEDS:
            rlqcv = by_seed[seed]
            best  = max(rlqcv.values(), key=lambda x: x["perf"], default=None)
            if best is None:
                continue
            aucs_ho.append(best["holdout"]["auc"])
            a = best["enc_params"]["alpha"]
            if a is not None:
                alpha_seeds.append(np.asarray(a, dtype=np.float64))

        # CI bootstrap
        auc_mean = auc_lo = auc_hi = float("nan")
        if len(aucs_ho) >= 2:
            auc_mean, auc_lo, auc_hi = mean_ci_bootstrap(
                aucs_ho, B=int(cfg0.bootstrap_B), alpha=float(cfg0.ci_alpha), seed=0
            )

        # α médio nas features discriminativas
        alpha_disc_mean = None
        alpha_matrix    = None
        if alpha_seeds:
            alpha_matrix = np.stack(alpha_seeds, axis=0)  # (seeds, features)
            d1, d2 = DISC_IDX
            alpha_disc_mean = float(alpha_matrix[:, [d1, d2]].mean())
            alpha_noise_mean = float(
                np.delete(alpha_matrix, [d1, d2], axis=1).mean()
            )
            print(f"  α disc (x1,x7): {alpha_disc_mean:.4f}  "
                  f"α ruído: {alpha_noise_mean:.4f}  "
                  f"ω*/π esperado: {OMEGA_STAR_OVER_PI:.4f}")

        print(f"  AUC: {auc_mean:.4f} [{auc_lo:.4f}; {auc_hi:.4f}]")

        sc_result = {
            "scenario":        sc_name,
            "scaler":          sc_scaler,
            "alpha_init":      float(sc_over.get("enc_alpha_init", -1)),
            "freeze":          bool(sc_over.get("freeze_enc_params", True)),
            "notes":           sc_note,
            "auc_mean":        float(auc_mean),
            "auc_std":         float(np.std(aucs_ho)) if aucs_ho else float("nan"),
            "auc_lo":          float(auc_lo),
            "auc_hi":          float(auc_hi),
            "auc_per_seed":    [float(a) for a in aucs_ho],
            "alpha_disc_mean": alpha_disc_mean,
            "alpha_matrix":    (alpha_matrix.tolist() if alpha_matrix is not None else None),
            "n_seeds_ok":      len(aucs_ho),
        }
        all_results.append(sc_result)

        sc_json = sc_dir / f"results_{sc_tag_}.json"
        sc_json.write_text(json.dumps(sc_result, indent=2), encoding="utf-8")
        print(f"[OK] {sc_json}")

    # ── Análise das predições ─────────────────────────────────────────────────
    print(f"\n{'=' * 68}")
    print("  ANÁLISE DAS PREDIÇÕES PRÉ-REGISTRADAS")
    print(f"{'=' * 68}")

    verdicts = analyze_scale_control(all_results)
    for pname, v in verdicts.items():
        status = "✓ VERIFICADA" if v["verified"] else "✗ NÃO VERIFICADA"
        print(f"\n  {pname}: {status}")
        print(f"  {v['interpretation']}")

    # ── Figuras ───────────────────────────────────────────────────────────────
    plot_scale_comparison(all_results, root_out)
    plot_alpha_comparison(all_results, root_out)

    # ── Sumário final ─────────────────────────────────────────────────────────
    summary = {
        "meta": {
            "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "omega_star":       OMEGA_STAR,
            "omega_star_over_pi": float(OMEGA_STAR_OVER_PI),
            "disc_idx":         list(DISC_IDX),
            "disc_features":    [FEATURE_NAMES[i] for i in DISC_IDX],
            "n_features":       N_FEATURES,
            "n_samples":        N_SAMPLES,
            "seeds":            SEEDS,
        },
        "predicoes_pre_registradas": {
            "P1": "AUC(g100) < AUC(g033) < AUC(S1) — escala não fecha gap",
            "P2": "AUC(minmax) < AUC(S1) — mesmo janela perfeita, fixo perde",
            "P3": f"α(disc) em S1 ≈ ω*/π = {OMEGA_STAR_OVER_PI:.4f} ± 0.15",
            "P4": "ganho treinabilidade > ganho escala",
        },
        "resultados": all_results,
        "verdicts":   verdicts,
    }

    agg_path = root_out / "results_scale_control.json"
    agg_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Sumário: {agg_path}")

    # Veredicto em texto
    verdict_path = root_out / "summary_scale_control.txt"
    with open(verdict_path, "w", encoding="utf-8") as f:
        f.write("=" * 68 + "\n")
        f.write("CONTROLE DE ESCALA — Veredicto\n")
        f.write("=" * 68 + "\n\n")
        f.write(f"Dataset: y = 1[sin({OMEGA_STAR}·x1) + sin({OMEGA_STAR}·x7) > 0]\n")
        f.write(f"ω* = {OMEGA_STAR}  |  ω*/π = {OMEGA_STAR_OVER_PI:.4f}\n\n")
        f.write("Resultados por variante:\n")
        for r in all_results:
            f.write(
                f"  {r['scenario']:<25} "
                f"α_init={r['alpha_init']:.3f}  freeze={r['freeze']}  "
                f"scaler={r['scaler']:<8}  "
                f"AUC={r['auc_mean']:.4f} ± {r['auc_std']:.4f}\n"
            )
        f.write("\nPredições pré-registradas:\n")
        for pname, v in verdicts.items():
            status = "VERIFICADA" if v["verified"] else "NÃO VERIFICADA"
            f.write(f"  {pname}: {status}\n")
            f.write(f"    {v['interpretation']}\n")
        f.write("\n" + "=" * 68 + "\n")

    print(f"[OK] Veredicto: {verdict_path}")
    print(f"\n{'=' * 68}")
    print(f"  Resultados em: {root_out.resolve()}")
    print(f"{'=' * 68}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MODO 2 — VARREDURA DE ω*
# ══════════════════════════════════════════════════════════════════════════════

# Predições pré-registradas por valor de ω*
# g_esperado = ω*/π — valor que inner_train deve convergir para features disc
OMEGA_SWEEP = [
    # (omega_star, label,       controle_negativo)
    (0.5,          "w0.5",      False),   # g esperado = 0.159
    (1.0,          "w1.0",      False),   # g esperado = 0.318
    (1.5,          "w1.5",      False),   # g esperado = 0.477
    (2.3,          "w2.3",      False),   # g esperado = 0.732 (caso principal)
    (np.pi,        "w_pi",      True),    # g esperado = 1.000 — CONTROLE (S0 funciona)
    (2 * np.pi,    "w_2pi",     True),    # g esperado = 2.000 — CONTROLE (S0 funciona)
]


def make_causal_dataset_omega(
    seed: int,
    omega_star: float,
    scaler_type: str = "standard",
    n_samples: int = N_SAMPLES,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Igual ao make_causal_dataset mas com ω* configurável.
    Usado na varredura para testar diferentes frequências alvo.

    scaler_type:
        "standard" → StandardScaler global (z-score de tudo)
                     Features disc (U[-1,1]) ficam com std≈0.577
                     → frequência efetiva = ω* × 0.577 ≠ ω*
        "minmax"   → MinMaxScaler global [-1,1]
        "mixed"    → MinMaxScaler[-1,1] só nas features disc (DISC_IDX)
                     + StandardScaler nas features de ruído
                     → frequência efetiva = ω* exato nas features disc
                     → condição ideal para verificar P3: α_disc ≈ ω*/π
    """
    rng = np.random.default_rng(seed)

    X = rng.standard_normal((n_samples, N_FEATURES)).astype(np.float32)
    d1, d2 = DISC_IDX
    X[:, d1] = rng.uniform(-1, 1, n_samples).astype(np.float32)
    X[:, d2] = rng.uniform(-1, 1, n_samples).astype(np.float32)

    # Rótulo gerado ANTES do pré-processamento (sobre dado bruto U[-1,1])
    y_raw = (
        np.sin(omega_star * X[:, d1]) + np.sin(omega_star * X[:, d2]) > 0
    ).astype(np.float32)

    n_pos   = int(y_raw.sum())
    n_neg   = n_samples - n_pos
    balance = n_pos / n_samples

    X_scaled = X.copy()

    if scaler_type == "mixed":
        # Features discriminativas: MinMaxScaler[-1,1] → ω_efetivo = ω* exato
        mm = MinMaxScaler(feature_range=(-1, 1))
        X_scaled[:, [d1, d2]] = mm.fit_transform(X[:, [d1, d2]])
        # Features de ruído: StandardScaler (z-score)
        noise_idx = [i for i in range(N_FEATURES) if i not in (d1, d2)]
        ss = StandardScaler()
        X_scaled[:, noise_idx] = ss.fit_transform(X[:, noise_idx])
        omega_efetivo = omega_star  # janela [-1,1] → ω_efetivo = ω*
        g_esperado_efetivo = omega_star / np.pi
    elif scaler_type == "minmax":
        scaler = MinMaxScaler(feature_range=(-1, 1))
        X_scaled = scaler.fit_transform(X).astype(np.float32)
        omega_efetivo = omega_star
        g_esperado_efetivo = omega_star / np.pi
    else:  # "standard"
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X).astype(np.float32)
        # Após z-score, U[-1,1] tem std≈0.577 → ω_efetivo = ω*×0.577
        std_uniform = 1.0 / np.sqrt(3)
        omega_efetivo = omega_star * std_uniform
        g_esperado_efetivo = omega_efetivo / np.pi

    X_scaled = X_scaled.astype(np.float32)
    Y = y_raw.reshape(-1, 1)
    idx = rng.permutation(n_samples)

    info = {
        "omega_star":           omega_star,
        "omega_efetivo":        omega_efetivo,
        "g_esperado":           omega_star / np.pi,
        "g_esperado_efetivo":   g_esperado_efetivo,
        "scaler_type":          scaler_type,
        "x_min":                float(X_scaled.min()),
        "x_max":                float(X_scaled.max()),
        "x_std":                float(X_scaled.std()),
        "balance":              balance,
        "n_pos":                n_pos,
        "n_neg":                n_neg,
    }
    return X_scaled[idx], Y[idx], info


def _run_one_seed_omega(
    seed: int,
    nq: int,
    omega_star: float,
    label: str,
    freeze: bool,
    alpha_init: float,
    cfg_base,
    sc_dir: Path,
    PERCENT_SEARCH: int,
    PERCENT_EVAL: int,
) -> Dict[str, Any]:
    """Runner para a varredura de ω* — mesmo padrão do _run_one_seed."""
    DEVICE = "cpu"
    set_seeds(seed)

    nq_dir = sc_dir / f"nq{nq}" / f"seed{seed}"
    nq_dir.mkdir(parents=True, exist_ok=True)
    nq_logger = Logger(nq_dir / "logs")

    X_full, Y_full, ds_info = make_causal_dataset_omega(
        seed=seed, omega_star=omega_star
    )

    tr_idx, ho_idx = split_holdout(
        X_full, Y_full, frac=float(cfg_base.holdout_frac), seed=seed
    )
    X_train_all, Y_train_all = X_full[tr_idx], Y_full[tr_idx]
    X_holdout,   Y_holdout   = X_full[ho_idx], Y_full[ho_idx]

    (XtrS, YtrS), (XvaS, YvaS) = _make_search_splits_from_train_all(
        X_train_all, Y_train_all,
        percent_search=int(PERCENT_SEARCH),
        seed=int(seed),
        val_frac=float(getattr(cfg_base, "val_frac_search", 0.40)),
    )
    in_dim = int(XtrS.shape[1])

    cfg_nq = make_cfg_for_qubits(cfg_base, int(nq), n_train=len(XtrS), in_dim=in_dim)
    cfg_nq.use_patch_bank              = False
    cfg_nq.feature_bank_update         = "none"
    cfg_nq.feature_bank_size           = in_dim
    cfg_nq.feature_bank_min_size       = in_dim
    cfg_nq.feature_bank_schedule       = (in_dim,)
    cfg_nq.feature_bank_decay_enabled  = False
    cfg_nq.start_qubits = int(nq)
    cfg_nq.min_qubits   = max(4, int(nq) - 2)
    cfg_nq.max_qubits   = min(10, int(nq) + 2)
    cfg_nq.enc_alpha_init     = alpha_init
    cfg_nq.freeze_enc_params  = freeze

    for attr in ["feature_bank_size","n_features","in_dim","d_in","input_dim","n_inputs"]:
        if hasattr(cfg_nq, attr):
            setattr(cfg_nq, attr, in_dim)

    arch_mat, best_nq, best_proxy = run_arch_search_end2end(
        XtrS, YtrS, XvaS, YvaS,
        cfg=cfg_nq, logger=nq_logger, seed=seed, device=DEVICE,
    )
    arch_mat = sanitize_architecture(arch_mat, int(best_nq))

    nested = nested_cv_eval_fixed_arch(
        arch_mat, X_train_all, Y_train_all,
        cfg=cfg_nq, n_qubits=int(best_nq),
        logger=nq_logger, seed=seed, device=DEVICE,
    )

    auc_ho, sens_ho, thr_ho, acc_ho, f1_ho = train_final_model_end2end(
        arch_mat, int(best_nq),
        X_train_all, Y_train_all,
        X_holdout, Y_holdout,
        cfg_nq, nq_logger, device=DEVICE, noise=False,
    )

    _alpha_final: Optional[List[float]] = None
    try:
        pt = nq_dir / "logs" / "enc_params_final.pt"
        if pt.exists():
            enc = torch.load(str(pt), map_location="cpu", weights_only=False)
            a = enc.get("alpha", None)
            if a is not None:
                _alpha_final = np.asarray(a).flatten().tolist()
    except Exception as e:
        nq_logger.log_to_file("enc_params", f"[WARN] {e}")

    X_ref    = X_train_all[:max(64, int(cfg_nq.cost_measure_samples))]
    cost_obj = measure_cost_from_arch(arch_mat, int(best_nq), cfg_nq, X_ref, seed=seed)
    perf     = 0.5 * (nested["auc_mean"] + nested["sens_mean"])

    return {
        "seed":          int(seed),
        "nq":            int(nq),
        "best_nq":       int(best_nq),
        "omega_star":    float(omega_star),
        "g_esperado":    float(omega_star / np.pi),
        "label":         label,
        "freeze":        freeze,
        "alpha_init":    alpha_init,
        "nested_cv":     nested,
        "holdout": {
            "auc":       float(auc_ho),
            "sens@thr*": float(sens_ho),
            "acc":       float(acc_ho),
            "f1":        float(f1_ho),
        },
        "perf":          float(perf),
        "enc_params": {
            "alpha":         _alpha_final,
            "feature_names": FEATURE_NAMES,
        },
        "dataset_info": ds_info,
    }


def main_sweep(DEBUG: bool = False, out_dir: str = "sweep_omega_out") -> None:
    """
    Varredura de ω* — roda S0 e S1 para cada valor de ω* e verifica:
      - P_sweep_1: AUC(S1) > AUC(S0) para ω*/π ∉ ℤ (não-controle)
      - P_sweep_2: AUC(S0) ≈ AUC(S1) para ω*∈{π, 2π} (controle negativo)
      - P_sweep_3: α_disc em S1 ≈ ω*/π para cada ω* (casamento espectral)
      - P_sweep_4: gap(S1-S0) correlaciona com dist(ω*/π, ℤ)
    """
    print(f"\n{'=' * 68}")
    print("  VARREDURA DE ω* — Predições pré-registradas")
    print(f"  ω* sweep: {[f'{w:.4f}' for w, _, _ in OMEGA_SWEEP]}")
    print(f"  Controles negativos: ω*∈{{π={np.pi:.4f}, 2π={2*np.pi:.4f}}}")
    mode_str = "DEBUG" if DEBUG else "PUBLICAÇÃO"
    print(f"  Modo: {mode_str}")
    print(f"{'=' * 68}\n")

    # Predições pré-registradas (escrever ANTES de rodar)
    print("  PREDIÇÕES PRÉ-REGISTRADAS:")
    for omega, label, is_ctrl in OMEGA_SWEEP:
        g_esp = omega / np.pi
        dist_Z = abs(g_esp - round(g_esp))   # distância ao inteiro mais próximo
        if is_ctrl:
            print(f"    {label}: ω*={omega:.4f}, g_esp={g_esp:.4f} ∈ ℤ "
                  f"→ AUC(S0) ≈ AUC(S1), α_disc≈{g_esp:.3f}")
        else:
            print(f"    {label}: ω*={omega:.4f}, g_esp={g_esp:.4f}, dist(ℤ)={dist_Z:.4f} "
                  f"→ AUC(S0) < AUC(S1), α_disc≈{g_esp:.3f}")
    print()

    if DEBUG:
        cfg0  = ConfigDebug()
        SEEDS = [0]
    else:
        cfg0  = Config()
        SEEDS = [0, 1, 2, 3, 4]

    root_out = Path(out_dir)
    root_out.mkdir(parents=True, exist_ok=True)

    QUBITS_LIST    = [4, 6]
    PERCENT_SEARCH = int(cfg0.percent_search)
    PERCENT_EVAL   = int(cfg0.percent_eval)

    # Config base — S1 (treinável)
    cfg_s1 = apply_overrides(cfg0, {
        **_BASE,
        "enc_alpha_init":   0.5,
        "freeze_enc_params": False,
        "thr_mode":         "soft",
        "thr_policy":       "youden",
    })
    # Config base — S0 (fixo α=1.0)
    cfg_s0 = apply_overrides(cfg0, {
        **_BASE,
        "enc_alpha_init":   1.0,
        "freeze_enc_params": True,
        "thr_mode":         "hard",
        "thr_policy":       "youden",
    })

    sweep_results = []

    for omega_star, label, is_ctrl in OMEGA_SWEEP:
        g_esp = omega_star / np.pi
        print(f"\n{'─' * 68}")
        print(f"  ω* = {omega_star:.4f}  (g_esp = {g_esp:.4f})  "
              f"{'[CONTROLE NEGATIVO]' if is_ctrl else ''}")
        print(f"{'─' * 68}")

        for mode_name, freeze, alpha_init, cfg_base in [
            ("S0_fixo",     True,  1.0, cfg_s0),
            ("S1_trainavel", False, 0.5, cfg_s1),
        ]:
            sc_dir = root_out / f"{label}_{mode_name}"
            sc_dir.mkdir(parents=True, exist_ok=True)

            N_JOBS = min(len(SEEDS) * len(QUBITS_LIST), multiprocessing.cpu_count())
            print(f"  [{mode_name}] {len(SEEDS)} seeds × {len(QUBITS_LIST)} qubits "
                  f"→ n_jobs={N_JOBS}")

            raw = Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(
                delayed(_run_one_seed_omega)(
                    seed=seed, nq=nq,
                    omega_star=omega_star, label=label,
                    freeze=freeze, alpha_init=alpha_init,
                    cfg_base=cfg_base, sc_dir=sc_dir,
                    PERCENT_SEARCH=PERCENT_SEARCH,
                    PERCENT_EVAL=PERCENT_EVAL,
                )
                for seed in SEEDS
                for nq in QUBITS_LIST
            )

            # Agrega — melhor nq por perf
            by_seed = defaultdict(dict)
            for res in raw:
                by_seed[res["seed"]][str(res["nq"])] = res

            aucs_ho      = []
            alpha_disc_s = []

            for seed in SEEDS:
                best = max(by_seed[seed].values(),
                           key=lambda x: x["perf"], default=None)
                if best is None:
                    continue
                aucs_ho.append(best["holdout"]["auc"])
                a = best["enc_params"]["alpha"]
                if a is not None:
                    arr = np.asarray(a)
                    d1, d2 = DISC_IDX
                    alpha_disc_s.append(float(arr[[d1, d2]].mean()))

            auc_mean = auc_lo = auc_hi = float("nan")
            if len(aucs_ho) >= 2:
                auc_mean, auc_lo, auc_hi = mean_ci_bootstrap(
                    aucs_ho, B=int(cfg0.bootstrap_B),
                    alpha=float(cfg0.ci_alpha), seed=0,
                )

            alpha_disc_mean = float(np.mean(alpha_disc_s)) if alpha_disc_s else None

            print(f"    AUC: {auc_mean:.4f} [{auc_lo:.4f}; {auc_hi:.4f}]  "
                  f"α_disc: {f'{alpha_disc_mean:.4f}' if alpha_disc_mean is not None else 'N/A'}  "
                  f"g_esp: {g_esp:.4f}")

            sweep_results.append({
                "omega_star":       float(omega_star),
                "g_esperado":       float(g_esp),
                "label":            label,
                "mode":             mode_name,
                "is_controle":      bool(is_ctrl),
                "freeze":           freeze,
                "auc_mean":         float(auc_mean),
                "auc_std":          float(np.std(aucs_ho)) if aucs_ho else float("nan"),
                "auc_lo":           float(auc_lo),
                "auc_hi":           float(auc_hi),
                "auc_per_seed":     [float(a) for a in aucs_ho],
                "alpha_disc_mean":  alpha_disc_mean,
                "n_seeds_ok":       len(aucs_ho),
            })

    # ── Análise das predições da varredura ────────────────────────────────────
    print(f"\n{'=' * 68}")
    print("  ANÁLISE DAS PREDIÇÕES DA VARREDURA")
    print(f"{'=' * 68}")

    verdicts_sweep = {}

    # P_sweep_1: AUC(S1) > AUC(S0) para ω*/π ∉ ℤ
    non_ctrl = [(r["omega_star"], r["auc_mean"])
                for r in sweep_results
                if not r["is_controle"] and r["mode"] == "S1_trainavel"]
    non_ctrl_s0 = {r["omega_star"]: r["auc_mean"]
                   for r in sweep_results
                   if not r["is_controle"] and r["mode"] == "S0_fixo"}

    p1_checks = []
    for omega, auc_s1 in non_ctrl:
        auc_s0 = non_ctrl_s0.get(omega)
        if auc_s0 is not None:
            p1_checks.append((omega, auc_s1 > auc_s0, auc_s1, auc_s0))

    p1_verified = all(v for _, v, _, _ in p1_checks)
    verdicts_sweep["P_sweep_1_S1_supera_S0_nao_ctrl"] = {
        "verified": bool(p1_verified),
        "checks":   [(f"ω*={o:.4f}", v, f"S1={s1:.4f}", f"S0={s0:.4f}")
                     for o, v, s1, s0 in p1_checks],
        "interpretation": (
            "S1 supera S0 em todos os ω* com ω*/π ∉ ℤ → efeito espectral"
            if p1_verified else
            "S1 não supera S0 em todos os casos → revisar argumento"
        ),
    }

    # P_sweep_2: AUC(S0) ≈ AUC(S1) para controles {π, 2π}
    ctrl_pairs = {}
    for r in sweep_results:
        if r["is_controle"]:
            ctrl_pairs.setdefault(r["omega_star"], {})[r["mode"]] = r["auc_mean"]

    p2_checks = []
    tol_ctrl  = 0.05
    for omega, modes in ctrl_pairs.items():
        s0 = modes.get("S0_fixo")
        s1 = modes.get("S1_trainavel")
        if s0 is not None and s1 is not None:
            close = abs(s1 - s0) < tol_ctrl
            p2_checks.append((omega, close, s1, s0))

    p2_verified = all(v for _, v, _, _ in p2_checks)
    verdicts_sweep["P_sweep_2_controle_S0_aprox_S1"] = {
        "verified":   bool(p2_verified),
        "tolerance":  tol_ctrl,
        "checks":     [(f"ω*={o:.4f}", v, f"S1={s1:.4f}", f"S0={s0:.4f}")
                       for o, v, s1, s0 in p2_checks],
        "interpretation": (
            f"S0 ≈ S1 (|Δ|<{tol_ctrl}) nos controles ω*∈{{π,2π}} → "
            "encoding fixo funciona quando ω*/π ∈ ℤ (controle negativo validado)"
            if p2_verified else
            "S0 não aproxima S1 nos controles → revisar implementação"
        ),
    }

    # P_sweep_3: α_disc em S1 ≈ ω*/π
    s1_results = [r for r in sweep_results if r["mode"] == "S1_trainavel"
                  and r["alpha_disc_mean"] is not None]
    tol_alpha  = 0.15
    p3_checks  = []
    for r in s1_results:
        delta = abs(r["alpha_disc_mean"] - r["g_esperado"])
        p3_checks.append((r["omega_star"], delta < tol_alpha,
                          r["alpha_disc_mean"], r["g_esperado"]))

    p3_verified = all(v for _, v, _, _ in p3_checks)
    verdicts_sweep["P_sweep_3_alpha_converge_g_esperado"] = {
        "verified":  bool(p3_verified),
        "tolerance": tol_alpha,
        "checks":    [(f"ω*={o:.4f}", v,
                       f"α_disc={a:.4f}", f"g_esp={g:.4f}")
                      for o, v, a, g in p3_checks],
        "interpretation": (
            "α_disc ≈ ω*/π em todos os casos → casamento espectral confirmado"
            if p3_verified else
            "α_disc não converge para ω*/π em todos os casos → "
            "mecanismo mais complexo"
        ),
    }

    # P_sweep_4: gap(S1-S0) correlaciona com dist(ω*/π, ℤ)
    gaps  = []
    dists = []
    for r_s1 in sweep_results:
        if r_s1["mode"] != "S1_trainavel":
            continue
        r_s0 = next((r for r in sweep_results
                     if r["omega_star"] == r_s1["omega_star"]
                     and r["mode"] == "S0_fixo"), None)
        if r_s0 is None:
            continue
        g = r_s1["g_esperado"]
        dist_Z = abs(g - round(g))
        gap    = r_s1["auc_mean"] - r_s0["auc_mean"]
        gaps.append(gap)
        dists.append(dist_Z)

    corr_p4 = float(np.corrcoef(dists, gaps)[0, 1]) if len(gaps) >= 3 else float("nan")
    p4_verified = corr_p4 > 0.6
    verdicts_sweep["P_sweep_4_gap_correlaciona_dist_Z"] = {
        "verified":         bool(p4_verified),
        "pearson_r":        corr_p4,
        "gaps":             gaps,
        "dists_to_Z":       dists,
        "interpretation": (
            f"Correlação gap×dist(ω*/π,ℤ) = {corr_p4:.3f} > 0.6 → "
            "gap cresce com incompatibilidade espectral"
            if p4_verified else
            f"Correlação gap×dist(ω*/π,ℤ) = {corr_p4:.3f} ≤ 0.6 → "
            "relação não monotônica"
        ),
    }

    for pname, v in verdicts_sweep.items():
        status = "✓ VERIFICADA" if v["verified"] else "✗ NÃO VERIFICADA"
        print(f"\n  {pname}: {status}")
        print(f"  {v['interpretation']}")

    # ── Figura da varredura ───────────────────────────────────────────────────
    _plot_sweep(sweep_results, root_out)

    # ── Salva JSON ────────────────────────────────────────────────────────────
    summary_sweep = {
        "meta": {
            "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "omega_sweep": [{"omega": w, "label": l, "is_ctrl": c,
                             "g_esperado": w/np.pi}
                            for w, l, c in OMEGA_SWEEP],
            "seeds":      SEEDS,
            "n_features": N_FEATURES,
            "n_samples":  N_SAMPLES,
        },
        "predicoes_pre_registradas": {
            "P_sweep_1": "AUC(S1) > AUC(S0) para todos ω* com ω*/π ∉ ℤ",
            "P_sweep_2": "AUC(S0) ≈ AUC(S1) para ω*∈{π, 2π} (controle negativo)",
            "P_sweep_3": "α_disc em S1 ≈ ω*/π ± 0.15 para cada ω*",
            "P_sweep_4": "gap(S1-S0) correlaciona com dist(ω*/π, ℤ), r > 0.6",
        },
        "resultados":  sweep_results,
        "verdicts":    verdicts_sweep,
    }

    agg = root_out / "results_sweep_omega.json"
    agg.write_text(json.dumps(summary_sweep, indent=2), encoding="utf-8")
    print(f"\n[OK] Sumário varredura: {agg}")

    # Veredicto em texto
    vpath = root_out / "summary_sweep_omega.txt"
    with open(vpath, "w", encoding="utf-8") as f:
        f.write("=" * 68 + "\n")
        f.write("VARREDURA ω* — Veredicto\n")
        f.write("=" * 68 + "\n\n")
        f.write(f"{'ω*':>8} {'g_esp':>8} {'ctrl':>6} {'AUC_S0':>8} "
                f"{'AUC_S1':>8} {'gap':>8} {'α_disc':>8} {'g_esp':>8}\n")
        f.write("-" * 68 + "\n")
        for r_s1 in [r for r in sweep_results if r["mode"] == "S1_trainavel"]:
            r_s0 = next((r for r in sweep_results
                         if r["omega_star"] == r_s1["omega_star"]
                         and r["mode"] == "S0_fixo"), None)
            auc_s0 = r_s0["auc_mean"] if r_s0 else float("nan")
            gap    = r_s1["auc_mean"] - auc_s0
            alpha  = r_s1["alpha_disc_mean"] or float("nan")
            ctrl   = "SIM" if r_s1["is_controle"] else "nao"
            f.write(
                f"{r_s1['omega_star']:>8.4f} "
                f"{r_s1['g_esperado']:>8.4f} "
                f"{ctrl:>6} "
                f"{auc_s0:>8.4f} "
                f"{r_s1['auc_mean']:>8.4f} "
                f"{gap:>8.4f} "
                f"{alpha:>8.4f} "
                f"{r_s1['g_esperado']:>8.4f}\n"
            )
        f.write("\nPredições:\n")
        for pname, v in verdicts_sweep.items():
            status = "VERIFICADA" if v["verified"] else "NÃO VERIFICADA"
            f.write(f"  {pname}: {status}\n")
            f.write(f"    {v['interpretation']}\n")
        f.write("\n" + "=" * 68 + "\n")

    print(f"[OK] Veredicto: {vpath}")
    print(f"\n  Resultados em: {root_out.resolve()}\n")


def _plot_sweep(results: List[Dict], out_dir: Path) -> None:
    """
    4 painéis:
      A — AUC S0 vs S1 por ω* (linha)
      B — gap(S1-S0) vs dist(ω*/π, ℤ) (scatter)
      C — α_disc convergido vs g_esperado (scatter + diagonal)
      D — gap por label com controles destacados
    """
    s0_map = {r["omega_star"]: r for r in results if r["mode"] == "S0_fixo"}
    s1_map = {r["omega_star"]: r for r in results if r["mode"] == "S1_trainavel"}
    omegas = sorted(s1_map.keys())

    auc_s0 = [s0_map[w]["auc_mean"] if w in s0_map else float("nan") for w in omegas]
    auc_s1 = [s1_map[w]["auc_mean"] for w in omegas]
    gaps   = [s1 - s0 for s1, s0 in zip(auc_s1, auc_s0)]
    dists  = [abs((w/np.pi) - round(w/np.pi)) for w in omegas]
    labels = [s1_map[w]["label"] for w in omegas]
    is_ctrl= [s1_map[w]["is_controle"] for w in omegas]
    alphas = [s1_map[w]["alpha_disc_mean"] or float("nan") for w in omegas]
    g_esp  = [w/np.pi for w in omegas]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Varredura ω* — Experimento Sintético", fontsize=13, fontweight="bold")

    colors_pts = ["#888888" if c else "#c0392b" for c in is_ctrl]

    # A — AUC vs ω*
    ax = axes[0, 0]
    x = range(len(omegas))
    ax.plot(x, auc_s1, "o-", color="#2980b9", lw=2, ms=7, label="S1 treinável")
    ax.plot(x, auc_s0, "s--", color="#c0392b", lw=1.5, ms=6, label="S0 fixo")
    for i, (ctrl, lbl) in enumerate(zip(is_ctrl, labels)):
        if ctrl:
            ax.axvspan(i - 0.4, i + 0.4, alpha=0.12, color="#2ecc71",
                       label="Controle" if i == list(is_ctrl).index(True) else "")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AUC holdout")
    ax.set_title("(A) AUC por ω*", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_ylim(0.45, 1.02)

    # B — gap vs dist(ℤ)
    ax = axes[0, 1]
    sc = ax.scatter(dists, gaps, c=colors_pts, s=80, zorder=5)
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (dists[i], gaps[i]),
                    textcoords="offset points", xytext=(5, 3), fontsize=8)
    # linha de tendência
    if len(dists) >= 3:
        z = np.polyfit(dists, gaps, 1)
        xr = np.linspace(min(dists), max(dists), 50)
        ax.plot(xr, np.polyval(z, xr), "--", color="#555", lw=1.2, alpha=0.7)
    ax.axhline(0, color="#aaa", lw=0.8)
    ax.set_xlabel("dist(ω*/π, ℤ)")
    ax.set_ylabel("gap AUC (S1 − S0)")
    ax.set_title("(B) Gap vs incompatibilidade espectral", fontsize=10)

    # C — α_disc vs g_esperado
    ax = axes[1, 0]
    valid = [(g, a) for g, a in zip(g_esp, alphas) if not np.isnan(a)]
    if valid:
        gv, av = zip(*valid)
        ax.scatter(gv, av, c="#2980b9", s=80, zorder=5)
        for i, (g, a) in enumerate(valid):
            ax.annotate(labels[i], (g, a),
                        textcoords="offset points", xytext=(5, 3), fontsize=8)
        lim = max(max(gv), max(av)) * 1.1
        ax.plot([0, lim], [0, lim], "--", color="#888", lw=1.2,
                label="α_disc = g_esp (ideal)")
        ax.set_xlabel("g_esperado = ω*/π")
        ax.set_ylabel("α_disc convergido (média seeds)")
        ax.set_title("(C) Casamento espectral: α_disc ≈ g_esp", fontsize=10)
        ax.legend(fontsize=8)

    # D — gap por label
    ax = axes[1, 1]
    bar_colors = ["#2ecc71" if c else "#c0392b" for c in is_ctrl]
    ax.bar(range(len(labels)), gaps, color=bar_colors, edgecolor="white")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("gap AUC (S1 − S0)")
    ax.set_title("(D) Gap por ω*  |  verde = controle negativo", fontsize=10)

    plt.tight_layout()
    out = out_dir / "sweep_omega_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Figura varredura: {out}")



# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENTO P3 — Verificação de casamento espectral com dado sintético puro
# ══════════════════════════════════════════════════════════════════════════════

def main_p3(DEBUG: bool = False, out_dir: str = "p3_synthetic_out") -> None:
    """
    Verifica P3: encoding treinável aprende g → ω*/π quando ω* é conhecido.

    Dado sintético puro: X ~ N(0,1)^d, Y = sign(Σᵢ sin(ω*·xᵢ) + ε)
    O ω* é conhecido por construção → P3 é verificável diretamente.

    Experimento separado do controle de escala (que usa dado real do BCW
    onde ω* não é conhecido). P3 no dado real não faz sentido verificar.

    Predições pré-registradas:
      P3a: Adam aprende g_i → ω*/π em ≥ 5/6 seeds (gaussiana → T4)
      P3b: Erro de encoding fixo (g=1) é > 5% (T2)
      P3c: Encoding treinável tem erro ≈ 0% (T2 + T4)
      P3d: g convergido = ω*/π com |Δg| < 0.10
    """
    import json
    from pathlib import Path
    from datetime import datetime

    PI = np.pi
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    OMEGA_STAR_VALS = [0.5, 1.0, 1.5, 2.3, PI]
    d = 9          # número de features (como BCW)
    N = 5000       # amostras sintéticas
    SEEDS = [0, 1] if DEBUG else [0, 1, 2]
    INITS = [PI/2] if DEBUG else [PI/2, 1.0, 3.5]
    STEPS = 2000   if DEBUG else 5000
    LR    = 0.02
    G_TOL = 0.10   # tolerância |g_final - g_esp|
    EPS_CONV = 0.01  # erro < 1% = convergência

    print(f"\n{'='*65}")
    print(f"  EXPERIMENTO P3 — Casamento espectral com dado sintético puro")
    print(f"  X ~ N(0,1)^d, Y = sign(Σᵢ sin(ω*·xᵢ) + ε), d={d}")
    print(f"  Predições pré-registradas ANTES de rodar:")
    print(f"    P3a: g_i → ω*/π em ≥{len(SEEDS)*len(INITS)//2}/{len(SEEDS)*len(INITS)} seeds")
    print(f"    P3b: encoding fixo (g=1) tem ε > 5%")
    print(f"    P3c: encoding treinável tem ε < 1%")
    print(f"    P3d: |g_convergido - ω*/π| < {G_TOL}")
    print(f"{'='*65}")

    def adam_fit_single(x, y, om0, steps, lr, seed):
        """Adam sobre c + a·cos(ωx) + b·sin(ωx)."""
        rng = np.random.default_rng(seed)
        p = np.array([rng.normal(0,0.1), rng.normal(0,0.1), 0.0, float(om0)])
        m = np.zeros(4); v = np.zeros(4)
        for t in range(1, steps+1):
            a, b, cc, o = p
            cs, sn = np.cos(o*x), np.sin(o*x)
            e = cc + a*cs + b*sn - y
            g = np.array([np.mean(2*e*cs), np.mean(2*e*sn), np.mean(2*e),
                          np.mean(2*e*(-a*x*sn + b*x*cs))])
            m = 0.9*m + 0.1*g
            v = 0.999*v + 0.001*g*g
            p = p - lr*(m/(1-0.9**t)) / (np.sqrt(v/(1-0.999**t)) + 1e-8)
        a, b, cc, o = p
        resid = np.mean((cc+a*np.cos(o*x)+b*np.sin(o*x)-y)**2)
        frac  = resid / max(np.mean(y**2), 1e-12)
        return float(o/PI), float(frac)  # retorna g=ω/π e erro

    def eps_fixed(x, y, g_fixed):
        """Erro de encoding fixo: regressão com ω=π·g fixo."""
        omega = PI * g_fixed
        X_mat = np.column_stack([np.cos(omega*x), np.sin(omega*x), np.ones_like(x)])
        coef, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
        pred = X_mat @ coef
        return float(np.mean((pred-y)**2) / max(np.mean(y**2), 1e-12))

    all_results = {}

    for omega_star in OMEGA_STAR_VALS:
        g_esp = omega_star / PI
        label = f"ω*={omega_star:.3f} (g_esp={g_esp:.4f})"
        is_ctrl = abs(np.sin(omega_star)) < 0.05

        print(f"\n  --- {label}{' [CONTROLE NEGATIVO]' if is_ctrl else ''} ---")

        # Gerar dado sintético
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (N, d))
        # Alvo: sinal de soma de senos + ruído pequeno
        signal = np.sum(np.sin(omega_star * X), axis=1)
        noise  = rng.normal(0, 0.1 * np.std(signal), N)
        y_cont = signal + noise
        # Usar primeira feature para o experimento 1D (mais limpo)
        x1 = X[:, 0]
        y1 = np.sin(omega_star * x1)  # alvo puro 1D

        # Encoding fixo g=1
        eps_fix_g1   = eps_fixed(x1, y1, 1.0)
        eps_fix_gesp = eps_fixed(x1, y1, g_esp)  # "oráculo": g correto fixo

        print(f"    Encoding fixo g=1:     ε = {100*eps_fix_g1:.2f}%")
        print(f"    Encoding fixo g=g_esp: ε = {100*eps_fix_gesp:.2f}%  (oráculo)")

        # Encoding treinável
        g_list   = []
        eps_list = []
        n_conv   = 0
        n_total  = len(SEEDS) * len(INITS)

        print(f"    {'init':>6} {'seed':>5} {'g_final':>9} {'Δg':>7} {'ε':>8} {'conv?':>6}")
        print(f"    {'-'*45}")

        for init in INITS:
            for seed in SEEDS:
                g_fin, eps = adam_fit_single(
                    x1, y1,
                    init*PI if init < 2 else init,
                    STEPS, LR, seed
                )
                delta_g  = abs(g_fin - g_esp)
                converged = delta_g < G_TOL and eps < EPS_CONV
                if converged:
                    n_conv += 1
                g_list.append(g_fin)
                eps_list.append(eps)
                print(f"    {init:>6.3f} {seed:>5} {g_fin:>9.4f} "
                      f"{delta_g:>7.4f} {100*eps:>7.2f}% {'✓' if converged else '✗':>6}")

        g_conv   = [g for g, e in zip(g_list, eps_list)
                    if abs(g - g_esp) < G_TOL and e < EPS_CONV]
        g_mean   = float(np.mean(g_conv)) if g_conv else float('nan')
        eps_best = float(np.min(eps_list))

        # Verificar predições
        p3a = n_conv >= n_total // 2
        p3b = eps_fix_g1 > 0.05 and not is_ctrl
        p3c = eps_best < EPS_CONV
        p3d = abs(g_mean - g_esp) < G_TOL if g_conv else False

        print(f"    Resumo: n_conv={n_conv}/{n_total}, "
              f"g_mean={g_mean:.4f}, eps_best={100*eps_best:.3f}%")
        for pname, ok, val in [
            ("P3a (conv ≥50%)",      p3a, f"{n_conv}/{n_total}"),
            ("P3b (fixo g=1 > 5%)",  p3b, f"{100*eps_fix_g1:.1f}%"),
            ("P3c (trein < 1%)",     p3c, f"{100*eps_best:.2f}%"),
            ("P3d (|Δg| < 0.10)",    p3d, f"|{g_mean:.4f}-{g_esp:.4f}|={abs(g_mean-g_esp):.4f}" if g_conv else "N/A"),
        ]:
            if is_ctrl and pname in ("P3b (fixo g=1 > 5%)", "P3d (|Δg| < 0.10)"):
                print(f"    {pname}: N/A (controle negativo)")
            else:
                icon = "✓" if ok else "✗"
                print(f"    {pname}: {icon} [{val}]")

        all_results[f"w{omega_star:.4f}"] = {
            "omega_star":   float(omega_star),
            "g_esp":        float(g_esp),
            "is_ctrl":      bool(is_ctrl),
            "eps_fix_g1":   float(eps_fix_g1),
            "eps_fix_gesp": float(eps_fix_gesp),
            "eps_best":     float(eps_best),
            "g_mean_conv":  float(g_mean) if g_conv else None,
            "n_conv":       int(n_conv),
            "n_total":      int(n_total),
            "P3a": bool(p3a), "P3b": bool(p3b),
            "P3c": bool(p3c), "P3d": bool(p3d),
        }

    # Resumo final
    print(f"\n{'='*65}")
    print("RESUMO P3 — Verificação de casamento espectral (sintético puro)")
    print(f"{'='*65}")
    for key, pname in [("P3a","conv ≥50%"), ("P3b","fixo>5%"),
                        ("P3c","trein<1%"), ("P3d","|Δg|<0.10")]:
        vals = [(r["omega_star"], r[key]) for r in all_results.values()
                if key in r and not r["is_ctrl"]]
        n_ok = sum(1 for _, v in vals if v)
        print(f"  {key} ({pname}): {n_ok}/{len(vals)} ω* não-controle "
              f"{'✓' if n_ok==len(vals) else '⚠️'}")

    # Salva JSON
    out_json = out_dir / "p3_results.json"
    out_json.write_text(__import__('json').dumps(all_results, indent=2))
    print(f"\n[OK] Resultados: {out_json}")


# ══════════════════════════════════════════════════════════════════════════════
# MODO 4 — SWEEP COM SCALER MISTO (verificação de P3)
# ══════════════════════════════════════════════════════════════════════════════

def main_sweep_mixed(DEBUG: bool = False, out_dir: str = "sweep_mixed_out") -> None:
    """
    Repete a varredura de ω* com scaler="mixed":
      - Features discriminativas: MinMaxScaler[-1,1] → ω_efetivo = ω* exato
      - Features de ruído: StandardScaler (z-score)

    HIPÓTESE: com scaler misto, P3 deve verificar para todos os ω*:
      α_disc ≈ ω*/π (sem distorção do z-score sobre U[-1,1])

    PREDIÇÕES PRÉ-REGISTRADAS:
      P3_mixed: α_disc ≈ ω*/π ± 0.15 para todos os ω* não-controle
      P3_ctrl:  α_disc ≈ g_esp ± 0.15 para controles (ω*=π, 2π)
      P2_mixed: gap menor nos controles (S0 já tem frequência certa)

    Diagnóstico:
      Com scaler "standard", U[-1,1] após z-score tem std≈0.577
      → frequência efetiva = ω* × 0.577 ≠ ω*
      → α_disc converge para ω*×0.577/π, não ω*/π
      → com scaler "mixed", ω_efetivo = ω* exato → α_disc ≈ ω*/π
    """
    print(f"\n{'='*68}")
    print("  SWEEP MISTO — Verificação de P3 com ω_efetivo = ω* exato")
    print("  scaler='mixed': disc→MinMax[-1,1], ruído→z-score")
    print(f"  PREDIÇÃO: α_disc ≈ ω*/π para todos os ω*")
    print(f"{'='*68}\n")

    STD_U = 1.0 / np.sqrt(3)  # std de U[-1,1]
    print("  PREDIÇÕES PRÉ-REGISTRADAS:")
    for omega, label, is_ctrl in OMEGA_SWEEP:
        g_esp       = omega / np.pi
        g_std_corr  = omega * STD_U / np.pi  # predição com z-score
        print(f"    {label}: ω*={omega:.4f}, g_esp={g_esp:.4f}")
        print(f"      com z-score: α_disc_esp={g_std_corr:.4f}  "
              f"→ com mixed: α_disc_esp={g_esp:.4f}")
    print()

    if DEBUG:
        cfg0   = ConfigDebug()
        SEEDS  = [0]
    else:
        cfg0   = Config()
        SEEDS  = [0, 1, 2, 3, 4]

    root_out = Path(out_dir)
    root_out.mkdir(parents=True, exist_ok=True)

    QUBITS_LIST    = [4, 6]
    PERCENT_SEARCH = int(cfg0.percent_search)
    PERCENT_EVAL   = int(cfg0.percent_eval)

    cfg_s1 = apply_overrides(cfg0, {
        **_BASE,
        "enc_alpha_init": 0.5,
        "freeze_enc_params": False,
        "thr_mode": "soft",
        "thr_policy": "youden",
    })
    cfg_s0 = apply_overrides(cfg0, {
        **_BASE,
        "enc_alpha_init": 1.0,
        "freeze_enc_params": True,
        "thr_mode": "hard",
        "thr_policy": "youden",
    })

    sweep_results = []

    for omega_star, label, is_ctrl in OMEGA_SWEEP:
        g_esp = omega_star / np.pi
        print(f"\n{'─'*68}")
        print(f"  ω* = {omega_star:.4f}  (g_esp = {g_esp:.4f})  "
              f"{'[CONTROLE]' if is_ctrl else ''}")
        print(f"{'─'*68}")

        for mode_name, freeze, alpha_init, cfg_base in [
            ("S0_fixo",     True,  1.0, cfg_s0),
            ("S1_trainavel", False, 0.5, cfg_s1),
        ]:
            sc_dir = root_out / f"{label}_{mode_name}"
            sc_dir.mkdir(parents=True, exist_ok=True)

            N_JOBS = min(len(SEEDS)*len(QUBITS_LIST), multiprocessing.cpu_count())
            print(f"  [{mode_name}] n_jobs={N_JOBS}")

            # Monkey-patch _run_one_seed_omega para usar scaler="mixed"
            def _run_mixed(seed, nq, omega_star=omega_star, label=label,
                           freeze=freeze, alpha_init=alpha_init,
                           cfg_base=cfg_base, sc_dir=sc_dir):
                from copy import deepcopy as _dc
                import sys as _sys
                _sys.path.insert(0, str(Path(__file__).parent / "refactor_project"))
                from refactor_project.util.util import set_seeds as _ss
                _ss(seed)
                DEVICE = "cpu"
                nq_dir = sc_dir / f"nq{nq}" / f"seed{seed}"
                nq_dir.mkdir(parents=True, exist_ok=True)
                nq_logger = Logger(nq_dir / "logs")

                # ← ÚNICA DIFERENÇA: scaler_type="mixed"
                X_full, Y_full, ds_info = make_causal_dataset_omega(
                    seed=seed, omega_star=omega_star, scaler_type="mixed")

                from refactor_project.data.util import (
                    _make_search_splits_from_train_all,
                    nested_cv_eval_fixed_arch, split_holdout)
                from refactor_project.environments.states_encode.state_encoder import (
                    sanitize_architecture)
                from refactor_project.model.arch_search import run_arch_search_end2end
                from refactor_project.model.arch_train import train_final_model_end2end
                from refactor_project.model.math.cost import measure_cost_from_arch
                from refactor_project.model.util.util import make_cfg_for_qubits
                import torch

                tr_idx, ho_idx = split_holdout(
                    X_full, Y_full, frac=float(cfg_base.holdout_frac), seed=seed)
                X_tr_all, Y_tr_all = X_full[tr_idx], Y_full[tr_idx]
                X_ho, Y_ho         = X_full[ho_idx], Y_full[ho_idx]

                (XtrS, YtrS), (XvaS, YvaS) = _make_search_splits_from_train_all(
                    X_tr_all, Y_tr_all,
                    percent_search=int(PERCENT_SEARCH), seed=int(seed),
                    val_frac=float(getattr(cfg_base, "val_frac_search", 0.40)))
                in_dim = int(XtrS.shape[1])

                cfg_nq = make_cfg_for_qubits(cfg_base, int(nq),
                                             n_train=len(XtrS), in_dim=in_dim)
                cfg_nq.use_patch_bank              = False
                cfg_nq.feature_bank_update         = "none"
                cfg_nq.feature_bank_size           = in_dim
                cfg_nq.feature_bank_min_size       = in_dim
                cfg_nq.feature_bank_schedule       = (in_dim,)
                cfg_nq.feature_bank_decay_enabled  = False
                cfg_nq.start_qubits = int(nq)
                cfg_nq.min_qubits   = max(4, int(nq)-2)
                cfg_nq.max_qubits   = min(10, int(nq)+2)
                cfg_nq.enc_alpha_init   = alpha_init
                cfg_nq.freeze_enc_params = freeze
                for attr in ["feature_bank_size","n_features","in_dim",
                             "d_in","input_dim","n_inputs"]:
                    if hasattr(cfg_nq, attr):
                        setattr(cfg_nq, attr, in_dim)

                arch_mat, best_nq, best_proxy = run_arch_search_end2end(
                    XtrS, YtrS, XvaS, YvaS,
                    cfg=cfg_nq, logger=nq_logger, seed=seed, device=DEVICE)
                arch_mat = sanitize_architecture(arch_mat, int(best_nq))

                nested = nested_cv_eval_fixed_arch(
                    arch_mat, X_tr_all, Y_tr_all, cfg=cfg_nq,
                    n_qubits=int(best_nq), logger=nq_logger,
                    seed=seed, device=DEVICE)

                auc_ho, sens_ho, thr_ho, acc_ho, f1_ho = train_final_model_end2end(
                    arch_mat, int(best_nq), X_tr_all, Y_tr_all,
                    X_ho, Y_ho, cfg_nq, nq_logger,
                    device=DEVICE, noise=False)

                _alpha_final = None
                try:
                    pt = nq_dir / "logs" / "enc_params_final.pt"
                    if pt.exists():
                        enc = torch.load(str(pt), map_location="cpu",
                                         weights_only=False)
                        a = enc.get("alpha", None)
                        if a is not None:
                            _alpha_final = np.asarray(a).flatten().tolist()
                except Exception:
                    pass

                X_ref    = X_tr_all[:max(64, int(cfg_nq.cost_measure_samples))]
                cost_obj = measure_cost_from_arch(
                    arch_mat, int(best_nq), cfg_nq, X_ref, seed=seed)
                perf     = 0.5*(nested["auc_mean"] + nested["sens_mean"])

                return {
                    "seed": int(seed), "nq": int(nq), "best_nq": int(best_nq),
                    "omega_star": float(omega_star), "g_esperado": float(g_esp),
                    "label": label, "mode": mode_name, "freeze": freeze,
                    "is_controle": bool(is_ctrl), "scaler_type": "mixed",
                    "nested_cv": nested,
                    "holdout": {"auc": float(auc_ho), "acc": float(acc_ho),
                                "f1": float(f1_ho)},
                    "perf": float(perf),
                    "enc_params": {"alpha": _alpha_final,
                                   "feature_names": FEATURE_NAMES},
                    "dataset_info": ds_info,
                }

            raw = Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(
                delayed(_run_mixed)(seed=seed, nq=nq)
                for seed in SEEDS for nq in QUBITS_LIST
            )

            by_seed = defaultdict(dict)
            for res in raw:
                by_seed[res["seed"]][str(res["nq"])] = res

            aucs_ho       = []
            alpha_disc_s  = []
            for seed in SEEDS:
                best = max(by_seed[seed].values(),
                           key=lambda x: x["perf"], default=None)
                if best is None:
                    continue
                aucs_ho.append(best["holdout"]["auc"])
                a = best["enc_params"]["alpha"]
                if a is not None:
                    arr = np.asarray(a)
                    d1, d2 = DISC_IDX
                    alpha_disc_s.append(float(arr[[d1, d2]].mean()))

            from refactor_project.model.math.ci import mean_ci_bootstrap
            auc_mean = auc_lo = auc_hi = float("nan")
            if len(aucs_ho) >= 2:
                auc_mean, auc_lo, auc_hi = mean_ci_bootstrap(
                    aucs_ho, B=int(cfg0.bootstrap_B),
                    alpha=float(cfg0.ci_alpha), seed=0)

            alpha_disc_mean = float(np.mean(alpha_disc_s)) if alpha_disc_s else None
            print(f"    AUC={auc_mean:.4f} [{auc_lo:.4f};{auc_hi:.4f}]  "
                  f"α_disc={f'{alpha_disc_mean:.4f}' if alpha_disc_mean else 'N/A'}  "
                  f"g_esp={g_esp:.4f}")

            sweep_results.append({
                "omega_star":       float(omega_star),
                "g_esperado":       float(g_esp),
                "label":            label,
                "mode":             mode_name,
                "is_controle":      bool(is_ctrl),
                "scaler_type":      "mixed",
                "auc_mean":         float(auc_mean),
                "auc_std":          float(np.std(aucs_ho)) if aucs_ho else float("nan"),
                "auc_per_seed":     [float(a) for a in aucs_ho],
                "alpha_disc_mean":  alpha_disc_mean,
                "n_seeds_ok":       len(aucs_ho),
            })

    # ── Verificar P3_mixed ────────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print("  VEREDICTO P3 — scaler='mixed' (ω_efetivo = ω* exato)")
    print(f"{'='*68}")
    tol = 0.15
    s1_res = [r for r in sweep_results
              if r["mode"] == "S1_trainavel" and r["alpha_disc_mean"] is not None]
    n_ok = 0
    for r in s1_res:
        delta = abs(r["alpha_disc_mean"] - r["g_esperado"])
        ok    = delta < tol
        if ok: n_ok += 1
        tag   = "[ctrl]" if r["is_controle"] else ""
        icon  = "✓" if ok else "✗"
        print(f"  {icon} ω*={r['omega_star']:.4f}: "
              f"α_disc={r['alpha_disc_mean']:.4f}, "
              f"g_esp={r['g_esperado']:.4f}, |Δ|={delta:.4f} {tag}")

    if n_ok == len(s1_res):
        print(f"\n  ✓ P3_mixed VERIFICADA ({n_ok}/{len(s1_res)})")
        print("    O z-score sobre U[-1,1] era a causa do desvio.")
        print("    Com ω_efetivo=ω* exato, α_disc≈ω*/π em todos os casos.")
    else:
        print(f"\n  ✗ P3_mixed NÃO VERIFICADA ({n_ok}/{len(s1_res)})")
        print("    O desvio persiste mesmo com ω_efetivo=ω* — mecanismo distinto.")

    # Salvar
    out_json = root_out / "results_sweep_mixed.json"
    out_json.write_text(json.dumps({
        "scaler_type": "mixed",
        "diagnostico": (
            "Features discriminativas U[-1,1] com MinMaxScaler[-1,1] "
            "(omega_efetivo=omega_star). Ruido gaussiano com z-score."),
        "resultados": sweep_results,
        "p3_n_ok": n_ok,
        "p3_total": len(s1_res),
        "p3_verified": n_ok == len(s1_res),
    }, indent=2))
    print(f"\n[OK] {out_json}")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Controle de escala S0 + varredura ω*\n"
            "  Modo padrão: controle de escala (6 variantes de α)\n"
            "  --sweep: varredura de ω* com predições pré-registradas"
        )
    )
    parser.add_argument("--debug",   action="store_true",
                        help="Modo debug: 1 seed, episódios mínimos")
    parser.add_argument("--out-dir", type=str, default="scale_control_out",
                        help="Diretório de saída")
    parser.add_argument("--sweep",   action="store_true",
                        help="Roda varredura de ω* em vez do controle de escala")
    parser.add_argument("--all",     action="store_true",
                        help="Roda controle de escala E varredura de ω* em sequência")
    parser.add_argument("--sweep-out-dir", type=str, default="sweep_omega_out_1",
                        help="Diretório de saída da varredura (default: sweep_omega_out)")
    parser.add_argument("--p3",      action="store_true",
                        help="Verifica P3 com dado sintético puro (ω* conhecido)")
    parser.add_argument("--p3-out-dir", type=str, default="p3_synthetic_out",
                        help="Diretório de saída do experimento P3")
    parser.add_argument("--sweep-mixed", action="store_true",
                        help="Sweep com scaler misto (disc=MinMax, ruído=z-score)")
    parser.add_argument("--sweep-mixed-out-dir", type=str, default="sweep_mixed_out_1",
                        help="Diretório de saída do sweep misto")
    args = parser.parse_args()

    if args.all:
        print("\n" + "=" * 68)
        print("  MODO --all: controle de escala + varredura ω* em sequência")
        print("=" * 68)
        main(DEBUG=args.debug, out_dir=args.out_dir)
        print("\n" + "=" * 68)
        print("  CONTROLE DE ESCALA CONCLUÍDO — iniciando varredura ω*")
        print("=" * 68 + "\n")
        main_sweep(DEBUG=args.debug, out_dir=args.sweep_out_dir)
    elif args.sweep:
        main_sweep(DEBUG=args.debug, out_dir=args.sweep_out_dir)
    elif args.p3:
        main_p3(DEBUG=args.debug, out_dir=args.p3_out_dir)
    elif args.sweep_mixed:
        main_sweep_mixed(DEBUG=args.debug, out_dir=args.sweep_mixed_out_dir)
    else:
        main(DEBUG=args.debug, out_dir=args.out_dir)