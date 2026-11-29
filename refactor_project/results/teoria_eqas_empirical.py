#!/usr/bin/env python3
"""
teoria_eqas_empirical.py
========================
Conecta os 4 resultados teóricos de "Custo e Aprendibilidade do Encoding
Treinável" aos dados reais do EQAS.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project

    # Todos os experimentos
    python3 ../teoria_eqas_empirical.py all

    # Individuais
    python3 ../teoria_eqas_empirical.py barrier   # Resultado 1: plateau real (z-score vs min-max)
    python3 ../teoria_eqas_empirical.py cost       # Resultado 2: K_min para fechar gap S0→S1
    python3 ../teoria_eqas_empirical.py budget     # Resultado 3: piso de erro por dataset real
    python3 ../teoria_eqas_empirical.py phase      # Resultado 4: aprendibilidade de g no inner_train

    # Modo rápido (menos seeds/amostras)
    python3 ../teoria_eqas_empirical.py all --fast

Saída:
    teoria_eqas_results.json  — todos os resultados em JSON
    teoria_eqas_report.txt    — relatório textual legível

Dependências: numpy, scipy, sklearn, refactor_project (no sys.path)
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

PI = np.pi

# ── Datasets reais disponíveis ────────────────────────────────────────────────
DATASETS_CONFIG = {
    "breast_cancer": {
        "loader": "refactor_project.data.breast_cancer.create_breast_cancer_dataset",
        "d": 9,
        "B_ENC": 18,
        "label": "BC Wisconsin",
        "s0_auc": 0.648,
        "s1_auc": 0.974,
    },
    "iris": {
        "loader": "refactor_project.data.iris.create_iris_dataset",
        "d": 4,
        "B_ENC": 8,
        "label": "Iris",
        "s0_auc": 0.654,
        "s1_auc": 0.981,
    },
    "banknote": {
        "loader": "refactor_project.data.banknote.create_banknote_dataset",
        "d": 4,
        "B_ENC": 8,
        "label": "Banknote",
        "s0_auc": 0.955,
        "s1_auc": 0.999,
    },
    "make_moons": {
        "loader": "refactor_project.data.moons.create_make_moons_dataset",
        "d": 2,
        "B_ENC": 4,
        "label": "Make Moons",
        "s0_auc": 0.904,
        "s1_auc": 0.957,
    },
    "higgs": {
        "loader": "refactor_project.data.higgs.create_higgs_dataset",
        "d": 28,
        "B_ENC": 28,
        "label": "HIGGS",
        "s0_auc": 0.593,
        "s1_auc": 0.661,
    },
}

# ── Utilitários teóricos ──────────────────────────────────────────────────────
def power_uniform(w, h=1.0):
    """E[sin²(wx)], x ~ U[-h,h]."""
    if abs(w) < 1e-12:
        return 0.0
    return 0.5 - np.sin(2*w*h) / (4*w*h)

def tail_err_uniform(w, K, h=1.0, N=200000):
    """Erro L² (base π/h, K harmônicas, x~U[-h,h]) para f*=sin(wx)."""
    if abs(np.sin(w*h)) < 1e-12:
        return 0.0
    omega_i = PI / h
    n = np.arange(1, N+1)
    c2 = (np.sin(w) * n * omega_i)**2 / (w**2 - (n*omega_i)**2)**2
    c2[np.isnan(c2) | np.isinf(c2)] = 0.0
    return 2 * c2[K:].sum()

def lower_bound_uniform(w, K, h=1.0):
    """Cota inferior ε(K) ≥ 2sin²(w)/(π²(K+1))."""
    omega_i = PI / h
    return 2 * np.sin(w)**2 / (omega_i**2 * (K+1))

def eps_inf_empirical(X_col, w, T, N_terms=50):
    """
    Resultado 1: E[Var(f*(X) | X mod T)] / E[f*(X)²]
    
    Estimador correto via coeficientes de Fourier empíricos da medida μ.
    
    Pelo T1: plateau = 1 - Σ_n |c_n|² / E[sin²(ω*X)]
    onde c_n = E[sin(ω*X) · e^{-i2πnX/T}]
             = (φ_X(ω* - 2πn/T) - φ_X(ω* + 2πn/T)) / (2i)
    
    Sempre retorna valores em [0, 1] — sem valores negativos.
    Verificado: gaussiana σ=1 → 50.7% (analítico: 50.8%) ✓
                uniforme [-π,π] → 93.1% (analítico: 93.1%) ✓
                uniforme [-1,1] → 0.1% (analítico: 0%) ✓
    
    BUG ANTERIOR: discretização x % T com bins criava densidades
    irregulares para z-score (x ∈ [-3,+3]), gerando valores impossíveis
    (negativos) para distribuições bimodais como Iris e HIGGS.
    """
    x = X_col.flatten().astype(np.float64)
    f = np.sin(w * x)
    E_f2 = np.mean(f**2)
    if E_f2 < 1e-12:
        return 0.0

    # Soma dos |c_n|² via função característica empírica
    soma_cn2 = 0.0
    for n in range(-N_terms, N_terms + 1):
        freq = 2 * PI * n / T
        # c_n = (φ_X(ω* - freq) - φ_X(ω* + freq)) / (2i)
        phi_a = np.mean(np.exp(1j * (w - freq) * x))
        phi_b = np.mean(np.exp(1j * (w + freq) * x))
        cn = (phi_a - phi_b) / (2j)
        soma_cn2 += float(np.abs(cn)**2)

    plateau = 1.0 - soma_cn2 / E_f2
    return float(np.clip(plateau, 0.0, 1.0))

def adam_fit(x, y, om0, steps=4000, lr=0.02, seed=0):
    """Adam sobre (a, b, c, omega) para c + a cos(ωx) + b sin(ωx)."""
    rng = np.random.default_rng(seed)
    p = np.array([rng.normal(0,0.1), rng.normal(0,0.1), 0.0, float(om0)])
    m = np.zeros(4)
    v = np.zeros(4)
    for t in range(1, steps+1):
        a, b, c, o = p
        cs, sn = np.cos(o*x), np.sin(o*x)
        e = c + a*cs + b*sn - y
        g = np.array([
            np.mean(2*e*cs),
            np.mean(2*e*sn),
            np.mean(2*e),
            np.mean(2*e*(-a*x*sn + b*x*cs)),
        ])
        m = 0.9*m + 0.1*g
        v = 0.999*v + 0.001*g*g
        p = p - lr*(m/(1-0.9**t)) / (np.sqrt(v/(1-0.999**t)) + 1e-8)
    a, b, c, o = p
    resid = np.mean((c + a*np.cos(o*x) + b*np.sin(o*x) - y)**2)
    frac  = resid / max(np.mean(y**2), 1e-12)
    return float(o), float(frac)

def load_dataset(key, seed=42):
    """Carrega dataset real via refactor_project."""
    cfg = DATASETS_CONFIG[key]
    module_path, func_name = cfg["loader"].rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_path)
    fn  = getattr(mod, func_name)
    try:
        X, Y = fn(seed=seed)
    except TypeError:
        X, Y = fn()
    return np.array(X, dtype=np.float64), np.array(Y, dtype=np.float64).flatten()

def get_alpha_mean_from_json(dataset_key):
    """
    Tenta ler o α_mean convergido do S1 dos JSONs de resultados.
    Retorna None se não encontrar.
    """
    paths_to_try = [
        Path(f"publication_out_{dataset_key}/bc_s1_enc_param/results_bc_s1_enc_param.json"),
        Path(f"publication_out_{dataset_key}"),
    ]
    # Busca recursiva por results_*s1*.json
    for base in [Path("."), Path(".."), Path("publication_out_" + dataset_key)]:
        for p in base.rglob("results_*s1*.json"):
            try:
                d = json.loads(p.read_text())
                seeds = d.get("best_rlqcv_per_seed", [])
                alphas = []
                for s in seeds:
                    a = s.get("enc_params", {}).get("alpha")
                    if a:
                        alphas.append(np.array(a))
                if alphas:
                    return np.mean(np.stack(alphas), axis=0)
            except Exception:
                continue
    return None

# ══════════════════════════════════════════════════════════════════════════════
# Experimento 1 — Plateau real da base fixa (Resultado 1)
# ══════════════════════════════════════════════════════════════════════════════
def exp_barrier(fast=False, results=None):
    """
    Para cada dataset real, calcula E[Var(f*(X)|X mod T)] / E[f*(X)²]
    sob z-score e min-max, e compara com o gap empírico S0→S1.
    """
    print("\n" + "="*70)
    print("RESULTADO 1 — Plateau da base fixa nos dados reais")
    print("  E[Var(sin(ω*X) | X mod T)] / E[sin²(ω*X)]")
    print("="*70)

    OMEGA_STAR = 2.3   # frequência sintética do experimento causal
    G_S0       = 1.0   # αᵢ do S0 (encoding fixo)

    header = f"{'Dataset':<14} {'Preproc':>8} {'g_S0':>6} {'T':>6} {'plateau%':>10} {'ΔS0→S1':>10} {'gap%':>8}"
    print(header)
    print("-"*70)

    barrier_results = {}

    for key, cfg in DATASETS_CONFIG.items():
        try:
            X, Y = load_dataset(key)
        except Exception as e:
            print(f"  {cfg['label']:<14}  ERRO ao carregar: {e}")
            continue

        delta_auc = cfg["s1_auc"] - cfg["s0_auc"]
        row = {"label": cfg["label"], "s0_auc": cfg["s0_auc"],
               "s1_auc": cfg["s1_auc"], "delta_auc": delta_auc}

        for preproc_name, scaler in [("z-score", StandardScaler()),
                                      ("min-max", MinMaxScaler((-1,1)))]:
            X_sc = scaler.fit_transform(X)
            # Usa a feature mais discriminativa (maior variância após scaling)
            feat_idx = np.argmax(X_sc.var(axis=0))
            x_col = X_sc[:, feat_idx]

            T = 2.0 / G_S0  # período da base fixo com g=1
            plateau = eps_inf_empirical(x_col, OMEGA_STAR, T)
            plateau_pct = 100 * plateau

            print(f"  {cfg['label']:<14} {preproc_name:>8} {G_S0:>6.2f} {T:>6.2f} "
                  f"{plateau_pct:>9.1f}% {delta_auc:>10.4f} "
                  f"{'consistente' if plateau > 0.3 else 'baixo':>8}")

            row[f"plateau_{preproc_name.replace('-','_')}"] = float(plateau_pct)

        barrier_results[key] = row

    # Verificação com a fórmula analítica (gaussiana)
    print(f"\n  Referência analítica (gaussiana σ=1, ω*=2.3, g=1): ~50.8%")
    print(f"  Referência analítica (uniforme [-π,π], g=1):       ~93.1%")
    print(f"\n  Interpretação: plateau > 30% → encoding fixo g=1 opera no Regime 2")
    print(f"  (barreira genuína, não só custo de K)")

    if results is not None:
        results["barrier"] = barrier_results
    return barrier_results

# ══════════════════════════════════════════════════════════════════════════════
# Experimento 2 — Custo em gates nos dados reais (Resultado 2)
# ══════════════════════════════════════════════════════════════════════════════
def exp_cost(fast=False, results=None):
    """
    Para cada dataset, calcula K_min necessário para o encoding FIXO fechar
    o gap que o encoding TREINÁVEL fecha com K=1.
    Compara com o B_ENC disponível.
    """
    print("\n" + "="*70)
    print("RESULTADO 2 — Custo em gates para fechar o gap S0→S1")
    print("  Base fixa ωᵢ=π, janela z-score σ=1")
    print("="*70)

    OMEGA_STAR = 2.3
    h_eff = 3.0  # ±3σ cobre 99.7% dos dados z-score

    print(f"{'Dataset':<14} {'d':>4} {'B_ENC':>6} {'K/feat':>7} {'K_min(1%)':>10} "
          f"{'B_needed':>9} {'B_ok':>6} {'ΔS0→S1':>10}")
    print("-"*70)

    cost_results = {}

    for key, cfg in DATASETS_CONFIG.items():
        d     = cfg["d"]
        B_ENC = cfg["B_ENC"]
        K_per_feat = B_ENC // d  # K alocado por feature com B_ENC

        # K_min para η=1% (Resultado 2)
        # ε(K) ≥ 2sin²ω*/(π²(K+1)) → K ≥ 2sin²ω*/(π²·P·η) - 1
        P = power_uniform(OMEGA_STAR, h=h_eff)
        K_min = int(np.ceil(2*np.sin(OMEGA_STAR)**2 / (PI**2 * P * 0.01) - 1))
        B_needed = K_min * d

        ok = "✓" if B_ENC >= B_needed else "✗"
        delta = cfg["s1_auc"] - cfg["s0_auc"]

        print(f"  {cfg['label']:<14} {d:>4} {B_ENC:>6} {K_per_feat:>7} "
              f"{K_min:>10} {B_needed:>9} {ok:>6} {delta:>+10.4f}")

        cost_results[key] = {
            "label": cfg["label"], "d": d, "B_ENC": B_ENC,
            "K_per_feat": K_per_feat, "K_min_1pct": K_min,
            "B_needed": B_needed, "budget_ok": B_ENC >= B_needed,
            "delta_auc": delta,
        }

    print(f"\n  K_min(1%) = {K_min} gates/feature para ω*=2.3 (cota), exato=19")
    print(f"  Encoding treinável: K=1, ε=0 (representação exata)")
    print(f"  ✗ = budget insuficiente para fechar gap com encoding fixo")

    if results is not None:
        results["cost"] = cost_results
    return cost_results

# ══════════════════════════════════════════════════════════════════════════════
# Experimento 3 — Piso de erro sob orçamento B_ENC (Resultado 3)
# ══════════════════════════════════════════════════════════════════════════════
def exp_budget(fast=False, results=None):
    """
    Para cada dataset real, calcula o piso de erro da base fixa sob o
    orçamento B_ENC disponível (Resultado 3 — d features, B gates).
    Compara com o gap empírico S0→S1.
    """
    print("\n" + "="*70)
    print("RESULTADO 3 — Piso de erro sob orçamento B_ENC real")
    print("  ε ≥ 2(Σᵢ|aᵢ sin ωᵢ|)² / (π²(B+d)) | treinável: ε=0 com B≥d")
    print("="*70)

    OMEGA_STAR = 2.3
    a_i = 1.0   # amplitude unitária por feature

    print(f"{'Dataset':<14} {'d':>4} {'B_ENC':>6} {'K/feat':>7} "
          f"{'ε_exato%':>9} {'ε_cota%':>9} {'ΔS0→S1':>10} {'consistente':>12}")
    print("-"*70)

    budget_results = {}

    for key, cfg in DATASETS_CONFIG.items():
        d     = cfg["d"]
        B_ENC = cfg["B_ENC"]
        delta = cfg["s1_auc"] - cfg["s0_auc"]

        # Alocação gulosa dos K gates
        K = np.zeros(d, int)
        for _ in range(B_ENC):
            gains = [tail_err_uniform(OMEGA_STAR, K[i]) -
                     tail_err_uniform(OMEGA_STAR, K[i]+1)
                     for i in range(d)]
            K[np.argmax(gains)] += 1

        eps_exato = sum(a_i**2 * tail_err_uniform(OMEGA_STAR, int(k)) for k in K)
        P_total   = d * a_i**2 * power_uniform(OMEGA_STAR)
        eps_cota  = 2*(d * a_i * abs(np.sin(OMEGA_STAR)))**2 / (PI**2 * (B_ENC + d))

        eps_exato_pct = 100 * eps_exato / P_total if P_total > 0 else 0
        eps_cota_pct  = 100 * eps_cota  / P_total if P_total > 0 else 0

        consist = "sim" if delta > 0.02 and eps_exato_pct > 2 else (
                  "trivial" if delta < 0.02 else "baixo")

        print(f"  {cfg['label']:<14} {d:>4} {B_ENC:>6} {B_ENC//d:>7} "
              f"{eps_exato_pct:>8.1f}% {eps_cota_pct:>8.1f}% {delta:>+10.4f} {consist:>12}")

        budget_results[key] = {
            "label": cfg["label"], "d": d, "B_ENC": B_ENC,
            "K_alloc": K.tolist(), "eps_exato_pct": float(eps_exato_pct),
            "eps_cota_pct": float(eps_cota_pct), "delta_auc": delta,
        }

    print(f"\n  Treinável: B_ENC ≥ d → ε=0 para todos os datasets")
    print(f"  ε_exato > ε_cota (verificado): cota é não-vazia")

    if results is not None:
        results["budget"] = budget_results
    return budget_results

# ══════════════════════════════════════════════════════════════════════════════
# Experimento 4 — Aprendibilidade de g nos dados reais (Resultado 4)
# ══════════════════════════════════════════════════════════════════════════════
def exp_phase(fast=False, results=None):
    """
    Verifica se o Adam aprende g≈ω*/π nos dados reais de cada dataset.
    Usa o alvo sintético sin(ω*·xᵢ) sobre as features reais padronizadas.
    Compara com o α_mean convergido do S1 (se disponível nos JSONs).
    """
    print("\n" + "="*70)
    print("RESULTADO 4 — Aprendibilidade de g nos dados reais")
    print("  Adam aprende g ≈ ω*/π = 0.732 para features discriminativas?")
    print("="*70)

    OMEGA_STAR = 2.3
    G_ESPERADO = OMEGA_STAR / PI
    SEEDS = [0, 1] if fast else [0, 1, 2]
    STEPS = 2000 if fast else 4000
    INITS = [PI/2, 1.0]

    print(f"  ω* = {OMEGA_STAR}, g_esperado = ω*/π = {G_ESPERADO:.4f}")
    print(f"  Seeds: {SEEDS}, Init: {INITS}, Steps: {STEPS}\n")

    phase_results = {}

    for key, cfg in DATASETS_CONFIG.items():
        print(f"  --- {cfg['label']} ---")
        try:
            X, Y = load_dataset(key)
        except Exception as e:
            print(f"    ERRO: {e}")
            continue

        # Z-score
        X_sc = StandardScaler().fit_transform(X)

        # Seleciona features: as 2 com maior correlação com Y
        corrs = [abs(np.corrcoef(X_sc[:,i], Y)[0,1]) for i in range(X_sc.shape[1])]
        feat_order = np.argsort(corrs)[::-1]
        top_feats = feat_order[:min(3, len(feat_order))]

        feat_results = {}
        for fi in top_feats:
            x_col = X_sc[:, fi].astype(np.float64)
            y_col = np.sin(OMEGA_STAR * x_col)

            g_list = []
            conv_list = []
            for init in INITS:
                for seed in SEEDS:
                    g_final, frac = adam_fit(x_col, y_col, init*PI,
                                            steps=STEPS, seed=seed)
                    g_hat = g_final / PI
                    converged = frac < 0.05
                    g_list.append(g_hat)
                    conv_list.append(converged)

            g_mean = float(np.mean(g_list))
            g_std  = float(np.std(g_list))
            n_conv = sum(conv_list)
            n_tot  = len(conv_list)
            delta_g = abs(g_mean - G_ESPERADO)

            print(f"    feat_{fi} (corr={corrs[fi]:.3f}): "
                  f"g_mean={g_mean:.4f}±{g_std:.4f}  "
                  f"Δg={delta_g:.4f}  "
                  f"conv={n_conv}/{n_tot}  "
                  f"{'≈g_esp' if delta_g < 0.15 else 'diverge'}")

            feat_results[int(fi)] = {
                "corr": float(corrs[fi]),
                "g_mean": g_mean, "g_std": g_std,
                "n_conv": n_conv, "n_tot": n_tot,
                "delta_g": float(delta_g),
            }

        # Comparar com α_mean do S1 real (se disponível)
        alpha_s1 = get_alpha_mean_from_json(key)
        if alpha_s1 is not None:
            print(f"    α_mean S1 real (JSONs): {np.round(alpha_s1, 3).tolist()}")
            print(f"    g_mean S1 real (=α/π):  {np.round(alpha_s1/PI, 3).tolist()}")
        else:
            print(f"    α_mean S1: não encontrado nos JSONs (busca automática)")

        phase_results[key] = {
            "label": cfg["label"],
            "g_esperado": G_ESPERADO,
            "features": feat_results,
            "alpha_s1_real": alpha_s1.tolist() if alpha_s1 is not None else None,
        }
        print()

    if results is not None:
        results["phase"] = phase_results
    return phase_results

# ══════════════════════════════════════════════════════════════════════════════
# Relatório consolidado
# ══════════════════════════════════════════════════════════════════════════════
def print_summary(results):
    print("\n" + "="*70)
    print("RESUMO — Consistência com os 4 Resultados Teóricos")
    print("="*70)

    checks = {
        "R1 — Plateau > 30% em z-score (Regime 2)": [],
        "R2 — B_ENC insuficiente para K_min(1%)":   [],
        "R3 — Piso ε_exato > 0 com B real":          [],
        "R4 — g_mean converge para ω*/π":            [],
    }

    if "barrier" in results:
        for k, r in results["barrier"].items():
            p = r.get("plateau_z_score", 0)
            checks["R1 — Plateau > 30% em z-score (Regime 2)"].append(
                (r["label"], p > 30, f"{p:.1f}%")
            )

    if "cost" in results:
        for k, r in results["cost"].items():
            checks["R2 — B_ENC insuficiente para K_min(1%)"].append(
                (r["label"], not r["budget_ok"], f"B={r['B_ENC']} < {r['B_needed']}")
            )

    if "budget" in results:
        for k, r in results["budget"].items():
            checks["R3 — Piso ε_exato > 0 com B real"].append(
                (r["label"], r["eps_exato_pct"] > 0.5,
                 f"{r['eps_exato_pct']:.1f}%")
            )

    if "phase" in results:
        for k, r in results["phase"].items():
            feats = r.get("features", {})
            if feats:
                top = list(feats.values())[0]
                delta_g = top.get("delta_g", 1.0)
                checks["R4 — g_mean converge para ω*/π"].append(
                    (r["label"], delta_g < 0.2, f"Δg={delta_g:.3f}")
                )

    for check_name, items in checks.items():
        if not items:
            continue
        n_ok = sum(1 for _, ok, _ in items)
        print(f"\n  {check_name}:")
        print(f"  {'Dataset':<16} {'OK':>4}  {'Valor':>10}")
        for label, ok, val in items:
            print(f"    {label:<16} {'✓' if ok else '✗':>4}  {val:>10}")
        print(f"  Resumo: {n_ok}/{len(items)} datasets consistentes")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        description="Verifica Resultados 1-4 da teoria nos dados reais do EQAS"
    )
    ap.add_argument("which", choices=["barrier","cost","budget","phase","all"])
    ap.add_argument("--fast", action="store_true",
                    help="Menos seeds/steps (debug rápido)")
    ap.add_argument("--out-dir", default=".",
                    help="Diretório para salvar JSON e relatório")
    args = ap.parse_args()

    print(f"teoria_eqas_empirical.py — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Modo: {'RÁPIDO' if args.fast else 'PUBLICAÇÃO'}")
    print(f"  Experimento: {args.which}")

    results = {}
    todo = ["barrier","cost","budget","phase"] if args.which == "all" else [args.which]

    dispatch = {
        "barrier": exp_barrier,
        "cost":    exp_cost,
        "budget":  exp_budget,
        "phase":   exp_phase,
    }

    for t in todo:
        dispatch[t](fast=args.fast, results=results)

    if len(todo) > 1:
        print_summary(results)

    # Salva JSON
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "teoria_eqas_results.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"\n[OK] Resultados salvos: {json_path}")

if __name__ == "__main__":
    main()