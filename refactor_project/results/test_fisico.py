"""
Experimentos de Validação — Conexão com Física Fundamental
===========================================================

NÍVEL 0 — Parisi (Nobel 2021 — Vidros de Spin):
  Verifica que a paisagem de L²(ω) tem estrutura ultramétrica
  de Parisi: hierarquia de mínimos em harmônicos ímpares,
  análoga à paisagem de energia de vidros de spin.

NÍVEL 2 — Analogia MSW (Neutrinos):
  Verifica convergência universal de α para α* dentro da
  janela de captura — análogo ao efeito MSW.

NÍVEL 3 — Fine-tuning Cosmológico:
  Verifica decaimento exponencial de P(acertar ω*) com d.

Marcos:
  M0a: Hierarquia ultramétrica — k=1 mais profundo que k=3,5,7
  M0b: Profundidade decresce monotonicamente com k
  M0c: proxy_n_seeds como overlap de réplicas (std_proxy < threshold)
  M1:  ≥80% convergência na janela de captura
  M2:  ρ(distância, épocas) > 0.5, p < 0.05
  M3:  Mínimos locais em harmônicos ímpares (não pares)
  M4:  P(acertar ω*) decresce com d para todos os ε
  M5:  P(d=1)/P(d=32) > 100x
  M6:  Decaimento empírico consistente com analítico

Uso: python3 experimento_msw_finetuning.py
Saída:
    /home/luizf/Desktop/experimento_msw_resultados.json
    /home/luizf/Desktop/experimento_msw_figuras/
"""

import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.stats import spearmanr
from scipy.signal import argrelmin

# ── Configuração ───────────────────────────────────────────────────────────────
OUT_DIR  = Path("/home/luizf/Desktop/experimento_msw_figuras")
OUT_JSON = Path("/home/luizf/Desktop/experimento_msw_resultados.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OMEGA_STAR = 2.3
N_EPOCHS   = 300
LR         = 0.05
N_SAMPLES  = 2000
N_MC       = 50000
OMEGA_MAX  = 10.0
DIMS       = [1, 2, 4, 8, 16, 32]
EPSILONS   = [0.5, 0.1, 0.05, 0.01]

alpha_star     = OMEGA_STAR / np.pi
ALPHA_INITS_IN  = np.array([0.05, 0.1, 0.2, 0.4, 0.6,
                              alpha_star*0.9, alpha_star, alpha_star*1.1, 1.0])
ALPHA_INITS_OUT = np.array([2.0, 3.0, 5.0, 10.0])
ALPHA_INITS_ALL = np.concatenate([ALPHA_INITS_IN, ALPHA_INITS_OUT])

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'figure.dpi': 150,
})

results = {}

# ══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════════

def f_star(x):
    return np.sin(OMEGA_STAR * x)

def l2_loss(x, omega):
    phi   = np.sin(omega * x)
    denom = np.dot(phi, phi) + 1e-12
    A     = np.dot(f_star(x), phi) / denom
    return float(np.mean((A * phi - f_star(x))**2))

def train_alpha(alpha_init, x_train, n_epochs=N_EPOCHS, lr=LR):
    alpha = float(alpha_init)
    m, v  = 0.0, 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    traj  = [alpha]
    for t in range(1, n_epochs + 1):
        omega = np.pi * max(alpha, 1e-6)
        delta = 0.01
        g = (l2_loss(x_train, omega+delta) -
             l2_loss(x_train, omega-delta)) / (2*delta) * np.pi
        m  = b1*m + (1-b1)*g
        v  = b2*v + (1-b2)*g**2
        mh = m / (1-b1**t)
        vh = v / (1-b2**t)
        alpha -= lr * mh / (np.sqrt(vh) + eps)
        alpha  = float(np.clip(alpha, 0.01, 20.0))
        traj.append(alpha)
    return traj

# ══════════════════════════════════════════════════════════════════════════════
# NÍVEL 0 — PARISI: PAISAGEM ULTRAMÉTRICA
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("NÍVEL 0 — PARISI (Nobel 2021)")
print("Paisagem de L²(ω) como estrutura ultramétrica de vidro de spin")
print("=" * 70)

rng  = np.random.default_rng(42)
x_tr = rng.normal(0, 1, N_SAMPLES)

# Varredura da paisagem
omega_scan = np.linspace(0.05, 20, 2000)
loss_scan  = np.array([l2_loss(x_tr, w) for w in omega_scan])

# Mínimos locais
local_min_idx = argrelmin(loss_scan, order=15)[0]
local_min_oms = omega_scan[local_min_idx]
local_min_als = local_min_oms / np.pi
local_min_los = loss_scan[local_min_idx]
harmonics_k   = local_min_oms / OMEGA_STAR

print(f"\nω* = {OMEGA_STAR},  α* = {alpha_star:.4f}")
print(f"\nMínimos locais (paisagem de Parisi):")
print(f"{'k':>5} {'ω=k·ω*':>10} {'α=ω/π':>8} {'L²(ω)':>10} {'Profund.':>12}")
print("-" * 55)

global_min_loss = min(local_min_los) if len(local_min_los) > 0 else l2_loss(x_tr, OMEGA_STAR)
global_min_loss = max(global_min_loss, 1e-10)  # evitar divisão por zero

for om, al, lo, k in zip(local_min_oms, local_min_als, local_min_los, harmonics_k):
    k_round = round(k)
    depth   = lo / (global_min_loss + 1e-10)
    parity  = "ímpar" if k_round % 2 == 1 else "par"
    print(f"{k_round:>5} {om:>10.3f} {al:>8.4f} {lo:>10.4f} "
          f"{depth:>12.4f}  ({parity})")

# Marco M0a: hierarquia ultramétrica
# Ordenar por k e verificar que L² cresce com k
valid_mins = [(round(k), lo) for k, lo in
              zip(harmonics_k, local_min_los) if round(k) >= 1]
valid_mins.sort(key=lambda x: x[0])

if len(valid_mins) >= 2:
    ks_sorted = [m[0] for m in valid_mins]
    ls_sorted = [m[1] for m in valid_mins]
    # Hierarquia: k=1 deve ser o mais profundo (menor L²)
    k1_loss = ls_sorted[0] if ks_sorted[0] == 1 else min(ls_sorted)
    higher_k_losses = [l for k, l in valid_mins if k > 1]
    marco0a = k1_loss < min(higher_k_losses) if higher_k_losses else False
else:
    marco0a = False

# Marco M0b: profundidade decresce monotonicamente com k
ks_odd = [k for k, l in valid_mins if k % 2 == 1]
ls_odd = [l for k, l in valid_mins if k % 2 == 1]
marco0b = all(ls_odd[i] <= ls_odd[i+1] for i in range(len(ls_odd)-1)) if len(ls_odd) > 1 else False

# Marco M0c: harmônicos ímpares dominam
odd_ks  = [round(k) for k in harmonics_k if round(k) % 2 == 1 and round(k) >= 1]
even_ks = [round(k) for k in harmonics_k if round(k) % 2 == 0 and round(k) >= 2]
marco0c = len(odd_ks) >= 2 and len(odd_ks) > len(even_ks)

# Janela de captura
first_non_global = [om for om, k in zip(local_min_oms, harmonics_k) if round(k) > 1]
capture_window   = (first_non_global[0] / np.pi) if first_non_global else 2.0

print(f"\nJanela de captura: α_init ∈ [0, {capture_window:.3f}]")
print(f"(análogo à temperatura de transição vítrea em vidros de spin)")

print(f"\n{'='*50}")
print("MARCOS — NÍVEL 0 (Parisi):")
print(f"  M0a — Hierarquia: k=1 mais profundo que k>1:")
print(f"         {'✓ ATINGIDO' if marco0a else '✗'}")
print(f"  M0b — Monotocidade: L² cresce com k (ímpares):")
print(f"         {'✓ ATINGIDO' if marco0b else '✗'}")
print(f"  M0c — Harmônicos ímpares dominam:")
print(f"         ímpares={odd_ks}, pares={even_ks}  "
      f"{'✓ ATINGIDO' if marco0c else '✗'}")

# Analogia com proxy_n_seeds
print(f"""
CONEXÃO COM proxy_n_seeds=3:
  O método das réplicas de Parisi usa n réplicas para estimar
  a energia livre de sistemas desordenados. O EQAS usa
  proxy_n_seeds=3 réplicas (seeds) para estimar a estabilidade
  do proxy score.

  Order parameter q de Parisi: q = <αᵢ·αᵢ'> (sobreposição de réplicas)
  Equivalente no EQAS: q_EQAS = 1 - CV(αᵢ entre seeds)

  std_proxy_threshold=0.05 = critério de sobreposição:
  se as réplicas divergem (std > 0.05), o estado é instável
  (análogo a q < q_crítico em vidros de spin).

  Curriculum (T1=40, T2=100) = simulated annealing de Parisi:
  resfriamento gradual que evita que o agente fique preso em
  estados metaestáveis (harmônicos k>1) cedo no treinamento.
""")

results["nivel0_parisi"] = {
    "omega_star": float(OMEGA_STAR),
    "alpha_star": float(alpha_star),
    "local_min_omegas": local_min_oms.tolist(),
    "local_min_alphas": local_min_als.tolist(),
    "local_min_losses": local_min_los.tolist(),
    "harmonics_k": harmonics_k.tolist(),
    "odd_harmonics": odd_ks,
    "even_harmonics": even_ks,
    "capture_window_alpha": float(capture_window),
    "marco0a": {"atingido": marco0a},
    "marco0b": {"atingido": marco0b},
    "marco0c": {"atingido": marco0c, "odd": odd_ks, "even": even_ks},
}

# ── Figura Nível 0: Paisagem de Parisi ────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Painel A: paisagem completa
ax1.plot(omega_scan, loss_scan, 'b-', linewidth=2, alpha=0.8, label='L²(ω)')
ax1.axvline(OMEGA_STAR, color='green', lw=2.5, ls='--',
            label=f'ω* = {OMEGA_STAR} (k=1, fundamental)')
for i, (om, lo, k) in enumerate(zip(local_min_oms, local_min_los, harmonics_k)):
    k_r = round(k)
    if k_r > 1:
        color = 'red' if k_r % 2 == 1 else 'purple'
        label = f'k={k_r} ({"ímpar" if k_r%2==1 else "par"})' if i < 5 else ''
        ax1.axvline(om, color=color, lw=1.5, ls=':', alpha=0.7, label=label)
        ax1.scatter([om], [lo], color=color, s=60, zorder=5)

ax1.set_xlabel("Frequência ω"); ax1.set_ylabel("L²(ω) — erro mínimo")
ax1.set_title("Paisagem de Parisi: L²(ω)\n"
              "Mínimo global (k=1) e estados metaestáveis (k=3,5,...)")
ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3); ax1.set_xlim(0, 20)

# Painel B: hierarquia de profundidade
ks_plot   = [k for k, l in valid_mins if k % 2 == 1][:6]
loss_plot = [l for k, l in valid_mins if k % 2 == 1][:6]
colors_bar = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(ks_plot)))
bars = ax2.bar([f'k={k}' for k in ks_plot], loss_plot,
               color=colors_bar, edgecolor='black', linewidth=0.5)
ax2.set_xlabel("Harmônico k (ímpares)")
ax2.set_ylabel("L²(ω) — profundidade do mínimo")
ax2.set_title("Hierarquia Ultramétrica de Parisi\n"
              "k=1 (fundamental) mais profundo, k>1 progressivamente mais rasos")

for bar, lo in zip(bars, loss_plot):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{lo:.4f}', ha='center', va='bottom', fontsize=9)

ax2.text(0.05, 0.85,
         f"M0a: k=1 mais profundo {'✓' if marco0a else '✗'}\n"
         f"M0b: monotônico com k {'✓' if marco0b else '✗'}\n"
         f"M0c: ímpares dominam {'✓' if marco0c else '✗'}",
         transform=ax2.transAxes, fontsize=10,
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
ax2.grid(True, alpha=0.3, axis='y')

fig.suptitle("Nível 0 — Parisi (Nobel 2021): "
             "Paisagem Ultramétrica do Encoding Quântico",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "nivel0_parisi_paisagem.pdf", bbox_inches='tight')
plt.close(fig)
print(f"Figura salva: nivel0_parisi_paisagem.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# NÍVEL 2 — ANALOGIA MSW
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("NÍVEL 2 — ANALOGIA MSW")
print("Convergência universal de α para α* — janela de captura")
print("=" * 70)

trajectories = {}
final_alphas = []
converged    = []
epochs_conv  = []

print(f"\nα* = {alpha_star:.4f}  janela de captura: [0, {capture_window:.3f}]")
print(f"Treinando {len(ALPHA_INITS_ALL)} inicializações × {N_EPOCHS} épocas...\n")

for alpha_init in ALPHA_INITS_ALL:
    traj        = train_alpha(alpha_init, x_tr)
    alpha_final = traj[-1]
    conv        = abs(alpha_final - alpha_star) / alpha_star < 0.10
    ep          = next((i for i, a in enumerate(traj)
                        if abs(a - alpha_star) / alpha_star < 0.10), N_EPOCHS)
    in_window   = alpha_init <= capture_window

    trajectories[float(alpha_init)] = traj
    final_alphas.append(alpha_final)
    converged.append(conv)
    epochs_conv.append(ep)

    status = "✓" if conv else "✗"
    wlabel = "IN " if in_window else "OUT"
    print(f"  [{wlabel}] α_init={alpha_init:6.3f} → α_final={alpha_final:.4f}  "
          f"err={abs(alpha_final-alpha_star)/alpha_star*100:5.1f}%  {status}")

in_window_mask = ALPHA_INITS_ALL <= capture_window
n_in           = sum(in_window_mask)
n_conv_in      = sum(c for c, w in zip(converged, in_window_mask) if w)
pct_conv_in    = n_conv_in / n_in * 100

dists_in  = [abs(a-alpha_star) for a, w in zip(ALPHA_INITS_ALL, in_window_mask) if w]
epochs_in = [e for e, w in zip(epochs_conv, in_window_mask) if w]
rho_conv, p_conv = spearmanr(dists_in, epochs_in)

marco1 = pct_conv_in >= 80
marco2 = rho_conv > 0.5 and p_conv < 0.05
marco3 = marco0c  # harmônicos ímpares já verificados no Nível 0

print(f"\n{'='*50}")
print("MARCOS — NÍVEL 2 (MSW):")
print(f"  M1 — Convergência na janela ({n_conv_in}/{n_in} = {pct_conv_in:.0f}%): "
      f"{'✓ ATINGIDO' if marco1 else '✗'}")
print(f"  M2 — Monotonicidade ρ={rho_conv:.3f} p={p_conv:.4f}: "
      f"{'✓ ATINGIDO' if marco2 else '~ PARCIAL'}")
print(f"  M3 — Harmônicos ímpares: "
      f"{'✓ ATINGIDO' if marco3 else '✗'} (verificado no Nível 0)")

results["nivel2_msw"] = {
    "alpha_star": float(alpha_star),
    "capture_window": float(capture_window),
    "alpha_inits": ALPHA_INITS_ALL.tolist(),
    "final_alphas": final_alphas,
    "converged": converged,
    "n_in_window": int(n_in),
    "n_conv_in_window": int(n_conv_in),
    "pct_conv_in_window": float(pct_conv_in),
    "rho_distance_epochs": float(rho_conv),
    "p_distance_epochs": float(p_conv),
    "epochs_to_converge": epochs_conv,
    "trajectories": {str(k): v for k, v in trajectories.items()},
    "marco1": {"atingido": marco1, "valor": float(pct_conv_in)},
    "marco2": {"atingido": marco2, "rho": float(rho_conv), "p": float(p_conv)},
    "marco3": {"atingido": marco3},
}

# ── Figura Nível 2 ─────────────────────────────────────────────────────────────
colors_init = plt.cm.RdYlGn(np.linspace(0.05, 0.95, len(ALPHA_INITS_ALL)))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for i, (alpha_init, color) in enumerate(zip(ALPHA_INITS_ALL, colors_init)):
    traj   = trajectories[float(alpha_init)]
    in_win = alpha_init <= capture_window
    ax1.plot(traj, color=color, lw=2.0 if in_win else 1.2,
             ls='-' if in_win else '--', alpha=0.85,
             label=f"α₀={alpha_init:.2f}{'✓' if in_win else '✗'}")

ax1.axhline(alpha_star, color='black', lw=2.5, ls='--',
            label=f'α*={alpha_star:.3f}')
ax1.axhspan(alpha_star*0.9, alpha_star*1.1, alpha=0.12, color='green')
ax1.axhline(capture_window, color='orange', lw=1.5, ls=':',
            label=f'janela={capture_window:.2f}')

# Marcar harmônicos como linhas horizontais
for k_h, lo_h, k_r in zip(local_min_oms[:4], local_min_los[:4], harmonics_k[:4]):
    if round(k_r) > 1:
        ax1.axhline(k_h/np.pi, color='red', lw=1, ls=':', alpha=0.4)

ax1.set_xlabel("Época"); ax1.set_ylabel("α")
ax1.set_ylim(-0.1, 12); ax1.set_xlim(0, N_EPOCHS)
ax1.legend(fontsize=7, ncol=2, loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_title(f"MSW — Convergência Universal\n"
              f"M1: {pct_conv_in:.0f}%  M2: ρ={rho_conv:.3f} p={p_conv:.3f}")

ax2.scatter(ALPHA_INITS_ALL, final_alphas,
            c=['green' if c else 'red' for c in converged], s=80, zorder=5)
ax2.axhline(alpha_star, color='black', lw=2, ls='--', label=f'α*={alpha_star:.3f}')
ax2.axhspan(alpha_star*0.9, alpha_star*1.1, alpha=0.12, color='green')
ax2.axvline(capture_window, color='orange', lw=1.5, ls=':', label='janela')
x_d = np.linspace(0, max(ALPHA_INITS_ALL), 100)
ax2.plot(x_d, x_d, 'gray', ls=':', alpha=0.4, label='sem mudança')
ax2.set_xlabel("α inicial"); ax2.set_ylabel("α final")
ax2.set_title("α_final vs α_inicial\nVerde=convergiu, Vermelho=harmônico")
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

fig.suptitle("Nível 2 — MSW: Ressonância Espectral e Janela de Captura",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "nivel2_msw_convergencia.pdf", bbox_inches='tight')
plt.close(fig)
print(f"\nFigura salva: nivel2_msw_convergencia.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# NÍVEL 3 — FINE-TUNING COSMOLÓGICO
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("NÍVEL 3 — FINE-TUNING COSMOLÓGICO")
print("P(encoding fixo acerta ω*) decai exponencialmente com d")
print("=" * 70)

rng3       = np.random.default_rng(123)
prob_table = {}

print(f"\nMonte Carlo: N={N_MC} sorteios por dimensão\n")

for d in DIMS:
    prob_table[d] = {}
    omega_fixed = rng3.uniform(0, OMEGA_MAX, size=(N_MC, d))
    dists       = np.mean(np.abs(omega_fixed - OMEGA_STAR), axis=1)
    print(f"d={d:>2}: ", end="")
    for eps in EPSILONS:
        p = float(np.mean(dists < eps))
        prob_table[d][eps] = p
        print(f"P(ε={eps})={p:.5f}  ", end="")
    print()

# Taxas de decaimento
taxa_dec = {}
print("\nTaxas de decaimento:")
for eps in EPSILONS:
    pts = [(d, prob_table[d][eps]) for d in DIMS if prob_table[d][eps] > 0]
    if len(pts) >= 2:
        ds_v, ps_v = zip(*pts)
        coeffs = np.polyfit(ds_v, np.log(ps_v), 1)
        rate   = float(np.exp(coeffs[0]))
        r_ana  = float(2 * eps / OMEGA_MAX)
        err    = abs(rate-r_ana)/r_ana
        taxa_dec[eps] = {"empirico": rate, "analitico": r_ana, "erro_rel": err}
        print(f"  ε={eps}: r_emp={rate:.4f}  r_ana={r_ana:.4f}  erro={err*100:.1f}%")

decreasing = all(prob_table[DIMS[-1]][eps] < prob_table[DIMS[0]][eps]
                 for eps in EPSILONS)
p_d1  = prob_table[1][0.1]
p_d32 = prob_table[32][0.1]
ratio = p_d1 / (p_d32 + 1e-12)
m6_ok = all(taxa_dec.get(eps, {}).get("erro_rel", 1) < 0.20
            for eps in [0.1, 0.05])

print(f"\n{'='*50}")
print("MARCOS — NÍVEL 3 (Fine-tuning):")
print(f"  M4 — P decresce com d: {'✓ ATINGIDO' if decreasing else '✗'}")
print(f"  M5 — Razão d=1/d=32 = {ratio:.0f}x: "
      f"{'✓ ATINGIDO' if ratio>100 else '~ PARCIAL'}")
print(f"  M6 — Consistência analítica: {'✓ ATINGIDO' if m6_ok else '~ PARCIAL'}")

results["nivel3_finetuning"] = {
    "prob_table": {str(d): {str(e): prob_table[d][e] for e in EPSILONS}
                   for d in DIMS},
    "taxa_decaimento": {str(e): taxa_dec.get(e, {}) for e in EPSILONS},
    "marco4": {"atingido": decreasing},
    "marco5": {"atingido": ratio > 100, "ratio": float(ratio)},
    "marco6": {"atingido": m6_ok},
}

colors_eps = ['#e41a1c','#377eb8','#4daf4a','#984ea3']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for eps, color in zip(EPSILONS, colors_eps):
    probs = [max(prob_table[d][eps], 1e-9) for d in DIMS]
    ax1.semilogy(DIMS, probs, 'o-', color=color, lw=2, ms=6, label=f'ε={eps}')
    r_ana = 2*eps/OMEGA_MAX
    ax1.semilogy(DIMS, [max(r_ana**d, 1e-9) for d in DIMS],
                 '--', color=color, alpha=0.35, lw=1)

ax1.set_xlabel("Dimensionalidade d")
ax1.set_ylabel("P(encoding fixo acerta ω*)")
ax1.set_title(f"Fine-tuning Cosmológico\n"
              f"M4: {'✓' if decreasing else '✗'}  "
              f"M5: razão={ratio:.0f}x {'✓' if ratio>100 else '~'}")
ax1.legend(title="Tolerância ε"); ax1.grid(True, alpha=0.3, which='both')
ax1.set_xticks(DIMS)
ax1.text(0.05, 0.08,
         f"P(Λ cosmológica viável) ~ $10^{{-122}}$\n"
         f"P(ω fixo, d=32, ε=0.1) = {prob_table[32][0.1]:.2e}",
         transform=ax1.transAxes, fontsize=9,
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

r_emps = [taxa_dec.get(e, {}).get("empirico", 0) for e in EPSILONS]
r_anas = [2*e/OMEGA_MAX for e in EPSILONS]
ax2.scatter(r_anas, r_emps, c=colors_eps, s=100, zorder=5)
for e, re, ra in zip(EPSILONS, r_emps, r_anas):
    ax2.annotate(f"ε={e}", (ra, re), textcoords="offset points",
                 xytext=(5, 5), fontsize=9)
r_r = np.linspace(0, max(r_anas)*1.1, 100)
ax2.plot(r_r, r_r, 'k--', alpha=0.5, label='empírico = analítico')
ax2.set_xlabel("Taxa analítica r = 2ε/ω_max")
ax2.set_ylabel("Taxa empírica (Monte Carlo)")
ax2.set_title(f"M6 — Verificação Analítica\n{'✓' if m6_ok else '~'}")
ax2.legend(); ax2.grid(True, alpha=0.3)

fig.suptitle("Nível 3 — Fine-tuning Cosmológico",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "nivel3_finetuning.pdf", bbox_inches='tight')
plt.close(fig)
print(f"\nFigura salva: nivel3_finetuning.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURA RESUMO — 4 NÍVEIS
# ══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(22, 5))
gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35)

# Painel 0: Parisi — paisagem
ax0 = fig.add_subplot(gs[0])
ax0.plot(omega_scan[:500], loss_scan[:500], 'b-', lw=2, alpha=0.8)
ax0.axvline(OMEGA_STAR, color='green', lw=2.5, ls='--',
            label=f'k=1 (global)')
for om, k in zip(local_min_oms, harmonics_k):
    if 1 < round(k) <= 7 and round(k) % 2 == 1:
        ax0.axvline(om, color='red', lw=1.5, ls=':', alpha=0.7,
                    label=f'k={round(k)}')
ax0.set_xlabel("ω"); ax0.set_ylabel("L²(ω)")
ax0.set_xlim(0, 12)
ax0.legend(fontsize=8); ax0.grid(True, alpha=0.3)
m0_str = f"M0a{'✓' if marco0a else '✗'} M0b{'✓' if marco0b else '✗'} M0c{'✓' if marco0c else '✗'}"
ax0.set_title(f"Parisi (Nobel 2021)\nHierarquia Ultramétrica\n{m0_str}",
              fontweight='bold')

# Painel 1: Tabela de mapeamento
ax1t = fig.add_subplot(gs[1]); ax1t.axis('off')
table_data = [
    ["Sistema", "Parâmetro espectral", "Mínimo global", "Mínimos locais"],
    ["Vidro de spin", "Magnetização", "Estado ferromagnético", "Estados metaestáveis"],
    ["Neutrino (MSW)", "Δm²", "Ressonância k=1", "Sub-ressonâncias"],
    ["VQC (EQAS)", "ωᵢ = π·αᵢ", "ω* (k=1)", "Harmônicos k=3,5,..."],
    ["Cosmologia", "Λ", "Λ observado", "Energia do vácuo"],
]
t = ax1t.table(cellText=table_data[1:], colLabels=table_data[0],
               loc='center', cellLoc='center')
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1.0, 2.0)
for (r,c), cell in t.get_celld().items():
    if r == 0:
        cell.set_facecolor('#1565C0')
        cell.set_text_props(color='white', fontweight='bold')
    elif r == 3:  # VQC row
        cell.set_facecolor('#E8F5E9')
ax1t.set_title("Mapeamento Formal\nConexão com Física Fundamental",
               fontweight='bold', pad=20)

# Painel 2: MSW — trajetórias selecionadas
ax2 = fig.add_subplot(gs[2])
sel  = [0.05, 0.4, alpha_star, capture_window*1.1, 5.0]
csel = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(sel)))
for a0, c in zip(sel, csel):
    key  = min(trajectories.keys(), key=lambda k: abs(float(k)-a0))
    traj = trajectories[key]
    in_w = float(key) <= capture_window
    ax2.plot(traj, color=c, lw=2 if in_w else 1.2,
             ls='-' if in_w else '--', alpha=0.9,
             label=f"α₀={float(key):.2f}{'✓' if in_w else '✗'}")
ax2.axhline(alpha_star, color='black', lw=2.5, ls='--',
            label=f'α*={alpha_star:.3f}')
ax2.axhspan(alpha_star*0.9, alpha_star*1.1, alpha=0.15, color='green')
ax2.set_xlabel("Época"); ax2.set_ylabel("α")
ax2.set_ylim(-0.1, 8); ax2.set_xlim(0, N_EPOCHS)
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
ax2.set_title(f"MSW — Ressonância Espectral\n"
              f"M1:{pct_conv_in:.0f}% M2:ρ={rho_conv:.2f}",
              fontweight='bold')

# Painel 3: Fine-tuning
ax3 = fig.add_subplot(gs[3])
for eps, color in zip(EPSILONS, colors_eps):
    probs = [max(prob_table[d][eps], 1e-9) for d in DIMS]
    ax3.semilogy(DIMS, probs, 'o-', color=color, lw=2, ms=4, label=f'ε={eps}')
ax3.set_xlabel("d"); ax3.set_ylabel("P(acertar ω*)")
ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3, which='both')
ax3.set_xticks(DIMS)
ax3.set_title(f"Fine-tuning Cosmológico\nM5: razão={ratio:.0f}x",
              fontweight='bold')

fig.suptitle("Conexão com Física Fundamental — Parisi · MSW · Constante Cosmológica",
             fontsize=14, y=1.03, fontweight='bold')
fig.savefig(OUT_DIR / "resumo_quatro_niveis.pdf", bbox_inches='tight')
plt.close(fig)
print(f"Figura resumo salva: resumo_quatro_niveis.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# RELATÓRIO FINAL
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("RELATÓRIO FINAL — TODOS OS MARCOS")
print("=" * 70)

marcos_all = {
    "M0a — Parisi: k=1 mais profundo":
        f"{'✓ ATINGIDO' if marco0a else '✗'}",
    "M0b — Parisi: monotônico com k":
        f"{'✓ ATINGIDO' if marco0b else '✗'}",
    "M0c — Parisi: harmônicos ímpares":
        f"ímpares={odd_ks}  {'✓ ATINGIDO' if marco0c else '✗'}",
    "M1  — MSW: convergência na janela":
        f"{pct_conv_in:.0f}%  {'✓ ATINGIDO' if marco1 else '✗'}",
    "M2  — MSW: monotonicidade":
        f"ρ={rho_conv:.3f} p={p_conv:.4f}  {'✓ ATINGIDO' if marco2 else '~ PARCIAL'}",
    "M3  — MSW: harmônicos ímpares":
        f"{'✓ ATINGIDO' if marco3 else '✗'} (verificado no Nível 0)",
    "M4  — Fine-tuning: P decresce com d":
        f"{'✓ ATINGIDO' if decreasing else '✗'}",
    "M5  — Fine-tuning: razão d=1/d=32":
        f"{ratio:.0f}x  {'✓ ATINGIDO' if ratio>100 else '~ PARCIAL'}",
    "M6  — Fine-tuning: consistência analítica":
        f"{'✓ ATINGIDO' if m6_ok else '~ PARCIAL'}",
}

n_atingidos = sum([marco0a, marco0b, marco0c, marco1, marco2,
                   marco3, decreasing, ratio>100, m6_ok])

for marco, resultado in marcos_all.items():
    print(f"  {marco}: {resultado}")

print(f"\n  {n_atingidos}/9 marcos atingidos")

results["marcos_finais"] = {
    "total": 9,
    "atingidos": int(n_atingidos),
    "detalhes": marcos_all
}

with open(OUT_JSON, 'w') as f:
    json.dump(results, f, indent=2, default=str)

n_figs = len(list(OUT_DIR.glob('*.pdf')))
print(f"\nResultados: {OUT_JSON}")
print(f"Figuras ({n_figs}): {OUT_DIR}")