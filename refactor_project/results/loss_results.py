"""
Export Loss Data — EQAS
=======================
Extrai todos os dados dos logs e exporta como JSON.
Uso: python3 export_loss_data.py
Saída: /home/luizf/Desktop/loss_data.json
"""

import re, glob, json
from pathlib import Path

BASE = Path("/home/luizf/Pictures/resultados_finais_doc")
OUT  = Path("/home/luizf/Desktop/loss_data.json")

# Mapeamento exato de diretórios por dataset e cenário
DATASETS = {
    "banknote": {
        "pub_dir": "publication_out_banknote",
        "S0": "bn_s0_baseline",
        "S1": "bn_s1_enc_param",
        "S2": "bn_s2_thr_soft_youden",
        "S3": "bn_s3_hard_budget",
    },
    "breast_cancer": {
        "pub_dir": "publication_out_breast_cancer",
        "S0": "bc_s0_baseline",
        "S1": "bc_s1_enc_param",
        "S2": "bc_s2_thr_soft_youden",
        "S3": "bc_s3_hard_budget",
    },
    "iris": {
        "pub_dir": "publication_out_iris",
        "S0": "iris_s0_baseline",
        "S1": "iris_s1_enc_param",
        "S2": "iris_s2_thr_soft_youden",
        "S3": "iris_s3_hard_budget",
    },
    "make_moons": {
        "pub_dir": "publication_out_make_moons",
        "S0": "mm_s0_baseline",
        "S1": "mm_s1_enc_param",
        "S2": "mm_s2_thr_soft_youden",
        "S3": "mm_s3_hard_budget",
    },
    "mnist": {
        "pub_dir": "publication_out_mnist",
        "S0": "mn_s0_baseline",
        "S1": "mn_s1_enc_param",
        "S2": "mn_s2_thr_soft_youden",
        "S3": "mn_s3_hard_budget",
    },
    "higgs": {
        "pub_dir": "publication_out_higgs",
        "S0": "higgs_s0_baseline",
        "S1": "higgs_s1_enc_param",
        "S2": "higgs_s2_thr_soft_youden",
        "S3": "higgs_s3_hard_budget",
    },
    "concentric_circles": {
        "pub_dir": "publication_out_concentric_circles",
        "S0": "cc2_s0_baseline",
        "S1": "cc2_s1_enc_param",
        "S2": "cc2_s2_thr_soft_youden",
        "S3": "cc2_s3_hard_budget",
    },
    "cross_circle": {
        "pub_dir": "publication_out_cross_circle",
        "S0": "cc_s0_baseline_minimum",
        "S1": "cc_s1_plus_enc_parametric",
        "S2": "cc_s2_plus_thr_soft_youden",
        "S3": "cc_s3_plus_hard_budget",
    },
    "stripes": {
        "pub_dir": "publication_out_stripes",
        "S0": "st_s0_baseline",
        "S1": "st_s1_enc_param",
        "S2": "st_s2_thr_soft_youden",
        "S3": "st_s3_hard_budget",
    },
    "blobs": {
        "pub_dir": "publication_out_blobs",
        "S0": "bl_s0_baseline",
        "S1": "bl_s1_enc_param",
        "S2": "bl_s2_thr_soft_youden",
        "S3": "bl_s3_hard_budget",
    },
}

SEEDS  = [0, 1, 2, 3, 4]
NQ_TRY = [4, 6, 8]

# ── Helpers ───────────────────────────────────────────────────────────────────

def sc_dir(ds_name, sc_key):
    cfg = DATASETS[ds_name]
    return BASE / cfg["pub_dir"] / cfg[sc_key]

def find_log(sc_d, seed, logname):
    for nq in NQ_TRY:
        for pat in [
            sc_d / f"nq{nq}" / f"seed{seed}" / "logs" / f"{logname}-*.log",
            sc_d / f"nq{nq}" / f"seed{seed}" / "logs" / f"{logname}.log",
        ]:
            files = sorted(glob.glob(str(pat)))
            if files: return Path(files[-1])
    for pat in [sc_d / f"seed{seed}" / "logs" / f"{logname}-*.log"]:
        files = sorted(glob.glob(str(pat)))
        if files: return Path(files[-1])
    return None

# ── Parsers ───────────────────────────────────────────────────────────────────

def parse_loss_epoch(path):
    result = {}
    if not path or not path.exists(): return result
    pat = re.compile(
        r'\[proxy\]\[epoch\].*?ep=(\d+)\s+loss_mean=([\d.]+)\s+loss_std=([\d.]+)')
    for line in path.read_text(errors='replace').splitlines():
        m = pat.search(line)
        if m:
            result[int(m.group(1))] = {
                "loss_mean": float(m.group(2)),
                "loss_std":  float(m.group(3))
            }
    return result

def parse_loss_iter(path):
    result = []
    if not path or not path.exists(): return result
    pat = re.compile(
        r'\[head\]\[iter\].*?he=(\d+)\s+bi=(\d+)\s+loss=([\d.]+)\s+ema=([\d.]+)')
    for line in path.read_text(errors='replace').splitlines():
        m = pat.search(line)
        if m:
            result.append({
                "he": int(m.group(1)), "bi": int(m.group(2)),
                "loss": float(m.group(3)), "ema": float(m.group(4))
            })
    return result

def parse_enc_params(path):
    result = []
    if not path or not path.exists(): return result
    pat = re.compile(
        r'\[SAVED\].*?alpha_mean=([\d.\-]+)\s+alpha_std=([\d.\-]+)\s+beta_mean=([\d.\-]+)')
    for i, line in enumerate(path.read_text(errors='replace').splitlines()):
        m = pat.search(line)
        if m:
            result.append({
                "save_idx":   i,
                "alpha_mean": float(m.group(1)),
                "alpha_std":  float(m.group(2)),
                "beta_mean":  float(m.group(3))
            })
    return result

def parse_episode(path):
    result = []
    if not path or not path.exists(): return result
    pat = re.compile(
        r'\[episode\].*?phase=(\w+).*?steps=(\d+)\s+auc=([\d.]+)\s+'
        r'sens=([\d.]+)\s+spec=([\d.]+)\s+thr\*=([\d.]+).*?std_proxy=([\d.]+)')
    for i, line in enumerate(path.read_text(errors='replace').splitlines()):
        m = pat.search(line)
        if m and m.group(1) == 'search':
            result.append({
                "ep_idx":    i,
                "steps":     int(m.group(2)),
                "auc":       float(m.group(3)),
                "sens":      float(m.group(4)),
                "spec":      float(m.group(5)),
                "thr":       float(m.group(6)),
                "std_proxy": float(m.group(7))
            })
    return result

def parse_separability(path):
    result = []
    if not path or not path.exists(): return result
    pat = re.compile(
        r'\[sep\].*?logit_p95_p5=([\d.]+)\s+prob_std=([\d.]+)')
    for i, line in enumerate(path.read_text(errors='replace').splitlines()):
        m = pat.search(line)
        if m:
            result.append({
                "step_idx":     i,
                "logit_p95_p5": float(m.group(1)),
                "prob_std":     float(m.group(2))
            })
    return result

def parse_health(path):
    result = []
    if not path or not path.exists(): return result
    pat = re.compile(
        r'\[train-cap health.*?\]\s+n=\d+\s+'
        r'logits\(min/mean/max\)=([\d.\-]+)/([\d.\-]+)/([\d.\-]+)\s+'
        r'range=([\d.]+).*?Lcollapsed=(\d+).*?'
        r'probs\(min/mean/max\)=([\d.]+)/([\d.]+)/([\d.]+).*?'
        r'Pcollapsed=(\d+).*?std=([\d.]+)')
    for i, line in enumerate(path.read_text(errors='replace').splitlines()):
        m = pat.search(line)
        if m:
            result.append({
                "step_idx":    i,
                "logit_min":   float(m.group(1)),
                "logit_mean":  float(m.group(2)),
                "logit_max":   float(m.group(3)),
                "logit_range": float(m.group(4)),
                "Lcollapsed":  int(m.group(5)),
                "prob_min":    float(m.group(6)),
                "prob_mean":   float(m.group(7)),
                "prob_max":    float(m.group(8)),
                "Pcollapsed":  int(m.group(9)),
                "prob_std":    float(m.group(10))
            })
    return result

LOGS = {
    "loss_epoch":   parse_loss_epoch,
    "loss_iter":    parse_loss_iter,
    "enc_params":   parse_enc_params,
    "episode":      parse_episode,
    "separability": parse_separability,
    "health":       parse_health,
}

# ── Export ────────────────────────────────────────────────────────────────────

def main():
    print(f"Exportando dados — Base: {BASE}")
    data = {}

    for ds_name, cfg in DATASETS.items():
        data[ds_name] = {}
        print(f"\n[{ds_name}]")

        for sc_key in ["S0","S1","S2","S3"]:
            sd = sc_dir(ds_name, sc_key)
            if not sd.exists():
                print(f"  {sc_key}: ✗ não existe")
                continue

            print(f"  {sc_key}: ", end="", flush=True)
            seed_data = {}

            for seed in SEEDS:
                s_data = {}
                for logname, parser in LOGS.items():
                    log_path = find_log(sd, seed, logname)
                    parsed   = parser(log_path)
                    n = len(parsed) if isinstance(parsed, (list,dict)) else 0
                    if n > 0:
                        s_data[logname] = parsed
                if s_data:
                    seed_data[f"seed{seed}"] = s_data

            found = set()
            for sv in seed_data.values(): found.update(sv.keys())
            n_seeds = len(seed_data)
            print(f"{n_seeds} seeds — logs: {sorted(found)}")

            data[ds_name][sc_key] = seed_data

    # Salvar
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(i) for i in obj]
        return obj

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(clean(data), f, indent=2, ensure_ascii=False)

    mb = OUT.stat().st_size / 1e6
    print(f"\nSalvo: {OUT} ({mb:.1f} MB)")

    # Resumo do que foi encontrado
    print("\n=== RESUMO ===")
    for ds in data:
        for sc in ["S0","S1","S2","S3"]:
            if not data[ds].get(sc): continue
            total = sum(
                sum(len(v) for v in sv.values())
                for sv in data[ds][sc].values()
            )
            if total > 0:
                print(f"  {ds}/{sc}: {len(data[ds][sc])} seeds, {total} entradas")

if __name__ == "__main__":
    main()