"""
Debug: mostra o conteúdo real dos logs enc_params e episode
para todos os datasets variáveis — S1
"""
import glob
from pathlib import Path

BASE  = Path("/home/luizf/Pictures/resultados_finais_doc")

DATASETS = {
    "banknote":      ("publication_out_banknote",      "bn"),
    "breast_cancer": ("publication_out_breast_cancer", "bc"),
    "iris":          ("publication_out_iris",           "ir"),
    "make_moons":    ("publication_out_make_moons",     "mm"),
    "mnist":         ("publication_out_mnist",          "mn"),
    "higgs":         ("publication_out_higgs",          "hg"),
    "concentric_circles": ("publication_out_concentric_circles", "cc"),
}

SEEDS = [0, 1, 2, 3, 4]
NQ    = 4

def find_log(sc_dir: Path, seed: int, logname: str) -> Path | None:
    for pat in [
        sc_dir / f"nq{NQ}" / f"seed{seed}" / "logs" / f"{logname}-*.log",
        sc_dir / f"nq{NQ}" / f"seed{seed}" / "logs" / f"{logname}.log",
        sc_dir / f"seed{seed}" / "logs" / f"{logname}-*.log",
    ]:
        files = sorted(glob.glob(str(pat)))
        if files:
            return Path(files[-1])
    return None

LOGS_TO_CHECK = ["enc_params", "episode", "rl", "feature_bank",
                 "norm", "separability", "health"]

print("=" * 70)
print("DEBUG — conteúdo real dos logs (primeiras 3 linhas cada)")
print("=" * 70)

for ds_name, (pub_dir, prefix) in DATASETS.items():
    sc_dir = BASE / pub_dir / f"{prefix}_s1_enc_param"
    print(f"\n{'='*50}")
    print(f"DATASET: {ds_name}")
    print(f"Diretório: {sc_dir}")

    # Usar seed=0 para debug
    seed = 0
    log_base = sc_dir / f"nq{NQ}" / f"seed{seed}" / "logs"

    if not log_base.exists():
        print(f"  ⚠ Diretório não existe: {log_base}")
        continue

    print(f"  Arquivos disponíveis em logs/:")
    files = sorted(log_base.glob("*.log"))
    for f in files:
        print(f"    {f.name}")

    print()
    for logname in LOGS_TO_CHECK:
        log_path = find_log(sc_dir, seed, logname)
        if log_path and log_path.exists():
            lines = log_path.read_text(errors='replace').splitlines()
            n_lines = len(lines)
            print(f"  [{logname}] ({n_lines} linhas):")
            for line in lines[:3]:
                print(f"    {line}")
            if n_lines > 3:
                print(f"    ... ({n_lines-3} linhas restantes)")
        else:
            print(f"  [{logname}] NÃO ENCONTRADO")
        print()