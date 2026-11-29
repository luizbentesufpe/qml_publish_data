import json
from pathlib import Path
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

# Mapeia pasta → nome do dataset
DATASETS = {
    "publication_out_breast_cancer": "BCWisconsin",
    "publication_out_banknote": "Banknote",
    "publication_out_iris": "Iris",
    "publication_out_make_moons": "MakeMoons",
    "publication_out_blobs": "Blobs",
    "publication_out_cross_circle": "CrossCircle",
    "publication_out_stripes": "Stripes",
    "publication_out_mnist": "MNIST",
    "publication_out_higgs": "HIGGS",
    "publication_out_concentric": "ConcCircles",
}

SCENARIOS = ["s0", "s1", "s2", "s3", "s4"]



rows = []
for folder, dataset in DATASETS.items():
    ds_path = ROOT / folder
    if not ds_path.exists():
        continue
    for sc_dir in sorted(ds_path.iterdir()):
        if not sc_dir.is_dir():
            continue
        sc_tag = sc_dir.name
        sc_short = next(
            (s for s in SCENARIOS if f"_{s}_" in sc_tag or sc_tag.endswith(f"_{s}")), sc_tag
        )
        # Acha o JSON de resultados
        jsons = list(sc_dir.glob("results_*.json"))
        if not jsons:
            continue
        try:
            d = json.loads(jsons[0].read_text())
        except Exception:
            continue
        # Extrai AUC nested por seed
        for seed_entry in d.get("best_rlqcv_per_seed", []):
            seed = seed_entry.get("seed", "?")
            auc = seed_entry.get("nested_cv", {}).get("auc_mean", None)
            rows.append(
                {
                    "dataset": dataset,
                    "scenario": sc_short,
                    "sc_tag": sc_tag,
                    "seed": seed,
                    "auc_nested": auc,
                }
            )

# Imprime CSV
print("dataset,scenario,seed,auc_nested")
for r in rows:
    print(f"{r['dataset']},{r['scenario']},{r['seed']},{r['auc_nested']}")
