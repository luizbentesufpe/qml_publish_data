"""
generate_table4.py
=====================
Gera a Table 4 (budgets por dataset) automaticamente a partir dos
scenario configs REAIS, lendo o estagio S3 (hard budget) de cada
dataset. Elimina o risco de divergencia entre codigo e paper que
acabamos de descobrir.

Uso:
    cd /home/luizf/Desktop/projeto_refact/refactor_project
    python3 generate_table4.py
"""

import importlib

MODULES = {
    "Cross/Circle": ("refactor_project.config.ablation.cross_circle", "s3_plus_hard_budget"),
    "Make Moons": ("refactor_project.config.ablation.make_moon", "s3_hard_budget"),
    "Blobs": ("refactor_project.config.ablation.blobs", "s3_hard_budget"),
    "Concentric Circles": ("refactor_project.config.ablation.concentric_circles", "s3_hard_budget"),
    "Stripes": ("refactor_project.config.ablation.stripes", "s3_hard_budget"),
    "Banknote Auth.": ("refactor_project.config.ablation.bank_note", "s3_hard_budget"),
    "BC Wisconsin": ("refactor_project.config.ablation.breast_cancer", "s3_hard_budget"),
    "Iris": ("refactor_project.config.ablation.iris", "s3_hard_budget"),
    "MNIST (binary)": ("refactor_project.config.ablation.mnist", "s3_hard_budget"),
}

# Config base (fallback quando o scenario nao overrida um campo)
from refactor_project.config.config import Config
BASE_CFG = Config()


def find_scenario_lists(module):
    lists = []
    for name in dir(module):
        if name.startswith("_"):
            continue
        attr = getattr(module, name)
        if isinstance(attr, list) and attr and isinstance(attr[0], dict) and "name" in attr[0]:
            lists.append(attr)
    return lists


def find_scenario_by_suffix(module, suffix):
    """Acha o scenario cujo 'name' termina com o sufixo dado (ex: 's3_hard_budget'),
    evitando pegar listas de outros experimentos (ex: hd_d4/d8/d16/d32)."""
    for scenarios in find_scenario_lists(module):
        # so aceita listas que parecem ser a ablation principal (5 estagios s0..s4)
        names = [s["name"] for s in scenarios]
        if not any("s0" in n for n in names):
            continue
        for s in scenarios:
            if s["name"].endswith(suffix) or suffix in s["name"]:
                return s
    return None


def main():
    print(f"{'Dataset':<20} {'B_ENC':>6} {'B_ROT':>6} {'B_CNOT':>7} "
          f"{'n_min':>6} {'n_start':>8} {'n_max':>6}")
    print("-" * 65)

    rows = []
    for label, (module_path, suffix) in MODULES.items():
        mod = importlib.import_module(module_path)
        sc = find_scenario_by_suffix(mod, suffix)
        if sc is None:
            print(f"{label:<20}  [scenario S3 nao encontrado -- confira manualmente]")
            continue
        ov = sc["overrides"]
        b_enc = ov.get("ENC_budget", BASE_CFG.ENC_budget)
        b_rot = ov.get("ROT_budget", BASE_CFG.ROT_budget)
        b_cnot = ov.get("CNOT_budget", BASE_CFG.CNOT_budget)
        n_min = ov.get("min_qubits", BASE_CFG.min_qubits)
        n_start = ov.get("start_qubits", BASE_CFG.start_qubits)
        n_max = ov.get("max_qubits", BASE_CFG.max_qubits)
        rows.append((label, b_enc, b_rot, b_cnot, n_min, n_start, n_max))
        print(f"{label:<20} {b_enc:>6} {b_rot:>6} {b_cnot:>7} {n_min:>6} {n_start:>8} {n_max:>6}")

    print("\n--- LaTeX (copiar direto pra Table 4) ---")
    for label, b_enc, b_rot, b_cnot, n_min, n_start, n_max in rows:
        print(f"{label} & {b_enc} & {b_rot} & {b_cnot} & {n_min} & {n_start} & {n_max} \\\\")


if __name__ == "__main__":
    main()