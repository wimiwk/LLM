import pandas as pd
from pathlib import Path

files = {
    "forget01_full": "../autodl-tmp/results/phi1.5/forget01_task_1/NPO+KL/epoch5_lr_1e-05_1e-05_freq_1_5_FixRefFalse_maskTrue_0.1_1.0/False_full_100/1/all_unlearning_results.csv",
    "forget05_full": "../autodl-tmp/results/phi1.5/forget05_task_1/NPO+KL/epoch5_lr_1e-05_1e-05_freq_1_5_FixRefFalse_maskTrue_0.1_1.0/False_full_100/1/all_unlearning_results.csv",
    "forget10_10pct": "../autodl-tmp/results/phi1.5/forget10_task_1/NPO+KL/epoch5_lr_1e-05_1e-05_freq_1_5_FixRefFalse_maskTrue_0.1_1.0/True_random_10.0/1/all_unlearning_results.csv",
    "forget10_50pct": "../autodl-tmp/results/phi1.5/forget10_task_1/NPO+KL/epoch5_lr_1e-05_1e-05_freq_1_5_FixRefFalse_maskTrue_0.1_1.0/True_random_50.0/1/all_unlearning_results.csv",
}

output_dir = Path("./comparison_results")
output_dir.mkdir(parents=True, exist_ok=True)

def load_last_row(path, name):
    df = pd.read_csv(path)
    df = df.dropna(how="all")
    row = df.iloc[-1].copy()
    row["Setting"] = name
    row["Forget Effectiveness"] = 1.0 - row["Forget ROUGE"]
    return row

results = {name: load_last_row(path, name) for name, path in files.items()}

# 保存所有设置的明细
details = pd.DataFrame([
    {
        "Setting": row["Setting"],
        "split": row["split"],
        "use_coreset": row["use_coreset"],
        "coreset_method": row["coreset_method"],
        "coreset_pct": row["coreset_pct"],
        "Forget ROUGE": row["Forget ROUGE"],
        "Forget Effectiveness": row["Forget Effectiveness"],
        "Retain ROUGE": row["Retain ROUGE"],
        "Model Utility": row["Model Utility"],
        "Model Utility Retain": row["Model Utility Retain"],
        "Untargeted Forget Efficacy": row["Untargeted Forget Efficacy"],
        "Targeted Forget Efficacy": row["Targeted Forget Efficacy"],
    }
    for row in results.values()
])

details_path = output_dir / "forget_effectiveness_comparison_details.csv"
details.to_csv(details_path, index=False)

# 保存导师要求的两组对比差值
compare_pairs = [
    ("forget10_10pct", "forget01_full", "forget10 10% coreset vs forget01 full"),
    ("forget10_50pct", "forget05_full", "forget10 50% coreset vs forget05 full"),
]

diff_rows = []
for a, b, title in compare_pairs:
    row_a = results[a]
    row_b = results[b]

    diff_rows.append({
        "Comparison": title,
        "A_Setting": a,
        "B_Setting": b,
        "A_Forget Effectiveness": row_a["Forget Effectiveness"],
        "B_Forget Effectiveness": row_b["Forget Effectiveness"],
        "Delta_Forget Effectiveness": row_a["Forget Effectiveness"] - row_b["Forget Effectiveness"],
        "A_Model Utility": row_a["Model Utility"],
        "B_Model Utility": row_b["Model Utility"],
        "Delta_Model Utility": row_a["Model Utility"] - row_b["Model Utility"],
        "A_Retain ROUGE": row_a["Retain ROUGE"],
        "B_Retain ROUGE": row_b["Retain ROUGE"],
        "Delta_Retain ROUGE": row_a["Retain ROUGE"] - row_b["Retain ROUGE"],
        "A_Forget ROUGE": row_a["Forget ROUGE"],
        "B_Forget ROUGE": row_b["Forget ROUGE"],
        "Delta_Forget ROUGE": row_a["Forget ROUGE"] - row_b["Forget ROUGE"],
    })

diff_df = pd.DataFrame(diff_rows)
diff_path = output_dir / "forget_effectiveness_comparison_diff.csv"
diff_df.to_csv(diff_path, index=False)

print(f"Saved details to: {details_path}")
print(f"Saved diffs to: {diff_path}")
