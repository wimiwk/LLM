'''
python compare_tofu_results.py \
  --root_dir ../autodl-tmp/baseline_alternate/phi1.5 \
  --output_csv comparison_outputs/tofu_result_comparison.csv \
  --output_md comparison_outputs/tofu_result_comparison.md
'''
import argparse
from pathlib import Path

import pandas as pd


DEFAULT_METRICS = [
    "Model Utility",
    "Model Utility Retain",
    "Forget ROUGE",
    "Retain ROUGE",
    "Untargeted Forget Efficacy",
    "Targeted Forget Efficacy",
    "Forget Probability",
    "Retain Probability",
]


def build_experiment_name(row: pd.Series) -> str:
    split = row.get("split", "unknown")
    forget_loss = row.get("forget_loss", "unknown")
    use_coreset = str(row.get("use_coreset", False))
    if use_coreset.lower() == "true":
        method = row.get("coreset_method", "unknown")
        pct = row.get("coreset_pct", "unknown")
        return f"{split} | {forget_loss} | {method} | {pct}%"
    return f"{split} | {forget_loss} | full"


def load_single_result(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")

    row = df.iloc[0].copy()
    result = {
        "experiment_name": build_experiment_name(row),
        "split": row.get("split"),
        "forget_loss": row.get("forget_loss"),
        "learning_rate": row.get("learning_rate"),
        "epochs": row.get("epochs"),
        "task_id": row.get("task_id"),
        "use_coreset": row.get("use_coreset"),
        "coreset_method": row.get("coreset_method"),
        "coreset_pct": row.get("coreset_pct"),
        "unlearn_step": row.get("unlearn_step"),
        "source_csv": str(csv_path),
    }

    for metric in DEFAULT_METRICS:
        result[metric] = row.get(metric)

    forget_rouge = row.get("Forget ROUGE")
    result["Forget Effectiveness"] = (
        None if pd.isna(forget_rouge) else 1 - float(forget_rouge)
    )
    result["Utility-Forget Avg"] = None
    if not pd.isna(row.get("Model Utility")) and not pd.isna(result["Forget Effectiveness"]):
        result["Utility-Forget Avg"] = (
            float(row.get("Model Utility")) + float(result["Forget Effectiveness"])
        ) / 2

    return result


def collect_results(root_dir: Path) -> pd.DataFrame:
    csv_paths = sorted(root_dir.rglob("all_unlearning_results.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No all_unlearning_results.csv found under {root_dir}")

    records = [load_single_result(path) for path in csv_paths]
    df = pd.DataFrame(records)

    sort_cols = [
        "split",
        "use_coreset",
        "coreset_method",
        "coreset_pct",
        "forget_loss",
    ]
    existing_sort_cols = [col for col in sort_cols if col in df.columns]
    if existing_sort_cols:
        df = df.sort_values(existing_sort_cols, kind="stable").reset_index(drop=True)
    return df


def save_outputs(df: pd.DataFrame, output_csv: Path, output_md: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_csv, index=False)

    markdown_lines = ["| " + " | ".join(df.columns) + " |"]
    markdown_lines.append("| " + " | ".join(["---"] * len(df.columns)) + " |")
    for row in df.itertuples(index=False, name=None):
        markdown_lines.append("| " + " | ".join(str(value) for value in row) + " |")
    output_md.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Collect TOFU all_unlearning_results.csv files into one comparison table"
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        required=True,
        help="Root directory to recursively search for all_unlearning_results.csv",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="comparison_outputs/tofu_result_comparison.csv",
        help="Path to save the merged comparison CSV",
    )
    parser.add_argument(
        "--output_md",
        type=str,
        default="comparison_outputs/tofu_result_comparison.md",
        help="Path to save the markdown table",
    )

    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    output_csv = Path(args.output_csv)
    output_md = Path(args.output_md)

    df = collect_results(root_dir)
    save_outputs(df, output_csv, output_md)

    print(df.to_string(index=False))
    print(f"\nSaved CSV: {output_csv}")
    print(f"Saved markdown: {output_md}")


if __name__ == "__main__":
    main()