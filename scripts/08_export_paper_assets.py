import os
import argparse
import shutil
import pandas as pd
import json
import glob
from pathlib import Path

def get_latest_run(output_root="outputs"):
    runs = glob.glob(os.path.join(output_root, "20*"))
    if not runs:
        return None
    return sorted(runs)[-1]

def export_table(df, base_path, name):
    df.to_csv(f"{base_path}/{name}.csv", index=False)
    df.to_markdown(f"{base_path}/{name}.md", index=False)
    df.to_latex(f"{base_path}/{name}.tex", index=False)

def main(run_dir=None):
    if run_dir is None:
        run_dir = get_latest_run()
        if not run_dir:
            print("No run directory found.")
            return

    run_id = os.path.basename(run_dir)
    asset_dir = os.path.join("paper_assets", run_id)
    os.makedirs(asset_dir, exist_ok=True)
    
    print(f"Exporting assets from {run_dir} to {asset_dir}...")

    # 1. Copy Figures
    fig_dir = os.path.join(run_dir, "06_generate_plots")
    if os.path.exists(fig_dir):
        for fig in glob.glob(os.path.join(fig_dir, "*.png")) + glob.glob(os.path.join(fig_dir, "*.pdf")):
            shutil.copy(fig, asset_dir)
            
    # 2. Export Main Tables
    tables_dir = os.path.join(run_dir, "tables")
    tables = {
        "token_stats": os.path.join(tables_dir, "tokenization_stats.csv"),
        "lm_results": os.path.join(tables_dir, "lm_eval_results.csv"),
        "robustness_stats": os.path.join(run_dir, "05_stats_report", "robustness_stats.csv"),
        "ablation_results": os.path.join(run_dir, "07_tokenizer_ablation", "ablation_tokenization.csv")
    }
    
    key_numbers = {}

    for name, path in tables.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            export_table(df, asset_dir, name)
            
            # Extract key numbers for the JSON summary
            if name == "token_stats":
                key_numbers["avg_fertility_diff"] = (df[df['script'] == 'shahmukhi']['fertility'].mean() - 
                                                     df[df['script'] == 'gurmukhi']['fertility'].mean())
            if name == "lm_results":
                key_numbers["avg_ppl_diff"] = (df['ppl_sha'].mean() - df['ppl_gur'].mean())

    # 3. Export Regression coefficients
    reg_path = os.path.join(run_dir, "05_stats_report", "regression_summary.md")
    if os.path.exists(reg_path):
        shutil.copy(reg_path, os.path.join(asset_dir, "regression_summary.md"))

    # 4. Save Numbers to Quote
    with open(os.path.join(asset_dir, "numbers_to_quote.json"), "w") as f:
        json.dump(key_numbers, f, indent=4)

    print(f"Done. Assets available in {asset_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    
    # Prioritize output_root if provided by the orchestrator
    target_dir = args.output_root if args.output_root else args.run_dir
    main(target_dir)
