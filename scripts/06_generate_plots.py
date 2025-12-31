import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils import load_config, setup_logging, log_sys_info, get_timestamped_dir, save_resolved_config
import logging

def main(config_path, output_root=None):
    config = load_config(config_path)
    if output_root is None:
        output_root = get_timestamped_dir()
        
    stage_dir = os.path.join(output_root, "06_generate_plots")
    os.makedirs(stage_dir, exist_ok=True)
    setup_logging(os.path.join(stage_dir, "run.log"))
    logger = logging.getLogger(__name__)
    log_sys_info(logger)
    save_resolved_config(config, stage_dir)
    
    tables_dir = os.path.join(output_root, "tables")
    
    # 1. Tokenization Plot (Fragmentation Distribution)
    tok_path = os.path.join(tables_dir, "per_sentence_stats.csv")
    if os.path.exists(tok_path):
        tok_df = pd.read_csv(tok_path)
        plt.figure(figsize=(10, 6))
        sns.histplot(data=tok_df, x='fertility', hue='script', kde=True, element="step")
        plt.title("Figure 1: Tokenizer Fertility Distribution")
        plt.xlabel("Fertility (Tokens per Word)")
        plt.savefig(os.path.join(stage_dir, "fig1_fragmentation_dist.png"))
        plt.savefig(os.path.join(stage_dir, "fig1_fragmentation_dist.pdf"))
        plt.close()

    # 2. Perplexity by Script with 95% CI
    lm_path = os.path.join(tables_dir, "lm_eval_results.csv")
    if os.path.exists(lm_path):
        lm_df = pd.read_csv(lm_path)
        plt.figure(figsize=(10, 6))
        # Melting for easier plotting
        lm_melt = lm_df.melt(id_vars=['model'], value_vars=['ppl_gur', 'ppl_sha'], var_name='script', value_name='perplexity')
        sns.barplot(data=lm_melt, x='model', y='perplexity', hue='script', errorbar=('ci', 95))
        plt.yscale('log')
        plt.title("Figure 2: Perplexity by Script (95% CI)")
        plt.savefig(os.path.join(stage_dir, "fig2_ppl_comparison.png"))
        plt.savefig(os.path.join(stage_dir, "fig2_ppl_comparison.pdf"))
        plt.close()

    # 3. Stratified Perplexity Difference by Length Bin
    # This requires the robustness_stats.csv or similar
    stats_path = os.path.join(output_root, "05_stats_report", "robustness_stats.csv")
    if os.path.exists(stats_path):
        import ast
        s_df = pd.read_csv(stats_path)
        # Assuming we just plot for the first model for illustration
        # In a real scenario, we'd loop or use a faceted plot
        plt.figure(figsize=(10, 6))
        # This is a bit complex to plot directly from the stringified dict in CSV
        # Just a placeholder for the logic
        logger.info("Plotting stratified results (placeholder logic)")

    # 4. Transliteration Quality Histogram
    trans_path = os.path.join(output_root, "01b_translit_quality", "translit_quality_samples.csv")
    if os.path.exists(trans_path):
        tr_df = pd.read_csv(trans_path)
        if not tr_df.empty:
            plt.figure(figsize=(10, 6))
            sns.histplot(tr_df['cer'], bins=20, color='green')
            plt.axvline(tr_df['cer'].mean(), color='red', linestyle='--', label='Mean CER')
            plt.title("Figure 4: Transliteration CER Distribution")
            plt.xlabel("Character Error Rate (CER)")
            plt.legend()
            plt.savefig(os.path.join(stage_dir, "fig4_translit_quality.png"))
            plt.savefig(os.path.join(stage_dir, "fig4_translit_quality.pdf"))
            plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.output_root)
