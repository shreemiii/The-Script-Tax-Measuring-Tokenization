import os
import argparse
import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests
from src.utils import setup_logging, load_config, log_sys_info, get_timestamped_dir, save_resolved_config
from src.stats_utils import fit_ols_robustness, get_stratified_bins
import logging

def compute_cohen_d_paired(x, y):
    diff = x - y
    if np.std(diff, ddof=1) == 0: return 0.0
    return np.mean(diff) / np.std(diff, ddof=1)

def bootstrap_ci(x, y, func=np.mean, iterations=1000):
    if len(x) == 0: return [0.0, 0.0]
    diffs = []
    for _ in range(iterations):
        idx = np.random.choice(len(x), len(x), replace=True)
        diffs.append(func(x[idx]) - func(y[idx]))
    return np.percentile(diffs, [2.5, 97.5])

def run_paired_test(x, y, alpha=0.05):
    diff = x - y
    if len(diff) < 3: return "N/A", 1.0, 1.0
    # Use first 5000 for Shapiro
    _, p_shapiro = stats.shapiro(diff[:min(5000, len(diff))])
    if p_shapiro > alpha:
        t_stat, p_val = stats.ttest_rel(x, y)
        test_type = "Paired T-test"
    else:
        try:
            t_stat, p_val = stats.wilcoxon(x, y)
            test_type = "Wilcoxon"
        except: # Handle edge cases where x and y are identical
            test_type = "N/A"
            p_val = 1.0
    return test_type, p_val, p_shapiro

def main(config_path, output_root=None):
    config = load_config(config_path)
    if output_root is None: output_root = get_timestamped_dir()
    stage_dir = os.path.join(output_root, "05_stats_report")
    os.makedirs(stage_dir, exist_ok=True)
    setup_logging(os.path.join(stage_dir, "run.log"))
    logger = logging.getLogger(__name__)
    log_sys_info(logger)
    save_resolved_config(config, stage_dir)
    
    alpha = config.get('alpha', 0.05)
    boot_iter = config.get('bootstrap_iterations', 1000)
    
    tables_dir = os.path.join(output_root, "tables")
    lm_results_path = os.path.join(tables_dir, "lm_eval_results.csv")
    tok_results_path = os.path.join(tables_dir, "tokenization_stats.csv")
    
    if not os.path.exists(lm_results_path):
        logger.error(f"LM results not found at {lm_results_path}")
        return
        
    lm_results = pd.read_csv(lm_results_path)
    
    per_sent_path = os.path.join(tables_dir, "per_sentence_stats.csv")
    if not os.path.exists(per_sent_path):
        logger.warning(f"Per-sentence stats not found for stratification. Skipping regression.")
        df_full = lm_results
    else:
        df_sent = pd.read_csv(per_sent_path)
        # We need to reshape df_sent to have ppl_gur/ppl_sha
        # Actually df_sent has fertility, length etc per (model, script, id)
        # We need to merge them correctly.
        df_full = lm_results # Fallback join logic needed if detailed confound control is required
        # For smoke test, we'll use a simplified merge if possible or just use lm_results
        if 'id' in df_sent.columns and 'id' in lm_results.columns:
            # Pivot df_sent to have script-specific columns
            df_pivot = df_sent.pivot(index=['model', 'id'], columns='script', values=['fertility', 'length', 'non_letter_ratio'])
            df_pivot.columns = [f'{c[0]}_{c[1]}' for c in df_pivot.columns]
            df_pivot = df_pivot.reset_index()
            df_full = pd.merge(lm_results, df_pivot, on=['model', 'id'])

    hypotheses = []
    for model_name in df_full['model'].unique():
        m_df = df_full[df_full['model'] == model_name]
        x, y = m_df['ppl_gur'].values, m_df['ppl_sha'].values
        t_type, p_val, p_shap = run_paired_test(x, y, alpha)
        
        # Stratification by Length
        strat_results = []
        if 'length_gur' in m_df.columns:
            m_df['length_bin'] = get_stratified_bins(m_df, 'length_gur', n_bins=config.get('robustness', {}).get('stratification_bins', 3))
            for bin_val in m_df['length_bin'].unique():
                bin_df = m_df[m_df['length_bin'] == bin_val]
                _, bin_p, _ = run_paired_test(bin_df['ppl_gur'].values, bin_df['ppl_sha'].values, alpha)
                strat_results.append({'bin': str(bin_val), 'p': bin_p})
            
        hypotheses.append({
            'model': model_name,
            'p_raw': p_val,
            'test_type': t_type,
            'cohen_d': compute_cohen_d_paired(x, y),
            'mean_diff_ci': bootstrap_ci(x, y, np.mean, boot_iter),
            'stratified_length': str(strat_results)
        })

    # Regression Analysis
    if 'length_gur' in df_full.columns:
        logger.info("Running OLS Regression for script effect controlling for length/frag...")
        df_full['ppl_diff'] = df_full['ppl_sha'] - df_full['ppl_gur']
        reg_results = fit_ols_robustness(df_full, 'ppl_diff', ['length_gur', 'fertility_gur', 'non_letter_ratio'])
        with open(os.path.join(stage_dir, "regression_summary.md"), "w") as f:
            f.write(reg_results.summary().as_text())
        logger.info("Regression analysis saved.")

    # Reporting (Holm-Bonferroni)
    if hypotheses:
        p_values = [h['p_raw'] for h in hypotheses]
        _, p_corr, _, _ = multipletests(p_values, alpha=alpha, method='holm')
        for i, h in enumerate(hypotheses): h['p_corrected'] = p_corr[i]
    
    report_df = pd.DataFrame(hypotheses)
    report_df.to_csv(os.path.join(stage_dir, "robustness_stats.csv"), index=False)
    logger.info(f"Report saved to {stage_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.output_root)
