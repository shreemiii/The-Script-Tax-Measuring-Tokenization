"""
Generate submission-grade statistical tables for the orthography paper.
Produces:
  - token_stats_with_ci.csv/md/tex (tokenization with CI, p-values, effect sizes)
  - lm_eval_with_ci.csv/md/tex (perplexity if available)
  - robustness_summary.md
  - Consistent numbers_to_quote.json
"""
import os
import sys
import argparse
import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def bootstrap_ci(data, n_boot=1000, conf=0.95, seed=42):
    """Compute bootstrap confidence interval for the mean."""
    np.random.seed(seed)
    boot_means = [np.mean(np.random.choice(data, size=len(data), replace=True)) for _ in range(n_boot)]
    alpha = (1 - conf) / 2
    return np.percentile(boot_means, [alpha*100, (1-alpha)*100])

def cohens_d_paired(x, y):
    """Compute paired Cohen's d."""
    diff = x - y
    return np.mean(diff) / np.std(diff, ddof=1)

def holm_correction(p_values):
    """Apply Holm-Bonferroni correction."""
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    corrected = np.zeros(n)
    for rank, idx in enumerate(sorted_idx):
        corrected[idx] = min(1.0, p_values[idx] * (n - rank))
    # Ensure monotonicity
    for i in range(1, n):
        if corrected[sorted_idx[i]] < corrected[sorted_idx[i-1]]:
            corrected[sorted_idx[i]] = corrected[sorted_idx[i-1]]
    return corrected

def compute_paired_stats(gur_values, sha_values, metric_name, n_boot=1000):
    """Compute comprehensive paired statistics."""
    diff = sha_values - gur_values
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    
    # Bootstrap CI for mean difference
    ci_low, ci_high = bootstrap_ci(diff, n_boot=n_boot)
    
    # Normality test
    if len(diff) > 5000:
        # Use random sample for Shapiro-Wilk (limit of 5000)
        sample_diff = np.random.choice(diff, size=5000, replace=False)
        _, norm_p = stats.shapiro(sample_diff)
    else:
        _, norm_p = stats.shapiro(diff)
    
    # Choose test based on normality
    if norm_p > 0.05:
        # Normal: paired t-test
        t_stat, p_value = stats.ttest_rel(sha_values, gur_values)
        test_name = "Paired t-test"
    else:
        # Non-normal: Wilcoxon signed-rank
        stat, p_value = stats.wilcoxon(sha_values, gur_values)
        test_name = "Wilcoxon"
    
    # Cohen's d
    d = cohens_d_paired(sha_values, gur_values)
    
    return {
        'metric': metric_name,
        'gur_mean': np.mean(gur_values),
        'gur_sd': np.std(gur_values, ddof=1),
        'sha_mean': np.mean(sha_values),
        'sha_sd': np.std(sha_values, ddof=1),
        'mean_diff': mean_diff,
        'ci_95_low': ci_low,
        'ci_95_high': ci_high,
        'test': test_name,
        'p_raw': p_value,
        'cohens_d': d
    }

def generate_tokenization_stats(run_dir, n_boot=1000):
    """Generate tokenization statistics with CI and p-values."""
    per_sent_path = os.path.join(run_dir, "tables", "per_sentence_stats.csv")
    if not os.path.exists(per_sent_path):
        print(f"Error: {per_sent_path} not found")
        return None
    
    df = pd.read_csv(per_sent_path)
    
    results = []
    models = df['model'].unique()
    
    for model in models:
        model_df = df[df['model'] == model]
        
        # Get paired data by sentence id
        gur_df = model_df[model_df['script'] == 'gurmukhi'].sort_values('id')
        sha_df = model_df[model_df['script'] == 'shahmukhi'].sort_values('id')
        
        # Ensure alignment
        common_ids = set(gur_df['id']) & set(sha_df['id'])
        gur_df = gur_df[gur_df['id'].isin(common_ids)].sort_values('id')
        sha_df = sha_df[sha_df['id'].isin(common_ids)].sort_values('id')
        
        # Fertility stats
        fert_stats = compute_paired_stats(
            gur_df['fertility'].values, 
            sha_df['fertility'].values,
            f"{model.split('/')[-1]}:fertility",
            n_boot
        )
        fert_stats['model'] = model
        results.append(fert_stats)
        
        # Fragmentation stats
        frag_stats = compute_paired_stats(
            gur_df['frag_ratio'].values,
            sha_df['frag_ratio'].values, 
            f"{model.split('/')[-1]}:frag_ratio",
            n_boot
        )
        frag_stats['model'] = model
        results.append(frag_stats)
    
    results_df = pd.DataFrame(results)
    
    # Apply Holm correction
    results_df['p_holm'] = holm_correction(results_df['p_raw'].values)
    
    return results_df

def generate_lm_stats(run_dir, n_boot=1000):
    """Generate LM evaluation statistics with CI and p-values."""
    lm_path = os.path.join(run_dir, "tables", "lm_eval_results.csv")
    if not os.path.exists(lm_path):
        print(f"Warning: {lm_path} not found - skipping LM stats")
        return None
    
    df = pd.read_csv(lm_path)
    
    results = []
    models = df['model'].unique()
    
    for model in models:
        model_df = df[df['model'] == model]
        
        ppl_stats = compute_paired_stats(
            model_df['ppl_gur'].values,
            model_df['ppl_sha'].values,
            f"{model.split('/')[-1]}:perplexity",
            n_boot
        )
        ppl_stats['model'] = model
        results.append(ppl_stats)
        
        loss_stats = compute_paired_stats(
            model_df['loss_gur'].values,
            model_df['loss_sha'].values,
            f"{model.split('/')[-1]}:loss",
            n_boot
        )
        loss_stats['model'] = model
        results.append(loss_stats)
    
    results_df = pd.DataFrame(results)
    results_df['p_holm'] = holm_correction(results_df['p_raw'].values)
    
    return results_df

def export_results(df, base_path, name):
    """Export results to CSV, MD, and TEX."""
    os.makedirs(base_path, exist_ok=True)
    
    # CSV
    df.to_csv(os.path.join(base_path, f"{name}.csv"), index=False)
    
    # MD with formatted numbers
    df_fmt = df.copy()
    for col in ['gur_mean', 'gur_sd', 'sha_mean', 'sha_sd', 'mean_diff', 'ci_95_low', 'ci_95_high', 'cohens_d']:
        if col in df_fmt.columns:
            df_fmt[col] = df_fmt[col].apply(lambda x: f"{x:.3f}" if pd.notnull(x) else "")
    for col in ['p_raw', 'p_holm']:
        if col in df_fmt.columns:
            df_fmt[col] = df_fmt[col].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")
    
    with open(os.path.join(base_path, f"{name}.md"), 'w') as f:
        f.write(f"# {name.replace('_', ' ').title()}\n\n")
        f.write(df_fmt.to_markdown(index=False))
        f.write("\n\n**Notes:**\n")
        f.write("- CI = 95% Bootstrap Confidence Interval (1000 iterations)\n")
        f.write("- Cohen's d: small=0.2, medium=0.5, large=0.8\n")
        f.write("- p_holm = Holm-Bonferroni corrected p-value\n")
    
    # LaTeX
    with open(os.path.join(base_path, f"{name}.tex"), 'w') as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write(f"\\caption{{{name.replace('_', ' ').title()}}}\n")
        f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        f.write("Model & Gur Mean & Sha Mean & $\\Delta$ & 95\\% CI & $p$ & $d$ \\\\\n\\midrule\n")
        for _, row in df.iterrows():
            p_str = f"{row['p_holm']:.2e}" if row['p_holm'] < 0.001 else f"{row['p_holm']:.3f}"
            f.write(f"{row['metric']} & {row['gur_mean']:.2f} & {row['sha_mean']:.2f} & ")
            f.write(f"{row['mean_diff']:+.2f} & [{row['ci_95_low']:.2f}, {row['ci_95_high']:.2f}] & ")
            f.write(f"{p_str} & {row['cohens_d']:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

def generate_robustness_summary(run_dir):
    """Generate robustness summary from transliteration quality data."""
    translit_path = os.path.join(run_dir, "01b_translit_quality", "translit_summary.csv")
    
    content = "# Robustness Summary\n\n"
    
    if os.path.exists(translit_path):
        translit_df = pd.read_csv(translit_path)
        content += "## Transliteration Quality\n\n"
        content += f"- Mean CER: {translit_df['mean_cer'].values[0]:.4f}\n"
        content += f"- Median CER: {translit_df['median_cer'].values[0]:.4f}\n"
        content += f"- Flagged (>threshold): {translit_df['percent_flagged'].values[0]:.1f}%\n\n"
        
        content += "> **Note:** High CER indicates transliteration artifacts. "
        content += "Results should be interpreted with caution for sentence pairs with CER > 0.1.\n\n"
    else:
        content += "Transliteration quality data not available.\n\n"
    
    return content

def compute_consistent_averages(run_dir):
    """Compute consistent averages using METHOD A: per-model then average."""
    per_sent_path = os.path.join(run_dir, "tables", "per_sentence_stats.csv")
    if not os.path.exists(per_sent_path):
        return {}
    
    df = pd.read_csv(per_sent_path)
    
    # Method A: Average fertility per model, then average across models
    model_diffs = []
    for model in df['model'].unique():
        model_df = df[df['model'] == model]
        gur_mean = model_df[model_df['script'] == 'gurmukhi']['fertility'].mean()
        sha_mean = model_df[model_df['script'] == 'shahmukhi']['fertility'].mean()
        model_diffs.append(sha_mean - gur_mean)
    
    avg_fertility_diff = np.mean(model_diffs)
    
    # Method B alternative for comparison
    gur_all = df[df['script'] == 'gurmukhi']['fertility'].mean()
    sha_all = df[df['script'] == 'shahmukhi']['fertility'].mean()
    pooled_diff = sha_all - gur_all
    
    return {
        'avg_fertility_diff_methodA_unweighted': round(avg_fertility_diff, 4),
        'avg_fertility_diff_methodB_pooled': round(pooled_diff, 4),
        'method_used': 'A (per-model, then averaged)',
        'n_sentences': len(df['id'].unique()),
        'n_models': len(df['model'].unique())
    }

def main(run_dir):
    print(f"Generating submission-grade statistics for {run_dir}...")
    
    tables_dir = os.path.join(run_dir, "tables")
    assets_dir = os.path.join("paper_assets", os.path.basename(run_dir))
    
    # 1. Tokenization stats
    print("Computing tokenization statistics...")
    tok_stats = generate_tokenization_stats(run_dir, n_boot=1000)
    if tok_stats is not None:
        export_results(tok_stats, tables_dir, "token_stats_with_ci")
        export_results(tok_stats, assets_dir, "token_stats_with_ci")
        print(f"  Saved token_stats_with_ci to {tables_dir} and {assets_dir}")
    
    # 2. LM stats
    print("Computing LM statistics...")
    lm_stats = generate_lm_stats(run_dir, n_boot=1000)
    if lm_stats is not None:
        export_results(lm_stats, tables_dir, "lm_eval_with_ci")
        export_results(lm_stats, assets_dir, "lm_eval_with_ci")
        print(f"  Saved lm_eval_with_ci to {tables_dir} and {assets_dir}")
    
    # 3. Robustness summary
    print("Generating robustness summary...")
    robustness = generate_robustness_summary(run_dir)
    with open(os.path.join(run_dir, "robustness_summary.md"), 'w') as f:
        f.write(robustness)
    print(f"  Saved robustness_summary.md to {run_dir}")
    
    # 4. Consistent numbers
    print("Computing consistent averages...")
    numbers = compute_consistent_averages(run_dir)
    
    # Add LM numbers if available
    if lm_stats is not None:
        ppl_rows = lm_stats[lm_stats['metric'].str.contains('perplexity')]
        if len(ppl_rows) > 0:
            numbers['avg_ppl_diff'] = round(ppl_rows['mean_diff'].mean(), 4)
    
    import json
    with open(os.path.join(assets_dir, "numbers_to_quote.json"), 'w') as f:
        json.dump(numbers, f, indent=4)
    print(f"  Saved numbers_to_quote.json to {assets_dir}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY OF KEY NUMBERS (for paper)")
    print("="*60)
    print(f"Average Fertility Increase (Sha - Gur): +{numbers.get('avg_fertility_diff_methodA_unweighted', 'N/A'):.3f} tokens/word")
    print(f"  Method: {numbers.get('method_used', 'N/A')}")
    print(f"  N sentences: {numbers.get('n_sentences', 'N/A')}")
    print(f"  N models: {numbers.get('n_models', 'N/A')}")
    if 'avg_ppl_diff' in numbers:
        print(f"Average Perplexity Difference: {numbers['avg_ppl_diff']:+.2f}")
    print("="*60)
    
    return numbers

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, default="outputs/20251229_103719")
    args = parser.parse_args()
    main(args.run_dir)
