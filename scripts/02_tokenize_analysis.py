import os
import argparse
import pandas as pd
import numpy as np
from transformers import AutoTokenizer
from src.utils import setup_logging, load_config, log_sys_info, get_timestamped_dir
import logging
from tqdm import tqdm

def get_entropy(tokens):
    from collections import Counter
    counts = Counter(tokens)
    probs = [c/len(tokens) for c in counts.values()]
    return -sum(p * np.log2(p) for p in probs)

def main(config_path, output_root=None):
    config = load_config(config_path)
    if output_root is None:
        output_root = get_timestamped_dir()
    
    stage_dir = os.path.join(output_root, "02_tokenize_analysis")
    os.makedirs(stage_dir, exist_ok=True)
    
    log_file = os.path.join(stage_dir, "run.log")
    setup_logging(log_file)
    logger = logging.getLogger(__name__)
    log_sys_info(logger)
    
    test_path = "data/splits/test.csv"
    if not os.path.exists(test_path):
        logger.error(f"Test split not found at {test_path}")
        return
    
    df = pd.read_csv(test_path)
    results = []
    per_sentence_stats = []

    for model_name in config['models']:
        logger.info(f"Analyzing tokenizer: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        for script in ['gurmukhi', 'shahmukhi']:
            stats = []
            all_tokens = []
            for idx, text in tqdm(df[script].items(), total=len(df), desc=f"{model_name}-{script}"):
                text_str = str(text)
                tokens = tokenizer.tokenize(text_str)
                n_tokens = len(tokens)
                n_words = len(text_str.split())
                n_chars = len(text_str)
                
                # Non-letter ratio (punctuation, numerals, etc.)
                import re
                non_letters = len(re.findall(r'[^\w\s]', text_str))
                nl_ratio = non_letters / max(1, n_chars)
                
                stat_entry = {
                    'model': model_name,
                    'script': script,
                    'id': idx,
                    'n_tokens': n_tokens,
                    'fertility': n_tokens / max(1, n_words),
                    'frag_ratio': n_tokens / max(1, n_chars),
                    'length': n_chars,
                    'non_letter_ratio': nl_ratio
                }
                stats.append(stat_entry)
                per_sentence_stats.append(stat_entry)
                all_tokens.extend(tokens)
            
            summary = pd.DataFrame(stats).mean(numeric_only=True).to_dict()
            summary['model'] = model_name
            summary['script'] = script
            summary['vocab_entropy'] = get_entropy(all_tokens)
            results.append(summary)

    res_df = pd.DataFrame(results)
    # Ensure tables go to a global location but for smoke test we prefer run_dir/tables
    tables_dir = os.path.join(output_root, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    
    output_path = os.path.join(tables_dir, "tokenization_stats.csv")
    res_df.to_csv(output_path, index=False)
    
    # Save per-sentence stats for regression
    per_sent_df = pd.DataFrame(per_sentence_stats)
    per_sent_df.to_csv(os.path.join(tables_dir, "per_sentence_stats.csv"), index=False)
    
    logger.info(f"Tokenization analysis completed. Results saved to {tables_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.output_root)
