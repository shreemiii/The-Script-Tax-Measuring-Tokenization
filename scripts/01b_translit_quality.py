import os
import argparse
import pandas as pd
import numpy as np
import jiwer
from src.utils import setup_logging, load_config, set_seed, log_sys_info, get_timestamped_dir, save_resolved_config
from src.transliteration import gurmukhi_to_shahmukhi
import logging
from tqdm import tqdm

# Mock reverse transliteration for the round-trip check
def shahmukhi_to_gurmukhi(text: str) -> str:
    from indic_transliteration.sanscript import transliterate
    try:
        return transliterate(text, 'urdu', 'gurmukhi')
    except:
        return text 

def main(config_path, output_root=None):
    config = load_config(config_path)
    set_seed(config['seed'])
    
    if output_root is None:
        output_root = get_timestamped_dir()
    
    stage_dir = os.path.join(output_root, "01b_translit_quality")
    os.makedirs(stage_dir, exist_ok=True)
    
    log_file = os.path.join(stage_dir, "run.log")
    setup_logging(log_file)
    logger = logging.getLogger(__name__)
    log_sys_info(logger)
    save_resolved_config(config, stage_dir)
    
    logger.info("Starting transliteration quality check (Round-trip)...")
    
    df_path = "data/processed/paired_punjabi.csv"
    if not os.path.exists(df_path):
        logger.error(f"Dataset not found at {df_path}")
        return
        
    df = pd.read_csv(df_path)
    sample_size = config.get('robustness', {}).get('translit_sample_size', 200)
    df_sample = df.sample(n=min(len(df), sample_size), random_state=config['seed']).copy()
    
    results = []
    cer_threshold = config.get('robustness', {}).get('cer_threshold', 0.05)
    
    for idx, row in tqdm(df_sample.iterrows(), total=len(df_sample)):
        orig = str(row['gurmukhi'])
        trans = str(row['shahmukhi'])
        round_trip = shahmukhi_to_gurmukhi(trans)
        
        cer = jiwer.cer(orig, round_trip)
        wer = jiwer.wer(orig, round_trip)
        
        results.append({
            'id': idx,
            'original_A': orig,
            'translit_B': trans,
            'roundtrip_A': round_trip,
            'cer': cer,
            'wer': wer,
            'flagged': cer > cer_threshold
        })
        
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(stage_dir, "translit_quality_samples.csv"), index=False)
    
    summary = {
        'mean_cer': res_df['cer'].mean(),
        'median_cer': res_df['cer'].median(),
        'mean_wer': res_df['wer'].mean(),
        'percent_flagged': res_df['flagged'].mean() * 100
    }
    
    logger.info(f"Quality Stats: {summary}")
    pd.DataFrame([summary]).to_csv(os.path.join(stage_dir, "translit_summary.csv"), index=False)
    
    if config.get('robustness', {}).get('filter_noisy_translit', False):
        logger.info(f"Filtering dataset with CER threshold {cer_threshold}...")
        df['round_trip'] = df['shahmukhi'].apply(lambda x: shahmukhi_to_gurmukhi(str(x)))
        df['cer_val'] = df.apply(lambda r: jiwer.cer(str(r['gurmukhi']), str(r['round_trip'])), axis=1)
        df_filtered = df[df['cer_val'] <= cer_threshold]
        
        filtered_path = "data/processed/paired_punjabi_filtered.csv"
        df_filtered.to_csv(filtered_path, index=False)
        logger.info(f"Saved filtered dataset ({len(df_filtered)} sentences) to {filtered_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.output_root)
