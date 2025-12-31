import os
import argparse
import torch
import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from src.utils import setup_logging, load_config, get_device, log_sys_info, get_timestamped_dir, save_resolved_config
import logging
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

def main(config_path, output_root=None):
    config = load_config(config_path)
    if output_root is None:
        output_root = get_timestamped_dir()
        
    stage_dir = os.path.join(output_root, "04_downstream_task")
    os.makedirs(stage_dir, exist_ok=True)
    
    device = get_device()
    log_file = os.path.join(stage_dir, "run.log")
    setup_logging(log_file)
    logger = logging.getLogger(__name__)
    log_sys_info(logger)
    save_resolved_config(config, stage_dir)
    
    test_path = "data/splits/test.csv"
    if not os.path.exists(test_path):
        logger.error(f"Test split not found at {test_path}")
        return
        
    df = pd.read_csv(test_path).head(100) # Smaller subset for smoke test
    
    model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    logger.info(f"Using model for sentiment: {model_name}")
    
    classifier = pipeline("sentiment-analysis", model=model_name, device=0 if torch.cuda.is_available() else -1)
    
    results = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Sentiment Task"):
        res_gur = classifier(str(row['gurmukhi']))[0]
        res_sha = classifier(str(row['shahmukhi']))[0]
        
        results.append({
            'label_gur': res_gur['label'],
            'score_gur': res_gur['score'],
            'label_sha': res_sha['label'],
            'score_sha': res_sha['score'],
            'agreement': res_gur['label'] == res_sha['label']
        })
        
    res_df = pd.DataFrame(results)
    tables_dir = os.path.join(output_root, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    
    output_path = os.path.join(tables_dir, "downstream_results.csv")
    res_df.to_csv(output_path, index=False)
    
    logger.info(f"Downstream task completed. Script agreement: {res_df['agreement'].mean():.4f}")
    logger.info(f"Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.output_root)
