import os
import argparse
import pandas as pd
import sentencepiece as spm
from src.utils import setup_logging, load_config, log_sys_info, get_timestamped_dir, save_resolved_config
import logging
from tqdm import tqdm

def main(config_path, output_root=None):
    config = load_config(config_path)
    if output_root is None:
        output_root = get_timestamped_dir()
    
    stage_dir = os.path.join(output_root, "07_tokenizer_ablation")
    os.makedirs(stage_dir, exist_ok=True)
    setup_logging(os.path.join(stage_dir, "run.log"))
    logger = logging.getLogger(__name__)
    log_sys_info(logger)
    save_resolved_config(config, stage_dir)
    
    logger.info("Starting tokenizer ablation study...")
    
    # 1. Prepare Union Data for Training SP Tokenizer
    train_path = "data/splits/train.csv"
    df_train = pd.read_csv(train_path)
    
    union_text = df_train['gurmukhi'].tolist() + df_train['shahmukhi'].tolist()
    union_file = os.path.join(stage_dir, "union_train.txt")
    with open(union_file, "w", encoding="utf-8") as f:
        for line in union_text:
            f.write(str(line) + "\n")
            
    # 3. Train Shared SentencePiece Tokenizer
    vocab_size = config.get('ablation', {}).get('vocab_size', 16000)
    
    # Check lines to adjust vocab if data is tiny (for smoke testing/local files)
    num_lines = sum(1 for _ in open(union_file, 'r', encoding='utf-8'))
    if num_lines < 2000:
        logger.warning(f"Data too small ({num_lines} lines) for vocab_size={vocab_size}. Adjusting.")
        vocab_size = min(vocab_size, 1000)
        
    model_prefix = os.path.join(stage_dir, "shared_sp")
    
    try:
        spm.SentencePieceTrainer.train(
            input=union_file,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            character_coverage=0.9995,
            model_type='bpe'
        )
    except RuntimeError as e:
        logger.warning(f"SP Training failed with {vocab_size}, retrying with smaller vocab. Error: {e}")
        spm.SentencePieceTrainer.train(
            input=union_file,
            model_prefix=model_prefix,
            vocab_size=400, # Fallback for very small data
            character_coverage=0.9995,
            model_type='bpe'
        )
    
    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
    
    # 3. Evaluate Fragmentation on Test Set
    test_path = "data/splits/test.csv"
    df_test = pd.read_csv(test_path)
    
    results = []
    for script in ['gurmukhi', 'shahmukhi']:
        stats = []
        for text in tqdm(df_test[script], desc=f"SP-{script}"):
            tokens = sp.encode_as_pieces(str(text))
            n_tokens = len(tokens)
            n_words = len(str(text).split())
            stats.append({'n_tokens': n_tokens, 'fertility': n_tokens / max(1, n_words)})
            
        summary = pd.DataFrame(stats).mean().to_dict()
        summary['script'] = script
        summary['tokenizer'] = 'Shared-SP'
        results.append(summary)
        
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(stage_dir, "ablation_tokenization.csv"), index=False)
    
    # MD Table for paper
    with open(os.path.join(stage_dir, "ablation_tokenization.md"), "w") as f:
        f.write("# Shared Tokenizer Ablation Results\n\n")
        f.write(res_df.to_markdown())
        
    logger.info(f"Ablation finished. Results: {results}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--output_root", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.output_root)
