import os
import argparse
import subprocess
from src.utils import get_timestamped_dir, load_config, setup_logging
import logging

def main(config_path):
    output_root = get_timestamped_dir()
    log_file = os.path.join(output_root, "pipeline_main.log")
    setup_logging(log_file)
    logger = logging.getLogger(__name__)
    
    logger.info(f"Starting pipeline. Output Root: {output_root}")
    
    stages = [
        "scripts/01_build_dataset.py",
        "scripts/01b_translit_quality.py",
        "scripts/02_tokenize_analysis.py",
        "scripts/03_lm_eval.py",
        "scripts/04_downstream_task.py",
        "scripts/05_stats_report.py",
        "scripts/07_tokenizer_ablation.py",
        "scripts/06_generate_plots.py"
    ]
    
    for stage in stages:
        stage_name = os.path.basename(stage).replace(".py", "")
        logger.info(f"--- Running Stage: {stage_name} ---")
        
        cmd = [
            "python", stage,
            "--config", config_path,
            "--output_root", output_root
        ]
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            logger.info(f"Stage {stage_name} completed successfully.")
            # Optionally log stdout/stderr if needed
            with open(os.path.join(output_root, f"{stage_name}.stdout"), "w") as f:
                f.write(result.stdout)
        except subprocess.CalledProcessError as e:
            logger.error(f"Stage {stage_name} failed with error:\n{e.stderr}")
            break
            
    logger.info("Pipeline execution finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    args = parser.parse_args()
    main(args.config)
