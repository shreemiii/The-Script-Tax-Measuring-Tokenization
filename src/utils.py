import os
import logging
import yaml
import torch
import random
import numpy as np
import sys
import platform
from datetime import datetime
import json

def setup_logging(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Reset logging handlers to avoid duplicates
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def save_resolved_config(config, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "resolved_config.yaml"), 'w') as f:
        yaml.dump(config, f)

def log_sys_info(logger):
    info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    logger.info("--- System Environment Information ---")
    for k, v in info.items():
        logger.info(f"{k}: {v}")
    return info

def get_timestamped_dir(base_dir="outputs"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(base_dir, ts)
    os.makedirs(path, exist_ok=True)
    return path

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
