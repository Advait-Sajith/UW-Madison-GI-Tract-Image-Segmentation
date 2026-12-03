import argparse

from pathlib import Path

from src import config
def get_paths() -> Path:
    parser = argparse.ArgumentParser(description="Enter paths for train and test directories")
    parser.add_argument("--train-dir", type=Path, default=config.TRAIN)
    args, _ = parser.parse_known_args()
    return args.train_dir
