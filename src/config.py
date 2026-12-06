import os
import argparse

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def get_paths() -> Path:
    parser = argparse.ArgumentParser(description="Enter paths for train directories")
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "train",
    )
    args, _ = parser.parse_known_args()
    return args.train_dir


IS_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
if IS_KAGGLE:
    TRAIN = Path("/kaggle/input/competitions/uw-madison-gi-tract-image-segmentation/train")
else:
    TRAIN = get_paths()

DATA_DIR = TRAIN.parent
ENCODER_NAME = "efficientnet-b0"
IN_CHANNELS = 5
OUT_CHANNELS = 3
CONVDIMS = 2