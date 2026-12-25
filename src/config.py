import os
import argparse
import torch
import wandb

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FOLDS = 5
SEED = 42

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

def get_paths() -> tuple[Path, Path, Path, Path]:
    parser = argparse.ArgumentParser(description="Enter paths")
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "train",
    )
    parser.add_argument(
        "--train-folds-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "train_folds.csv",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "model",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "test",
    )
    args, _ = parser.parse_known_args()
    return args.train_dir, args.train_folds_dir, args.checkpoint_dir, args.test_dir


IS_KAGGLE = Path("/kaggle/working").exists()
if IS_KAGGLE:
    TRAIN = Path("/kaggle/input/competitions/uw-madison-gi-tract-image-segmentation/train")
    TEST = Path("/kaggle/input/competitions/uw-madison-gi-tract-image-segmentation/test")
    TRAIN_FOLDS = Path("/kaggle/input/datasets/advaitsajith1/uw-madison-train-folds/train_folds.csv")
    CHECKPOINT_PATH = Path("/kaggle/input/models/advaitsajith1/baseline-fold0/pytorch/default/2/best_fold_0.pth")
else:
    TRAIN, TRAIN_FOLDS, CHECKPOINT_PATH, TEST = get_paths() 


DATA_DIR = TRAIN.parent
IMG_HEIGHT = 320
IMG_WIDTH = 384

BACKBONE = "efficientnet-b0"
IN_CHANNELS = 5
OUT_CHANNELS = 3
CONVDIMS = 2
BATCH_SIZE = 128
NUM_WORKERS = 2
PREFETCH_FACTOR = 1

LR = 1e-3
WEIGHT_DECAY = 1e-2
EPOCHS = 15
ETA_MIN = 1e-6
COMP_THRESHOLD = 0.5