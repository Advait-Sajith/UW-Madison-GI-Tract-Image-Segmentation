import pandas as pd 
import gc

from monai.utils.misc import set_determinism
from typing import Literal

from src import dataset, config, transforms, metrics
from scripts import train


def augmentation_ablation(df: pd.DataFrame):
    for aug in transforms.AUG_REGISTRY:
        set_determinism(seed=config.SEED)
        ablation_transform, isval = transforms.get_ablation_transforms(aug)
        if isval:
            train_loader, val_loader = dataset.get_dataloaders(df, fold=0, train_transform=ablation_transform, val_transform=ablation_transform)
        else:
            train_loader, val_loader = dataset.get_dataloaders(df, fold=0, train_transform=ablation_transform)
        train.main(
            augmentation_ablation=True,
            ablation_train_loader=train_loader, 
            ablation_val_loader=val_loader,
            ablation_aug=aug,
            group_name="augmentation_ablation"
            )
        del train_loader, val_loader
        gc.collect()

def loss_ablation():
    for loss_fn in metrics.LOSS_REGISTRY:
        set_determinism(seed=config.SEED)
        train.main(
            augmentation_ablation=False,
            group_name="loss_ablation",
            ablation_loss=loss_fn
            )

def main(study: Literal["augmentation", "loss"]) -> None:
    df = pd.read_csv(config.TRAIN_FOLDS)
    if study == "augmentation":
        augmentation_ablation(df)
    elif study == "loss":
        loss_ablation()
