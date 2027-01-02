import pandas as pd 
import gc

from monai.utils.misc import set_determinism
from typing import Literal
from monai.transforms.compose import Compose
from monai.transforms.intensity.dictionary import (
    RandAdjustContrastd,
)
from monai.transforms.spatial.dictionary import (
    RandFlipd,
    RandRotated,
)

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

def fold_zero_check_augmentation():
    augmentation1 = Compose([
        RandFlipd(keys=["images", "masks"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["images", "masks"], prob=0.5, spatial_axis=0),
        RandAdjustContrastd(keys=["images"], prob=0.5, gamma=(0.8, 1.2)),
    ])
    augmentation2 = Compose([
        RandFlipd(keys=["images", "masks"], prob=0.5, spatial_axis=1),
        RandRotated(
            keys=["images", "masks"],
            range_x=0.26,  # ~15 degrees
            prob=0.5,
            mode=("bilinear", "nearest"),
        ),
        RandAdjustContrastd(keys=["images"], prob=0.5, gamma=(0.8, 1.2)),
    ])
    df = pd.read_csv(config.TRAIN_FOLDS)

    augmentations = {
        "hflip_vflip_contrast": augmentation1,
        "hflip_rotate_contrast": augmentation2,
    }

    for name, aug in augmentations.items():
        set_determinism(seed=config.SEED)

        ops = list(transforms.get_base_transforms().transforms)
        ops[-1:-1] = aug.transforms

        train_loader, val_loader = dataset.get_dataloaders(
            df,
            fold=0,
            train_transform=Compose(ops),
        )

        train.main(
            augmentation_ablation=True,
            ablation_train_loader=train_loader,
            ablation_val_loader=val_loader,
            ablation_aug=name,
            group_name="combined_augmentation",
        )

        del train_loader, val_loader
        gc.collect()



def main(study: Literal["augmentation", "loss"]) -> None:
    df = pd.read_csv(config.TRAIN_FOLDS)
    if study == "augmentation":
        augmentation_ablation(df)
    elif study == "loss":
        loss_ablation()
