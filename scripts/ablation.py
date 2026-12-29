import pandas as pd 
import gc

from monai.utils.misc import set_determinism

from src import dataset, config, transforms
from scripts import train

def main():
    df = pd.read_csv(config.TRAIN_FOLDS)
    for aug in transforms.AUG_REGISTRY:
        set_determinism(seed=config.SEED)
        ablation_transform, isval = transforms.get_ablation_transforms(aug)
        if isval:
            train_loader, val_loader = dataset.get_dataloaders(df, fold=0, train_transform=ablation_transform, val_transform=ablation_transform)
        else:
            train_loader, val_loader = dataset.get_dataloaders(df, fold=0, train_transform=ablation_transform)
        train.main(
            ablation=True,
            ablation_train_loader=train_loader, 
            ablation_val_loader=val_loader,
            ablation_aug=aug,
            group_name="ablation"
            )
        del train_loader, val_loader
        gc.collect()


if __name__ == "__main__":
    main()

