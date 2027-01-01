import torch
import torch.nn as nn
import pandas as pd
import wandb

from tqdm.auto import tqdm
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader

from src import metrics, config, engine, dataset
from src.model import build_model

def login_wandb() -> None:
    if config.IS_KAGGLE:
        from kaggle_secrets import UserSecretsClient # type: ignore[import-not-found]
        api_key = UserSecretsClient().get_secret("WANDB_API_KEY")
        wandb.login(key=api_key)
    else:
        wandb.login()

def initialise(
        model: nn.Module,
        loss_ablation: str="dice_ce"
) -> tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, GradScaler]:
    loss_fn = metrics.get_loss_fn(loss_ablation)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=config.LR,             
        weight_decay=config.WEIGHT_DECAY,   
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser,
        T_max=config.EPOCHS, 
        eta_min=config.ETA_MIN,        
    )
    scaler = GradScaler(
        device=config.DEVICE.type,
        enabled=(config.DEVICE.type == "cuda"),
    )
    return loss_fn, optimiser, scheduler, scaler


def main(
        augmentation_ablation: bool = False,
        ablation_train_loader: DataLoader | None = None,
        ablation_val_loader: DataLoader | None = None,
        ablation_aug: str = "NULL",
        ablation_loss: str = "dice_ce",
        group_name: str = "baseline"
) -> None:
    login_wandb()
    df = pd.read_csv(config.TRAIN_FOLDS)
    for fold in range(config.FOLDS):
        ckpt_path = config.CHECKPOINT_PATH / f"best_fold_{fold}_ablation{ablation_aug}_{ablation_loss}.pth"
        best_score = 0.0
        run = wandb.init(
            project="uw-madison-gi-tract",
            name=f"fold-{fold}-{config.BACKBONE}-{ablation_aug}-{ablation_loss}",
            group=group_name,
            job_type="train",
            config={
                "fold": fold,
                "backbone": config.BACKBONE,
                "epochs": config.EPOCHS,
                "batch_size": config.BATCH_SIZE,
                "lr": config.LR,
                "weight_decay": config.WEIGHT_DECAY,
                "eta_min": config.ETA_MIN,
                "img_size": f"HEIGHTxWIDTH : {config.IMG_HEIGHT}x{config.IMG_WIDTH}",
                "ablation_augmentation": ablation_aug,
                "ablation_loss": ablation_loss
            },
        )
        try:
            model = build_model().to(config.DEVICE)
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
            loss_fn, optimiser, scheduler, scaler = initialise(model, ablation_loss)

            if augmentation_ablation == False:
                train_loader, val_loader = dataset.get_dataloaders(df, fold)
            else:
                train_loader, val_loader = ablation_train_loader, ablation_val_loader

            for epoch in tqdm(range(config.EPOCHS), desc="EPOCHS", leave=True):
                assert train_loader is not None and val_loader is not None, "Missing ablation loaders"
                train_loss, train_dice = engine.train_one_epoch(model, train_loader, optimiser, loss_fn, scaler)
                comp_score, val_loss, dice_score, hd_score  = engine.val_one_epoch(model, val_loader, loss_fn)

                wandb.log(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "comp_score": comp_score,
                        "train_dice": train_dice,
                        "val_dice": dice_score,
                        "val_hausdorff": hd_score
                    }
                )

                scheduler.step()
                if comp_score > best_score:
                    best_score = comp_score
                    raw_model = model.module if isinstance(model, nn.DataParallel) else model
                    torch.save(raw_model.state_dict(), ckpt_path, _use_new_zipfile_serialization=False)
                    print(f"Epoch {epoch + 1}: New best score {best_score:.4f} -> saved {ckpt_path.name}")
            if run is not None:
                run.summary["best_comp_score"] = best_score
        finally:
            wandb.finish()

if __name__ == "__main__":
    main()

