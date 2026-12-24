import torch
import torch.nn as nn
import pandas as pd
import wandb
import os

from tqdm.auto import tqdm
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast

from src import metrics, config, engine, dataset
from src.model import build_model

import ctypes
import gc

import psutil

def rss_gb():
    return psutil.Process(os.getpid()).memory_info().rss / 1e9

def login_wandb() -> None:
    if config.IS_KAGGLE:
        from kaggle_secrets import UserSecretsClient # type: ignore[import-not-found]
        api_key = UserSecretsClient().get_secret("WANDB_API_KEY")
        wandb.login(key=api_key)
    else:
        wandb.login()

def initialise(
        model: nn.Module
) -> tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, GradScaler]:
    loss_fn = metrics.get_loss_fn()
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


import torch, torchvision

def input_test(mode: str, iters: int = 300):
    """
    gpu_fresh   : new randn created on the GPU every iteration
    cpu_fresh   : new randn created on CPU every iteration, then .to(device)
    loader_once : one real loader batch moved to GPU once, reused every iteration
    loader_live : real loader batches (this should reproduce the leak)
    """
    model = build_model().to(config.DEVICE).train()
    shape = (config.BATCH_SIZE, config.IN_CHANNELS, config.IMG_HEIGHT, config.IMG_WIDTH)

    if mode.startswith("loader"):
        df = pd.read_csv(config.TRAIN_FOLDS)
        train_loader, _ = dataset.get_dataloaders(df, 0)
        it = iter(train_loader)
        if mode == "loader_once":
            fixed = next(it)["images"].to(config.DEVICE)

    for i in range(iters):
        if mode == "gpu_fresh":
            x = torch.randn(*shape, device=config.DEVICE)
        elif mode == "cpu_fresh":
            x = torch.randn(*shape).to(config.DEVICE, non_blocking=True)
        elif mode == "loader_once":
            x = fixed
        else:  # loader_live
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader); batch = next(it)
            x = batch["images"].to(config.DEVICE, non_blocking=True)

        with torch.no_grad(), autocast(device_type="cuda"):
            y = model(x)
        del y
        if i % 50 == 0:
            torch.cuda.synchronize()
            print(f"{mode} iter {i} RSS: {rss_gb():.2f} GB")





def main() -> None:
    libc = ctypes.CDLL("libc.so.6")
    libc.mallopt(-3, 1 << 16)  # M_MMAP_THRESHOLD: fixed 64 KB, disables the dynamic raise
    libc.mallopt(-1, 1 << 17)  # M_TRIM_THRESHOLD
    libc.mallopt(-8, 2)        # M_ARENA_MAX
    input_test("loader_live")
    return
    login_wandb()
    df = pd.read_csv(config.TRAIN_FOLDS)
    for fold in range(config.FOLDS):
        ckpt_path = config.CHECKPOINT_PATH / f"best_fold_{fold}.pth"
        best_score = 0.0
        run = wandb.init(
            project="uw-madison-gi-tract",
            name=f"fold-{fold}-{config.BACKBONE}",
            group="baseline",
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
            },
        )
        try:
            model = build_model().to(config.DEVICE)
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
            loss_fn, optimiser, scheduler, scaler = initialise(model)
            train_loader, val_loader = dataset.get_dataloaders(df, fold)

            for epoch in tqdm(range(config.EPOCHS), desc="EPOCHS", leave=True):
                train_loss = engine.train_one_epoch(model, train_loader, optimiser, loss_fn, scaler)
                main_train, kids_train = rss_gb()
                comp_score, val_loss  = engine.val_one_epoch(model, val_loader, loss_fn)
                main_val, kids_val = rss_gb()

                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "comp_score": comp_score,
                        "lr": scheduler.get_last_lr()[0],
                        "rss_main_after_train_gb": main_train,
                        "rss_main_after_val_gb": main_val,
                        "rss_workers_after_train_gb": kids_train,
                        "rss_workers_after_val_gb": kids_val,
                    }
                )
                print(
                    f"Epoch {epoch + 1} | main: {main_train:.2f} -> {main_val:.2f} GB | "
                    f"workers: {kids_train:.2f} -> {kids_val:.2f} GB"
                )

                scheduler.step()
                if comp_score > best_score:
                    best_score = comp_score
                    raw_model = model.module if isinstance(model, nn.DataParallel) else model
                    torch.save(raw_model.state_dict(), ckpt_path, _use_new_zipfile_serialization=False)
                    print(f"Epoch {epoch + 1}: New best score {best_score:.4f} -> saved {ckpt_path.name}")
                gc.collect()
                libc.malloc_trim(0)
            if run is not None:
                run.summary["best_comp_score"] = best_score
        finally:
            wandb.finish()
            del train_loader, val_loader

if __name__ == "__main__":
    main()

