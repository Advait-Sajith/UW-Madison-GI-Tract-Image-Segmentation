import torch.nn as nn
import pandas as pd
import numpy as np
import torch

from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from typing import cast

from src import config
from src import metrics
from src.dataset import UWDataset

def train_one_epoch(
        model: nn.Module,
        train_loader: DataLoader,
        optimiser: torch.optim.Optimizer,
        loss_fn: nn.Module,
        scaler: GradScaler
) -> float:
    model.train()
    total_loss = 0.0
    for data in tqdm(train_loader, leave=False):
        optimiser.zero_grad(set_to_none=True)
        images = data["images"].to(config.DEVICE, non_blocking=True)
        masks = data["masks"].to(config.DEVICE, non_blocking=True)
        with autocast(device_type=config.DEVICE.type, enabled=(config.DEVICE.type == "cuda")):
            outputs = model(images)
            loss = loss_fn(outputs, masks)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def val_one_epoch(
        model: nn.Module,
        val_loader: DataLoader,
        loss_fn: nn.Module
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    val_dataset = cast(UWDataset, val_loader.dataset)
    scan_bounds = val_dataset.scan_bounds
    output_slices: list[torch.Tensor] = []
    mask_slices: list[torch.Tensor] = []
    with torch.inference_mode():
        for data in tqdm(val_loader, leave=False):
            images = data["images"].to(config.DEVICE, non_blocking=True)
            masks = data["masks"].to(config.DEVICE, non_blocking=True)
            with autocast(device_type=config.DEVICE.type, enabled=(config.DEVICE.type == "cuda")):
                logits = model(images)
                outputs = (torch.sigmoid(logits) > config.COMP_THRESHOLD).to(torch.uint8).cpu()
                loss = loss_fn(logits, masks)
            masks = masks.to(torch.uint8).cpu()
            total_loss += loss.item()
            output_slices.append(outputs)
            mask_slices.append(masks)

    epoch_loss = total_loss / len(val_loader)
    all_outputs = torch.cat(output_slices, dim=0)
    del output_slices
    all_masks = torch.cat(mask_slices, dim=0)
    del mask_slices

    # Slice each (case, day) 3D scan volume of shape (D, 3, H, W) using scan_bounds
    scan_scores: list[float] = []
    unique_idx = np.unique(scan_bounds, axis=0)
    for start_idx, end_idx in unique_idx:
        scan_outputs = all_outputs[start_idx : end_idx + 1]  # (D, 3, H, W)
        scan_masks = all_masks[start_idx : end_idx + 1]      # (D, 3, H, W)
        scan_scores.append(metrics.get_comp_score(scan_masks, scan_outputs))

    return (float(np.mean(scan_scores)), epoch_loss)

