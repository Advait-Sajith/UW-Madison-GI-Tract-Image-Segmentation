import torch.nn as nn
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
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    for data in tqdm(train_loader):
        optimiser.zero_grad(set_to_none=True)
        images = data["images"].to(config.DEVICE, non_blocking=True)
        masks = data["masks"].to(config.DEVICE, non_blocking=True)
        with autocast(device_type=config.DEVICE.type, enabled=(config.DEVICE.type == "cuda")):
            outputs = model(images)
            loss = loss_fn(outputs, masks)

        total_dice += metrics.get_dice(masks, outputs.float())
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        total_loss += loss.item()
    return (total_loss / len(train_loader), total_dice / len(train_loader))

def val_one_epoch(
        model: nn.Module,
        val_loader: DataLoader,
        loss_fn: nn.Module
) -> tuple[float, float, float, float]:
    model.eval()
    total_loss = 0.0
    val_dataset = cast(UWDataset, val_loader.dataset)
    scan_bounds = val_dataset.scan_bounds
    output_slices: list[torch.Tensor] = []
    mask_slices: list[torch.Tensor] = []
    global_idx = 0
    c = 0
    scan_scores: list[float] = []
    dice_scores: list[float] = []
    hd_scores: list[float] = []
    unique_bounds = np.unique(scan_bounds, axis=0)
    start_idx = unique_bounds[:, 0]
    end_idx = unique_bounds[:, 1]

    with torch.inference_mode():
        for data in tqdm(val_loader):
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
            global_idx += outputs.shape[0]
            if global_idx > end_idx[c]:
                all_outputs = torch.cat(output_slices, dim=0)
                all_masks = torch.cat(mask_slices, dim=0)

                while c < len(end_idx) and global_idx > end_idx[c]:
                    output_slices.clear()
                    mask_slices.clear()
                    scan_length = end_idx[c] - start_idx[c] + 1
                    caseday_outputs = all_outputs[: scan_length]
                    caseday_masks = all_masks[: scan_length]
                    comp_score, dice, hd = metrics.get_comp_score(
                        caseday_masks, caseday_outputs
                    )

                    scan_scores.append(comp_score)
                    dice_scores.append(dice)
                    hd_scores.append(hd)
                    all_outputs = all_outputs[scan_length: ]
                    all_masks = all_masks[scan_length: ]
                    output_slices.append(all_outputs)
                    mask_slices.append(all_masks)
                    c += 1

    epoch_loss = total_loss / len(val_loader)

    return (float(np.mean(scan_scores)), epoch_loss, float(np.mean(dice_scores)), float(np.mean(hd_scores)))
    