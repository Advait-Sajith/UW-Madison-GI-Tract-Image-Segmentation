import torch
import numpy as np
import torch.nn as nn

from monai.losses.dice import DiceLoss, DiceCELoss
from monai.losses.focal_loss import FocalLoss
from monai.losses.tversky import TverskyLoss
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import binary_erosion
from typing import Any

from src import config


class CombinedLoss(nn.Module):
    def __init__(self, loss_dict: dict[str, Any]):
        super().__init__()
        self.loss_dict = loss_dict

    def forward(
            self,
            logits: torch.Tensor,
            masks: torch.Tensor
    ) -> torch.Tensor:
        masks = masks.float()
        total_loss = logits.new_zeros(())
        for loss_fn in self.loss_dict.values():
            total_loss = total_loss + loss_fn(logits, masks)
        return total_loss



LOSS_REGISTRY = {
    "dice": DiceLoss(
        sigmoid=True,
        batch=True
    ),

    "tversky": TverskyLoss(
        sigmoid=True,
        batch=True,
        alpha=0.3,
        beta=0.7
    ),

    "dice_ce": DiceCELoss(
        sigmoid=True,
        batch=True
    ),

    "dice_bce": CombinedLoss({
        "dice": DiceLoss(sigmoid=True, batch=True),
        "bce": nn.BCEWithLogitsLoss()
    }),

    "dice_focal": CombinedLoss({
        "dice": DiceLoss(sigmoid=True, batch=True),
        "focal": FocalLoss(gamma=2.0)
    }),

    "tversky_bce": CombinedLoss({
        "tversky": TverskyLoss(
            sigmoid=True,
            batch=True,
            alpha=0.3,
            beta=0.7
        ),
        "bce": nn.BCEWithLogitsLoss()
    }),

    "tversky_focal": CombinedLoss({
        "tversky": TverskyLoss(
            sigmoid=True,
            batch=True,
            alpha=0.3,
            beta=0.7
        ),
        "focal": FocalLoss(gamma=2.0)
    }),
}


def get_loss_fn(loss_ablation: str="dice_ce") -> nn.Module:
    return LOSS_REGISTRY[loss_ablation]


def get_dice(ground_truths: torch.Tensor, outputs: torch.Tensor) -> float:
    # ground_truths, outputs: (D, 3, H, W)
    if outputs.is_floating_point():
        binary_mask = (torch.sigmoid(outputs.detach()) > config.COMP_THRESHOLD).to(torch.float32)
    else:
        binary_mask = outputs.detach().to(torch.float32)

    gt = ground_truths.to(torch.float32)
    intersection = (gt * binary_mask).sum(dim=(0, 2, 3))
    denominator = gt.sum(dim=(0, 2, 3)) + binary_mask.sum(dim=(0, 2, 3))
    dice = torch.where(
        denominator > 0,
        2.0 * intersection / denominator,
        torch.zeros_like(denominator),
    )
    # dice has shape (3,) — one 3D Dice per organ
    return dice.mean().item()


def get_boundary_points(array) -> np.ndarray:
    """Save resources by only computing hausdorff on boundary points"""
    eroded = binary_erosion(array)
    boundary_points = eroded ^ array
    return np.argwhere(boundary_points)

def get_hausdorff(ground_truths: torch.Tensor, outputs: torch.Tensor) -> float:
    # outputs of shape (D, 3, H, W)
    # ground_truths of shape (D, 3, H, W)
    if outputs.is_floating_point():
        binary_mask = ((torch.sigmoid(outputs).detach()) > 
                        config.COMP_THRESHOLD).cpu().numpy().astype(np.uint8)
    else:
        binary_mask = outputs.detach().cpu().numpy().astype(np.uint8)
    distances: list[float] = []
    ground_truths_numpy = ground_truths.cpu().numpy()
    depth, channels, height, width = binary_mask.shape
    scale = np.array([depth, height, width])
    for channel in range(channels):
        preds = binary_mask[:, channel, :, :]   
        gt = ground_truths_numpy[:, channel, :, :]  
        preds_coords = get_boundary_points(preds)
        gt_coords = get_boundary_points(gt)

        # hausdorff should be 0.0 if both lists are empty
        if len(preds_coords) == 0 and len(gt_coords) == 0:
            distances.append(0.0)
            continue
        elif len(preds_coords) == 0 or len(gt_coords) == 0:
            distances.append(1.0)
            continue
        else:
            preds_norm = preds_coords / scale
            gt_norm = gt_coords / scale
            dist = min(1.0,
                max(directed_hausdorff(preds_norm, gt_norm)[0],
                    directed_hausdorff(gt_norm, preds_norm)[0]))
            distances.append(dist)
    return float(np.asarray(distances).mean())


def get_comp_score(ground_truths: torch.Tensor, outputs: torch.Tensor) -> tuple[float, float, float]:
    # ground_truths of the shape (D, 3, H, W)
    # outputs of the shape (D, 3, H, W)
    dice_score = get_dice(ground_truths, outputs)
    hd = get_hausdorff(ground_truths, outputs)
    return 0.4*dice_score + 0.6*(1.0 - hd), dice_score, hd