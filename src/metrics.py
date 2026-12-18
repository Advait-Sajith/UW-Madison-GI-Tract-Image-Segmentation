import torch
import numpy as np

from monai.losses.dice import DiceCELoss
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import binary_erosion

from src import config

def get_loss_fn() -> DiceCELoss:
    return DiceCELoss(
        include_background=True,  
        to_onehot_y=False,        
        sigmoid=True,             
        batch=True,               
    )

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


def get_comp_score(ground_truths: torch.Tensor, outputs: torch.Tensor) -> float:
    # ground_truths of the shape (D, 3, H, W)
    # outputs of the shape (D, 3, H, W)
    dice_score = get_dice(ground_truths, outputs)
    hd = get_hausdorff(ground_truths, outputs)
    return 0.4*dice_score + 0.6*(1.0 - hd)