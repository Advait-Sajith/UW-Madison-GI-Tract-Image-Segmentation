import torch.nn as nn

from monai.networks.nets.flexible_unet import FlexibleUNet

from src import config

def build_model(pretrained: bool = True) -> nn.Module:
    return FlexibleUNet(
        in_channels=config.IN_CHANNELS,
        out_channels=config.OUT_CHANNELS,
        backbone=config.ENCODER_NAME,
        pretrained=pretrained,
        spatial_dims=config.CONVDIMS,
    )
