from monai.transforms.compose import Compose
from monai.transforms.intensity.dictionary import (
    RandAdjustContrastd,
    RandGaussianNoised,
    ScaleIntensityRanged
)
from monai.transforms.utility.dictionary import ToTensord
from monai.transforms.spatial.dictionary import (
    RandFlipd,
    RandRotated,
)
from src.CLAHEd import CLAHEd

AUG_REGISTRY = {
    "baseline": {},
    "hflip": {"train": RandFlipd(keys=["images", "masks"], prob=0.5, spatial_axis=1)},
    "vflip": {"train": RandFlipd(keys=["images", "masks"], prob=0.5, spatial_axis=0)},
    "rotate": {"train": RandRotated(
        keys=["images", "masks"],
        range_x=0.26,  # ~15 degrees
        prob=0.5,
        mode=("bilinear", "nearest"),
    )},
    "contrast": {"train": RandAdjustContrastd(keys=["images"], prob=0.5, gamma=(0.8, 1.2))},
    "noise": {"train": RandGaussianNoised(keys=["images"], prob=0.5, std=0.05)},
    "clahe": {"both": CLAHEd(keys=["images"], clipLimit=2.0, tileGridSize=(8, 8))},
}


def get_ablation_transforms(aug: str = "baseline") -> tuple[Compose, bool]:
    if aug not in AUG_REGISTRY:
        raise ValueError(f"{aug} not an acceptable augmentation")

    ops = list(get_base_transforms(include_mask=True).transforms)
    ops[-1:-1] = AUG_REGISTRY[aug].values()
    return (Compose(ops), "both" in AUG_REGISTRY[aug].keys())


def get_base_transforms(
    clip_min: float = 0.0,
    clip_max: float = 7733.0,
    include_mask: bool = True,
) -> Compose:
    if include_mask:
        keys: list[str] = ["images", "masks"]
    else:
        keys = ["images"]
    return Compose(
        [
            ScaleIntensityRanged(
                keys=["images"],
                a_min=clip_min,
                a_max=clip_max,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            ToTensord(keys=keys, track_meta=False),
        ]
    )

