from monai.transforms.compose import Compose
from monai.transforms.intensity.dictionary import ScaleIntensityRanged
from monai.transforms.spatial.dictionary import Resized
from monai.transforms.utility.dictionary import ToTensord

from src import config
from src.CV2resized import CV2resized

def get_base_transforms(
    img_size: tuple[int, int] = (config.IMG_HEIGHT, config.IMG_WIDTH),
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
            CV2resized(),
            ToTensord(keys=keys),
        ]
    )


