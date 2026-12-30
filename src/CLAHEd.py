import torch
import cv2
import numpy as np

from monai.transforms.transform import MapTransform
from collections.abc import Mapping, Hashable
from typing import Any


class CLAHEd(MapTransform):
    def __init__(
            self,
            keys: list[str],
            clipLimit: float,
            tileGridSize: tuple[int, int]
            ) -> None:

        super().__init__(keys)
        self.clipLimit = clipLimit
        self.tileGridSize = tileGridSize

    def __call__(
            self,
            data: Mapping[Hashable, Any]
            ) -> dict[Hashable, Any]:
        
        clahe = cv2.createCLAHE(
            clipLimit=self.clipLimit,
            tileGridSize=self.tileGridSize
        )

        d = dict(data)
        for key in self.key_iterator(d):
            img = d[key].detach().cpu().numpy()
            img = (img.clip(0, 1) * 65535).round().astype(np.uint16)
            channel_list: list[np.ndarray] = []
            for channel in range(img.shape[0]):
                aug_img = clahe.apply(img[channel])
                channel_list.append(aug_img)

            clahe_img = np.stack(channel_list, axis=0)
            d[key] = torch.from_numpy(clahe_img).float() / 65535
        return d