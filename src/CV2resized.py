import numpy as np 
import cv2

from src import config

class CV2resized:
    """Resizes images and masks with OpenCV to avoid MONAI's MetaTensor CPU overhead.

    Uses INTER_LINEAR for images and INTER_NEAREST for masks.
    """
    def __call__(self, data) -> dict[str, np.ndarray]:
        img = data["images"] # (C, H ,W)
        mask = data["masks"] # (C, H ,W)
        img = np.transpose(img, (1, 2, 0))
        mask = np.transpose(mask, (1, 2, 0))
        resized_img = cv2.resize(img,
                                (config.IMG_WIDTH, config.IMG_HEIGHT),
                                    interpolation=cv2.INTER_LINEAR) # (H, W, C)
        resized_mask = cv2.resize(mask,
                                (config.IMG_WIDTH, config.IMG_HEIGHT), 
                                    interpolation=cv2.INTER_NEAREST) # (H, W, C)
        resized_img = np.transpose(resized_img, (2, 0, 1))
        resized_mask = np.transpose(resized_mask, (2, 0, 1))
        return {"images": resized_img, "masks": resized_mask} 