import numpy as np
import torch
import random
import pandas as pd
import cv2
import torch.nn.functional as F

from torch.utils.data import Dataset
from pathlib import Path
from typing import Callable
from torch.utils.data import DataLoader
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm
from monai.transforms.compose import Compose

from src import config
from src import transforms

def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def decode_rle(
        rle: str,
        height: int,
        width: int
) -> np.ndarray:
    mask = np.zeros(height*width, dtype=np.uint8)
    if not rle:
        return mask.reshape((height,width))
    parts = np.asarray(rle.split(), dtype=np.int64)
    starts = parts[::2] - 1
    lengths = parts[1::2]
    for start, length in zip(starts, lengths):
        mask[start: start+length] = 1
    return mask.reshape((height,width))


def encode_rle(
        logits: torch.Tensor,
        heights: list[int],
        widths: list[int]
) -> tuple[list[str], list[str], list[str]]:
    # masks stacked in the form of large_bowel, small_bowel, stomach 
    rle_list: list[list[str]] = [[], [], []]
    probs = torch.sigmoid(logits)

    for idx, prob in enumerate(probs):
        # probs_scaled shape (1, 3, H, W)
        probs_scaled = F.interpolate(
            prob.unsqueeze(0),
            size=(int(heights[idx]), int(widths[idx])),
            mode="bilinear",
            align_corners=False,
        )
        masks = (probs_scaled.squeeze(0) > config.COMP_THRESHOLD).to(torch.uint8).cpu().numpy()

        for channel in range(3):
            pixels = np.ravel(masks[channel])
            pixels = np.pad(pixels, (1, 1), mode="constant", constant_values=0)
            runs = np.flatnonzero(pixels[:-1] != pixels[1:]) + 1
            runs[1::2] -= runs[::2]
            rle = " ".join(map(str, runs))
            rle_list[channel].append(rle)

    rle_large_list, rle_small_list, rle_stomach_list = rle_list
    return rle_large_list, rle_small_list, rle_stomach_list



class UWDataset(Dataset):
    def caching(self, idx: int) -> None | np.ndarray:
        """Doesnt cache val set"""
        img = cv2.imread(self.image_dir / self.rel_path[idx].decode('ascii'), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"img path {self.image_dir / self.rel_path[idx].decode('ascii')} doesnt exist")
        img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
        if self.cache is not None:
            self.cache[idx] = torch.from_numpy(img.astype(np.uint16))
        else:
            return img


    def __init__(
    self,
    df: pd.DataFrame,
    image_dir: Path,
    to_cache: bool,
    transforms: Callable | None = None,
    test: bool = False
    ) -> None:
        self.test = test
        self.df = df.sort_values(["case", "day", "slice_num"]).reset_index(drop=True)
        if self.test == False:
            for col in ["large_bowel", "small_bowel", "stomach"]:
                self.df[col] = self.df[col].fillna("")

        self.image_dir = Path(image_dir)
        self.transforms = transforms

        max_rel_path = int(self.df["rel_path"].str.len().max())

        if self.test == False:
            max_large_bowel_len = int(self.df["large_bowel"].str.len().max())
            max_small_bowel_len = int(self.df["small_bowel"].str.len().max())
            max_stomach_len = int(self.df["stomach"].str.len().max())

            self.large_bowel = self.df["large_bowel"].to_numpy(dtype=f"|S{max_large_bowel_len}")
            self.small_bowel = self.df["small_bowel"].to_numpy(dtype=f"|S{max_small_bowel_len}")
            self.stomach = self.df["stomach"].to_numpy(dtype=f"|S{max_stomach_len}")
        
        self.rel_path = self.df["rel_path"].to_numpy(dtype=f"|S{max_rel_path}")
        self.height = self.df["height"].to_numpy(dtype=np.uint32)
        self.width = self.df["width"].to_numpy(dtype=np.uint32)
        self.length = len(self.df)
        self.ids = self.df["id"].to_numpy(dtype="U")

        if to_cache == True:
            self.cache = torch.empty(
                self.length,
                config.IMG_HEIGHT,
                config.IMG_WIDTH,
                dtype = torch.uint16,
            ).share_memory_()
            with ThreadPoolExecutor(max_workers=16) as executor:
                list(
                    tqdm(
                        executor.map(self.caching, range(self.length)),
                        desc="Caching images",
                        total=self.length,
                        leave=True,
                    )
                )
        else:
            self.cache = None

        # Holds starting and ending idx of a particular case and day
        self.scan_bounds = np.zeros((self.length, 2), dtype = np.uint32)
        for _, group in self.df.groupby(["case", "day"], sort=False):
            idx = group.index.to_numpy()
            start_idx = idx[0]
            end_idx = idx[-1]
            self.scan_bounds[idx]=(start_idx, end_idx)

        del self.df


    def __len__(self) -> int:
        return self.length


    def load25d(self, idx: int) -> np.ndarray:
        half = config.IN_CHANNELS // 2
        slices: list[np.ndarray] = []
        start_idx, end_idx = self.scan_bounds[idx]

        for offset in range(-half, half + 1):
            # Repeats idx if row is beyond current batch 
            neighbour_idx = min(max(idx + offset, start_idx), end_idx)

            if self.cache is not None:
                img = self.cache[neighbour_idx]
                slices.append(img.numpy().astype(np.float32))
            else:
                img = self.caching(neighbour_idx)
                if img is not None:
                    slices.append(img.astype(np.float32))
        return np.stack(slices, axis=0)


    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | str]:
        img_stack = self.load25d(idx)

        height = self.height[idx]
        width = self.width[idx]

        if self.test == False:
            large_bowel_rle = self.large_bowel[idx]
            small_bowel_rle = self.small_bowel[idx]
            stomach_rle = self.stomach[idx]

            large_bowel_mask = decode_rle(large_bowel_rle.decode("ascii"), height, width)
            small_bowel_mask = decode_rle(small_bowel_rle.decode("ascii"), height, width)
            stomach_mask = decode_rle(stomach_rle.decode("ascii"), height, width)
            mask = np.stack([large_bowel_mask, small_bowel_mask, stomach_mask], axis=0).astype(np.float32)
            mask = np.stack([large_bowel_mask, small_bowel_mask, stomach_mask], axis=-1)
            mask = cv2.resize(
                mask,
                (config.IMG_WIDTH, config.IMG_HEIGHT),
                interpolation=cv2.INTER_NEAREST,
            )
            mask = np.transpose(mask, (2, 0, 1)).astype(np.float32)
            data = {"images": img_stack, "masks": mask}
            if self.transforms is not None: 
                data = self.transforms(data)
            return {
                "images": torch.as_tensor(data["images"]),
                "masks": torch.as_tensor(data["masks"]),
            }
        else:
            data = {"images": img_stack}
            if self.transforms is not None:
                data = self.transforms(data)
            return {
                "images": torch.as_tensor(data["images"]),
                "height": int(height),
                "width": int(width),
                "id": str(self.ids[idx])
            }


def get_dataloaders(
        df: pd.DataFrame,
        fold: int,
        train_transform: Compose = transforms.get_base_transforms(),
        val_transform: Compose = transforms.get_base_transforms()
) -> tuple[DataLoader, DataLoader]:
    train_df = df[df["fold"] != fold]
    val_df = df[df["fold"] == fold]

    train_dataset = UWDataset(train_df, config.TRAIN, to_cache=True, transforms=train_transform)
    val_dataset = UWDataset(val_df, config.TRAIN, to_cache=False, transforms=val_transform)
    
    g = torch.Generator()
    g.manual_seed(config.SEED)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        persistent_workers=config.NUM_WORKERS > 0,
        prefetch_factor=config.PREFETCH_FACTOR if config.NUM_WORKERS > 0 else None,
        pin_memory=False,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        persistent_workers=config.NUM_WORKERS > 0,
        prefetch_factor=config.PREFETCH_FACTOR if config.NUM_WORKERS > 0 else None,
        pin_memory=False,
        drop_last=False,
        worker_init_fn=seed_worker,
    )
    return train_loader, val_loader


def create_test_loader(test_df: pd.DataFrame) -> DataLoader:
    test_dataset = UWDataset(test_df, config.TEST, to_cache=False, transforms=transforms.get_base_transforms(include_mask=False), test=True)
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        persistent_workers=False,
        prefetch_factor=config.PREFETCH_FACTOR if config.NUM_WORKERS > 0 else None,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=seed_worker,
    )
    return test_loader


def create_test_df() -> pd.DataFrame:
    file_paths = sorted(config.TEST.glob("*/*/scans/*.png"))
    print(f"files found {len(file_paths)}")
    if not file_paths:
        return pd.DataFrame(
            columns=["id", "case", "day", "slice_num", "width", "height", "rel_path"]
        )
    rows: list[dict[str, str | int]] = []

    for p in file_paths:
        case_day = p.parts[-3]          # e.g. "case123_day20"
        case_id, day_id = case_day.split("_")
        fname = p.stem.split("_")       # ["slice", "0001", "266", "266", ...]

        rows.append(
            {
                "id": f"{case_day}_slice_{fname[1]}",
                "case": case_id,
                "day": day_id,
                "slice_num": int(fname[1]),
                "width": int(fname[2]),
                "height": int(fname[3]),
                "rel_path": str(p.relative_to(config.TEST)),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["case", "day", "slice_num"])
        .reset_index(drop=True)
    )
