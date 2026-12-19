import pandas as pd
import torch
import numpy as np

from tqdm.auto import tqdm
from torch.amp.autocast_mode import autocast

from src import dataset, config


def main():
    test_df = dataset.create_test_df()
    test_loader = dataset.create_test_loader(test_df)
    model = torch.load(config.CHECKPOINT_PATH)
    rows: list[dict[str, str | int]] = []

    for idx, data in enumerate(tqdm(test_loader, desc="INFERENCE")):
        images = data["images"].to(config.DEVICE, non_blocking=True)
        with autocast(device_type=config.DEVICE.type, enabled=(config.DEVICE.type == "cuda")):
            logits = model(images)
            outputs = (torch.sigmoid(logits) > config.COMP_THRESHOLD).cpu().numpy().astype(np.uint8)
        rle_large_bowel, rle_small_bowel, rle_stomach = dataset.encode_rle(outputs)
        for i in range(len(rle_large_bowel)):
            index = idx*images.shape[0] + i
            rows.append(
                {
                    "id": test_df.iloc[index]["id"],
                    "class": "large_bowel",
                    "predicted": rle_large_bowel[i]
                }
            )
            rows.append(
                {
                    "id": test_df.iloc[index]["id"],
                    "class": "small_bowel",
                    "predicted": rle_small_bowel[i]
                }
            )
            rows.append(
                {
                    "id": test_df.iloc[index]["id"],
                    "class": "stomach_bowel",
                    "predicted": rle_stomach[i]
                }
            )
    sub_df = pd.DataFrame(rows)
    sub_df.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main()