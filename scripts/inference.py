import pandas as pd
import torch
import numpy as np

from tqdm.auto import tqdm
from torch.amp.autocast_mode import autocast

from src import dataset, config


def main():
    test_df = dataset.create_test_df()
    if len(test_df) == 0:
        # Public commit run: write valid empty submission so Kaggle proceeds to the hidden rerun
        pd.DataFrame(columns=["id", "class", "predicted"]).to_csv(
            "/kaggle/working/submission.csv", index=False
        )
        return
    test_loader = dataset.create_test_loader(test_df)
    model = torch.load(config.CHECKPOINT_PATH).to(config.DEVICE)
    model.eval()
    rows: list[dict[str, str | int]] = []
    with torch.inference_mode():
        for idx, data in enumerate(tqdm(test_loader, desc="INFERENCE")):
            images = data["images"].to(config.DEVICE, non_blocking=True)
            heights = data["height"]
            widths = data["width"]
            with autocast(device_type=config.DEVICE.type, enabled=(config.DEVICE.type == "cuda")):
                logits = model(images)

            outputs = (torch.sigmoid(logits.float())).cpu().numpy().astype(np.uint8)
            rle_large_bowel, rle_small_bowel, rle_stomach = dataset.encode_rle(outputs, heights, widths)
            assert test_loader.batch_size is not None
            for i in range(len(rle_large_bowel)):
                index = idx*test_loader.batch_size + i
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
                        "class": "stomach",
                        "predicted": rle_stomach[i]
                    }
                )
        sub_df = pd.DataFrame(rows)
        sub_df.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main()