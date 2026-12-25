import pandas as pd
import torch

from tqdm.auto import tqdm
from torch.amp.autocast_mode import autocast

from src import dataset, config
from src.model import build_model


def main():
    sample = pd.read_csv(config.TEST.parent / "sample_submission.csv")
    out_path = "/kaggle/working/submission.csv" if config.IS_KAGGLE else "submission.csv"
    test_df = dataset.create_test_df()
    
    if len(test_df) == 0:
        assert len(sample) == 0, "sample_submission has rows but no test images were found"
        sample.to_csv(out_path, index=False)
        return
    
    test_loader = dataset.create_test_loader(test_df)
    model = build_model(pretrained=False).to(config.DEVICE)
    state_dict = torch.load(
        config.CHECKPOINT_PATH,
        map_location=config.DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()
    rows: list[dict[str, str | int]] = []
    with torch.inference_mode():
        for data in tqdm(test_loader, desc="INFERENCE"):
            images = data["images"].to(config.DEVICE, non_blocking=True)
            heights = data["height"]
            widths = data["width"]
            ids = data["id"]
            with autocast(device_type=config.DEVICE.type, enabled=(config.DEVICE.type == "cuda")):
                logits = model(images)

            outputs = logits.float()
            rle_large_bowel, rle_small_bowel, rle_stomach = dataset.encode_rle(outputs, heights, widths)
            for i in range(len(rle_large_bowel)):
                rows.append(
                    {
                        "id": ids[i],
                        "class": "large_bowel",
                        "predicted": rle_large_bowel[i]
                    }
                )
                rows.append(
                    {
                        "id": ids[i],
                        "class": "small_bowel",
                        "predicted": rle_small_bowel[i]
                    }
                )
                rows.append(
                    {
                        "id": ids[i],
                        "class": "stomach",
                        "predicted": rle_stomach[i]
                    }
                )
        pred_df = pd.DataFrame(rows)
        sub_df = sample[["id", "class"]].merge(
            pred_df, on=["id", "class"], how="left", validate="one_to_one"
        )
        missing = sub_df["predicted"].isna().sum()
        assert missing == 0, f"{missing} rows have no prediction"
        sub_df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()