import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config

def attach_file_metadata(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, str | int]] = []
    for p in config.TRAIN.glob("*/*/scans/*.png"):
        # p looks like 'slice_0001_266_266_1.50_1.50.png'
        parts = p.stem.split("_")
        case_day = p.parent.parent.name
        slice_number = parts[1]
        records.append(
            {
            "id": f"{case_day}_slice_{slice_number}",
            "rel_path": p.relative_to(config.TRAIN).as_posix(),
            "width": int(parts[2]),
            "height": int(parts[3]),
            }
        )
    files_df = pd.DataFrame(records)
    merged_df = df.merge(files_df, on="id", how="inner")
    assert len(merged_df) == len(df), f"mismatch on length {len(merged_df)} vs {len(df)}"
    return merged_df



def get_folds(
    df: pd.DataFrame,
    k: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    df = pd.read_csv(config.TRAIN/"train.csv")
    df = df.pivot(
        index = "id",
        columns = "class",
        values = "segmentation"
    ).reset_index()
    df[["case", "day", "_", "slice_num"]] = df["id"].str.split("_",expand=True)
    df = df.drop(columns=["_"])
    df["slice_num"] = df["slice_num"].astype(int)
    df["has_mask"] = df[["large_bowel", "small_bowel", "stomach"]].notna().any(axis=1).astype(int)
    df = attach_file_metadata(df)
    sgkf = StratifiedGroupKFold(
        n_splits = k,
        shuffle = True,
        random_state = random_state
    )
    df["fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(X=df, y=df["has_mask"], groups=df["case"])
    ):
        df.loc[val_idx, "fold"] = fold
    return df





    




