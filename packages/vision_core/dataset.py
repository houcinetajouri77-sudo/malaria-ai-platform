from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class MalariaDataset(Dataset):
    """Dataset PyTorch basé sur les fichiers CSV générés sans data leakage."""

    def __init__(
        self,
        csv_path: str | Path,
        data_dir: str | Path,
        transform: Optional[Callable] = None,
    ):
        self.df = pd.read_csv(csv_path)
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.data_dir / row["relative_path"]
        image = Image.open(img_path).convert("RGB")
        label = int(row["label_idx"])

        if self.transform:
            image = self.transform(image)

        return image, label