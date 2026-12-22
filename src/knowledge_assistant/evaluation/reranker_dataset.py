import json
from pathlib import Path

from torch.utils.data import Dataset


class RerankerDataset(Dataset):

    def __init__(self, dataset_path: Path):
        with dataset_path.open("r", encoding="utf-8") as f:
            self.data = json.load(f)


    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]

        return {
            "query": item["query"],
            "positive": item["positive"],
            "negative": item["negative"],
        }