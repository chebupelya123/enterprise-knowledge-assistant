import torch

class RerankerCollator:

    def __init__(self, tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        queries = []
        documents = []

        for item in batch:
            queries.extend([
                item["query"],
                item["query"],
            ])
            documents.extend([
                item["positive"],
                item["negative"],
            ])

        encoded = self.tokenizer(
            queries,
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return encoded