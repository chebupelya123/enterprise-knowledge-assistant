import torch
from torch import nn
from transformers import AutoModelForSequenceClassification


class TrainableReranker(nn.Module):
    def __init__(
        self,
        model_name="Horizon-Labs/multilingual-reranker-small",
    ):
        super().__init__()

        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            model_name
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        return outputs.logits.squeeze(-1)