import torch
import torch.nn.functional as F


def pairwise_ranking_loss(scores: torch.Tensor) -> torch.Tensor:
    if scores.numel() % 2 != 0:
        raise ValueError(f"scores must have even number of elements")

    paired_scores = scores.reshape(-1,2)

    positive_scores = paired_scores[:,0]
    negative_scores = paired_scores[:,1]

    differences = positive_scores - negative_scores

    loss = F.softplus(-differences).mean()

    return loss
