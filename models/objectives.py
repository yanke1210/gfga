import torch.nn.functional as F


def compute_mlm(scores, labels):
    return F.cross_entropy(scores, labels)
