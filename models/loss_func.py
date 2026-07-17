import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class BPRLoss(nn.Module):
    def __init__(self, gamma=1e-10):
        super(BPRLoss, self).__init__()
        self.gamma = gamma

    def forward(self, pos_score, neg_score):
        loss = -torch.log(self.gamma + torch.sigmoid(pos_score - neg_score)).mean()
        return loss

def InfoNCELoss(view1, view2, temperature: float, b_cos: bool = True):
    if b_cos:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)

    pos_score = (view1 @ view2.T) / temperature
    score = torch.diag(F.log_softmax(pos_score, dim=1))
    return -score.mean()

def _L2_loss_mean(x):
    return torch.mean(torch.sum(torch.pow(x, 2), dim=1, keepdim=False) / 2.)
# 新添加
def InfoNCELoss_with_hard_neg(view1, view2, hard_neg, temperature: float,
                              hard_weight: float = 1.0, b_cos: bool = True):
    if b_cos:
        view1 = F.normalize(view1, dim=1)
        view2 = F.normalize(view2, dim=1)
        hard_neg = F.normalize(hard_neg, dim=1)

    sim_matrix = (view1 @ view2.T) / temperature
    hard_sim = (view1 * hard_neg).sum(dim=-1, keepdim=True) / temperature * hard_weight
    full_sim = torch.cat([sim_matrix, hard_sim], dim=1)

    labels = torch.arange(view1.size(0), device=view1.device)
    return F.cross_entropy(full_sim, labels)

# 
def sce_loss(x, y, alpha=3):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)

    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)

    loss = loss.mean()
    return loss