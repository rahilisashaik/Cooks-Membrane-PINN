import torch 
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_SIZES = [64] * 4

class CookPINN(nn.Module):
    def __init__(self, in_dim=2, out_dim=2, hidden_sizes=HIDDEN_SIZES):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())  
            prev = h

        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
            
