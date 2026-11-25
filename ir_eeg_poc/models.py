import torch
from torch import nn
from common import CFG

class TinyCamera(nn.Module):
    def __init__(self,mean=0.,std=1.):
        super().__init__()
        self.register_buffer('mean',torch.tensor(float(mean)))
        self.register_buffer('std',torch.tensor(float(std)))
        self.net=nn.Sequential(
            nn.Conv2d(CFG['frames_per_window'],8,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv2d(8,16,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv2d(16,16,3,stride=2,padding=1),nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(16,2))
    def forward(self,x):
        return self.net((x-self.mean)/self.std)
