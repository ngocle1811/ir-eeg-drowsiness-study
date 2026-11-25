import torch
from torch import nn
from utils import CFG

class CameraScreening(nn.Module):
    """E30: eye-image descriptors trained exclusively with session KSS."""
    def __init__(self,mode='E30'):
        super().__init__();assert mode=='E30'
        self.encoder=nn.Sequential(nn.Conv2d(1,4,3,2,1),nn.ReLU(),nn.Conv2d(4,8,3,2,1),nn.ReLU(),
                                   nn.Conv2d(8,8,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.adapter=nn.Sequential(nn.Linear(18,16),nn.ReLU())
        self.temporal=nn.Sequential(nn.Conv1d(16,8,5,2,2),nn.ReLU(),nn.Conv1d(8,16,5,2,2),nn.ReLU())
        self.head=nn.Linear(16,2)

    def forward(self,x,missing):
        b,t,e,h,w=x.shape
        z=torch.cat([self.encoder(c) for c in x.reshape(-1,1,h,w).split(CFG['frame_chunk'])]).reshape(b,t,e,8)
        z=z*(1-missing[...,None])
        z=self.adapter(torch.cat([z.flatten(2),missing],-1))
        return self.head(self.temporal(z.transpose(1,2)).mean(-1))
