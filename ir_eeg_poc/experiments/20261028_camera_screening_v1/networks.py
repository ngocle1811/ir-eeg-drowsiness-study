import torch
from torch import nn

from utils import CFG


class CameraScreening(nn.Module):
    """New shared temporal design. This is not the historical TinyCamera."""
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode.startswith('I'):
            self.encoder=nn.Sequential(nn.Conv2d(1,4,5,4,2),nn.ReLU(),nn.Conv2d(4,8,3,2,1),nn.ReLU(),
                                       nn.Conv2d(8,16,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            self.adapter=nn.Sequential(nn.Linear(17,16),nn.ReLU())
        else:
            self.adapter=nn.Sequential(nn.Linear(4,16),nn.ReLU())
        self.temporal=nn.Sequential(nn.Conv1d(16,8,5,2,2),nn.ReLU(),nn.Conv1d(8,16,5,2,2),nn.ReLU())
        self.head=nn.Linear(16,2)

    def forward(self,x,missing=None):
        if self.mode.startswith('I'):
            b,t=x.shape[:2]
            flat=x.reshape(b*t,1,64,64)
            z=torch.cat([self.encoder(c) for c in flat.split(CFG['frame_chunk'])]).reshape(b,t,16)
            z=self.adapter(torch.cat([z,missing[:,:,None]],dim=-1))
        else:
            z=self.adapter(x)
        return self.head(self.temporal(z.transpose(1,2)).mean(-1))
