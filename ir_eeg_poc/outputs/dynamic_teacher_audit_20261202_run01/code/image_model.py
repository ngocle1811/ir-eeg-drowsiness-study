import torch
from torch import nn
class MrlEyeCNN64v3(nn.Module):
    """Lightweight 64x64 IR eye CNN baseline (~66K params) trained cleanly on deduplicated MRL."""
    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor, return_emb: bool = False):
        emb = self.net(x).flatten(1)
        logit = self.fc(self.drop(emb)).squeeze(-1)
        return (logit, emb) if return_emb else logit