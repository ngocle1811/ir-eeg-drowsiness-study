"""PyTorch ports for inspection. No fitting and no implicit preprocessing."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"vendor"))
import torchfile


class ReduceMax(nn.Module):
    def __init__(self, dimension, input_dims):
        super().__init__()
        self.dimension, self.input_dims = dimension, input_dims

    def forward(self, x):
        axis = self.dimension - 1 + (x.ndim == self.input_dims + 1)
        return x.amax(dim=axis)


def read_eye_checkpoint():
    return torchfile.load(
        str(ROOT/"upstream/models/ieye2eld/ieye2eld_0.20510455.net"),
        force_8bytes_long=True,
    )


def convert_eye(checkpoint=None):
    """Convert the serialized inference graph; input must already be normalized."""
    old = read_eye_checkpoint() if checkpoint is None else checkpoint
    modules = []
    for source in old.modules:
        kind = source.torch_typename().decode()
        if kind == "nn.SpatialConvolution":
            dest = nn.Conv2d(source.nInputPlane, source.nOutputPlane,
                             (source.kH, source.kW), (source.dH, source.dW),
                             (source.padH, source.padW))
            dest.weight.data.copy_(torch.from_numpy(source.weight.copy()))
            dest.bias.data.copy_(torch.from_numpy(source.bias.copy()))
        elif kind == "nn.ReLU":
            dest = nn.ReLU()
        elif kind == "nn.SpatialBatchNormalization":
            if source._version_number != 2:
                raise ValueError("Only BatchNormalization version 2 was inspected")
            dest = nn.BatchNorm2d(len(source.running_mean), eps=source.eps,
                                 momentum=source.momentum)
            for key in ("weight", "bias", "running_mean", "running_var"):
                getattr(dest, key).data.copy_(torch.from_numpy(source[key].copy()))
        elif kind == "nn.SpatialMaxPooling":
            dest = nn.MaxPool2d((source.kH, source.kW), (source.dH, source.dW),
                                (source.padH, source.padW), ceil_mode=source.ceil_mode)
        elif kind == "nn.Max":
            dest = ReduceMax(source.dimension, source.nInputDims)
        elif kind == "nn.Linear":
            dest = nn.Linear(source.weight.shape[1], source.weight.shape[0])
            dest.weight.data.copy_(torch.from_numpy(source.weight.copy()))
            dest.bias.data.copy_(torch.from_numpy(source.bias.copy()))
        else:
            raise ValueError("Unimplemented serialized module: "+kind)
        modules.append(dest)
    return nn.Sequential(*modules).eval()


def normalize_eye(images_uint8, training_pixel_mean):
    """No default: the checkpoint's training mean has not been recovered."""
    if training_pixel_mean is None:
        raise ValueError("Original training pixel mean is required, not verified")
    images_uint8 = np.asarray(images_uint8)
    if images_uint8.dtype != np.uint8 or images_uint8.shape[-2:] != (24,24):
        raise ValueError("Expected source grayscale uint8 crops of 24 by 24 pixels")
    mean = float(training_pixel_mean)
    if not np.isfinite(mean) or not 0 <= mean <= 1:
        raise ValueError("Expected verified scalar training mean on the 0..1 scale")
    return torch.from_numpy(images_uint8.astype(np.float32)/255-mean).reshape(-1,1,24,24)


class SigmoidPooling(nn.Module):
    def __init__(self, length, t0, slope):
        super().__init__()
        index = torch.arange(1, length+1, dtype=torch.float64)
        weights = torch.sigmoid(slope*(index-(length-t0)))
        self.register_buffer("weights", (weights/weights.sum()).float())

    def forward(self, x):
        if x.shape[-1] != len(self.weights):
            raise ValueError("Sequence length does not match the registered pooling")
        return (x*self.weights).sum(-1)


class Massoz60Features(nn.Module):
    """Literal channel and kernel dimensions from the public 2018 temporal code."""
    def __init__(self, dropout=.7):
        super().__init__()
        self.first = nn.Sequential(nn.Conv1d(2,32,15,padding=7),nn.ReLU(),nn.BatchNorm1d(32))
        self.pool = nn.MaxPool1d(3,3)
        self.second = nn.Sequential(nn.Conv1d(34,32,15,padding=7),nn.ReLU(),nn.BatchNorm1d(32))
        self.spatial_drop = nn.Dropout1d(dropout/2)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(66,32,31,padding=15),nn.ReLU(),nn.BatchNorm1d(32))
            for _ in range(4)
        ])
        self.pools = nn.ModuleList([SigmoidPooling(600,t0,1.5) for t0 in (50,150,300)])
        self.branch_drop = nn.Dropout(dropout)
        self.mix = nn.Sequential(nn.Linear(128,16),nn.ReLU())
        self.solo = nn.ModuleList([nn.Sequential(nn.Linear(32,16),nn.ReLU()) for _ in range(4)])
        self.out_drop = nn.Dropout(dropout/2)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(m):
        if isinstance(m,(nn.Conv1d,nn.Linear)):
            nn.init.kaiming_normal_(m.weight,nonlinearity="relu")
            nn.init.constant_(m.bias,.01)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (2,1800):
            raise ValueError("Expected batch by two eyes by 1800 samples")
        z = self.pool(torch.cat((x,self.first(x)),dim=1))
        z = self.spatial_drop(torch.cat((z,self.second(z)),dim=1))
        values = []
        for i,branch in enumerate(self.branches):
            feature = branch(z)
            value = self.pools[i](feature) if i < 3 else feature.mean(-1)
            values.append(self.branch_drop(value))
        shared = self.mix(torch.cat(values,dim=1))
        return torch.cat([self.out_drop(torch.cat((solo(value),shared),dim=1))
                          for solo,value in zip(self.solo,values)],dim=1)


class MassozInspiredForecast120(nn.Module):
    """Proposed adaptation, NOT the original Massoz four-output classifier."""
    def __init__(self, dropout=.7):
        super().__init__()
        self.shared60 = Massoz60Features(dropout)
        self.forecast = nn.Linear(256,1)
        nn.init.kaiming_normal_(self.forecast.weight,nonlinearity="linear")
        nn.init.constant_(self.forecast.bias,0)

    def forward(self,x):
        if x.ndim != 3 or x.shape[1:] != (2,3600):
            raise ValueError("Expected two eyes covering 120 seconds at 30 samples/s")
        # Both pieces come from strictly historical input supplied by the caller.
        old = self.shared60(x[:,:,:1800])
        recent = self.shared60(x[:,:,1800:])
        return self.forecast(torch.cat((old,recent),dim=1)).squeeze(-1)

