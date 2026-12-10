import torch
from torch import nn
import torch.nn.functional as F
class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-padding only so step t depends ONLY on <= t)."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)

class FullfaceTCNGRUCausal(nn.Module):
    """Strictly causal TCN-GRU supporting BOTH:
    - ordered_halves=False: v2.1 baseline (mean across two 30s halves)
    - ordered_halves=True:  v3.2 candidate preserving temporal order [h1, h2, h2 - h1]
    Uses LayerNorm only (exact single-vs-batch invariance).
    """
    def __init__(self, in_dim: int = 24, hidden_dim: int = 32, dropout: float = 0.30,
                 aux_dim: int = 0, ordered_halves: bool = False):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.aux_dim = aux_dim
        self.ordered_halves = ordered_halves
        self.tcn1 = CausalConv1d(in_dim, hidden_dim, kernel_size=3, dilation=1)
        self.tcn2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.ln = nn.LayerNorm(hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)

        head_in = hidden_dim * 3 if ordered_halves else hidden_dim
        self.head_cls = nn.Linear(head_in, 1)
        self.head_reg = nn.Linear(head_in, 1)
        self.head_aux = nn.Linear(head_in, aux_dim) if aux_dim > 0 else None

    def encode_30s_steps(self, x30: torch.Tensor) -> torch.Tensor:
        """Return causal per-step sequence [N, T, H] for step-level causality testing."""
        z = x30.transpose(1, 2)
        z = self.drop(F.relu(self.tcn1(z)))
        z = self.drop(F.relu(self.tcn2(z)))
        out, _ = self.gru(z.transpose(1, 2))
        return self.ln(out)

    def encode_30s(self, x30: torch.Tensor) -> torch.Tensor:
        out = self.encode_30s_steps(x30)
        w = torch.softmax(self.attn(out), dim=1)
        return (w * out).sum(dim=1)

    def forward(self, x: torch.Tensor, return_all: bool = False):
        # x: [B, S=2, T=15, D]
        B, S, T, D = x.shape
        h = self.encode_30s(x.reshape(B * S, T, D)).reshape(B, S, self.hidden_dim)
        if self.ordered_halves:
            h_ord = torch.cat([h[:, 0], h[:, 1], h[:, 1] - h[:, 0]], dim=-1)  # [B, 3H]
            p_agg = torch.sigmoid(self.head_cls(h_ord).squeeze(-1))
            r_agg = self.head_reg(h_ord).squeeze(-1)
            aux_agg = self.head_aux(h_ord) if self.head_aux is not None else None
        else:
            p_agg = torch.sigmoid(self.head_cls(h).squeeze(-1)).mean(dim=1)
            r_agg = self.head_reg(h).squeeze(-1).mean(dim=1)
            aux_agg = self.head_aux(h).mean(dim=1) if self.head_aux is not None else None
        if not return_all:
            return p_agg
        return p_agg, r_agg, aux_agg

    def strip_auxiliary_head(self):
        self.head_aux = None
        self.aux_dim = 0