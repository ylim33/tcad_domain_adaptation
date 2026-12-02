"""2D Fourier Neural Operator Backbone with Latent Feature Bottleneck for Domain Adaptation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier spectral convolution layer."""

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int):
        super().__init__()
        self.out_ch = out_ch
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, nx, ny = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.out_ch, nx, ny // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, nx // 2)
        m2 = min(self.modes2, ny // 2 + 1)
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.w1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.w2[:, :, -m1:, :m2])
        return torch.fft.irfft2(out_ft, s=(nx, ny))


class FNOBlock2d(nn.Module):
    """Residual spectral block with GroupNorm and GELU."""

    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes1, modes2)
        self.pw = nn.Conv2d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.gelu(self.norm(self.spec(x) + self.pw(x)))


class FNOEncoderOperator2d(nn.Module):
    """PI-FNO backbone outputting (psi_2d, log_n_2d, log_id, latent_feat).

    Input channels (8):
      [X_norm, Y_norm, si_mask, doping_norm, eps_norm, Vgs, Vds, tsi_norm]
    """

    def __init__(
        self,
        in_channels: int = 8,
        width: int = 32,
        modes1: int = 12,
        modes2: int = 8,
        n_layers: int = 3,
        feat_dim: int = 64,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.lift = nn.Sequential(nn.Conv2d(in_channels, width, 1), nn.GELU())
        self.blocks = nn.ModuleList([FNOBlock2d(width, modes1, modes2) for _ in range(n_layers)])

        # Latent feature bottleneck for domain alignment (MMD / DANN / PR-CDAN)
        self.bottleneck = nn.Sequential(
            nn.Linear(width * 2 + 3, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
        )

        # Broadcast latent conditioning back into 2D field decoder
        self.feat_to_2d = nn.Linear(feat_dim, width)
        self.field_head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, 2, 1),  # [psi(x,y), log10(n/ni)/10]
        )
        self.current_head = nn.Sequential(
            nn.Linear(feat_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),  # log10(Id [uA/um])
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.lift(x)
        for blk in self.blocks:
            h = blk(h)

        # Pool inside & across spatial grid + scalar physical context [Vgs, Vds, tsi_norm]
        h_mean = h.mean(dim=(-2, -1))
        h_max = h.amax(dim=(-2, -1))
        ctx = x[:, 5:8, 0, 0]  # (B, 3)
        feat = self.bottleneck(torch.cat([h_mean, h_max, ctx], dim=-1))

        # Modulate 2D spatial features with aligned bottleneck representation
        h_dec = h + self.feat_to_2d(feat).unsqueeze(-1).unsqueeze(-1)
        fields = self.field_head(h_dec)
        psi_pred = fields[:, 0:1]
        log_n_pred = fields[:, 1:2]
        log_id_pred = self.current_head(feat)

        return psi_pred, log_n_pred, log_id_pred, feat
