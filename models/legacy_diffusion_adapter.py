"""Adapter: legacy GaussianDiffusion + Denoise exposed with the same RL API as models.diffusion.Diffusion."""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Project root (parent of models/)
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from Denoise_Model import Denoise, GaussianDiffusion  # noqa: E402


class LegacyDiffusionRLAdapter(nn.Module):
    """RL expects: timesteps, get_time_emb(t), denoise_step_rl(x,t,t_index).

    `denoise` is a registered submodule; `shared_gaussian` lives on SEDIRec as
    `diffusion_process` and is stored here via a plain reference (not registered)
    so one GaussianDiffusion can be shared by two adapters without PyTorch
    stealing submodule ownership.
    """

    def __init__(self, denoise: Denoise, emb_dim: int, shared_gaussian: GaussianDiffusion):
        super().__init__()
        self.denoise = denoise
        self.emb_dim = emb_dim
        object.__setattr__(self, "_gaussian", shared_gaussian)
        te = denoise.time_emb_dim
        self._time_proj = nn.Linear(te, emb_dim) if te != emb_dim else None

    @property
    def gaussian(self) -> GaussianDiffusion:
        return self._gaussian

    @property
    def timesteps(self):
        return self._gaussian.steps

    def get_time_emb(self, t: torch.Tensor) -> torch.Tensor:
        """t: (N,) long; returns (N, emb_dim) for RLStateEncoder."""
        denoise = self.denoise
        device = t.device
        td = denoise.time_emb_dim
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(start=0, end=td // 2, dtype=torch.float32, device=device)
            / (td // 2)
        )
        temp = t.float()[:, None] * freqs[None]
        time_emb = torch.cat([torch.cos(temp), torch.sin(temp)], dim=-1)
        if td % 2:
            time_emb = torch.cat([time_emb, torch.zeros_like(time_emb[:, :1])], dim=-1)
        emb = denoise.emb_layer(time_emb)
        if self._time_proj is not None:
            emb = self._time_proj(emb)
        return emb

    def denoise_step_rl(self, x: torch.Tensor, t: torch.Tensor, t_index: int) -> torch.Tensor:
        """One reverse step matching Denoise_Model GaussianDiffusion.p_sample inner loop (deterministic)."""
        with torch.no_grad():
            model_mean, _ = self._gaussian.p_mean_variance(self.denoise, x, t)
            return model_mean

    @torch.no_grad()
    def reconstruct_x0(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor = None,
        t_fixed: int = None,
        noise: torch.Tensor = None,
    ) -> torch.Tensor:
        """One-step controlled reconstruction producing x0_hat-like output.

        Mirrors GaussianDiffusion.training_losses2 corruption path but returns the
        denoiser output directly. Supports per-row timestep t (N,) long.
        """
        if t is None:
            if t_fixed is None:
                t_fixed = self.timesteps - 1
            t = torch.full(
                (x_start.shape[0],), int(t_fixed), device=x_start.device, dtype=torch.long
            )
        else:
            t = t.to(device=x_start.device, dtype=torch.long)
        if noise is None:
            noise = torch.randn_like(x_start)
        if getattr(self._gaussian, "noise_scale", 1.0) != 0:
            x_t = self._gaussian.q_sample(x_start, t, noise)
        else:
            x_t = x_start
        out = self.denoise(x_t, t)
        return out


def build_denoise_pasted_style(
    emb_dim: int, d_emb_size: int, norm: bool, dropout: float = 0.5
) -> Denoise:
    """Match pasted legacy SEDIRec: out_dims = [emb_dim, emb_dim], in_dims = reverse; time emb = d_emb_size."""
    out_dims = [emb_dim, emb_dim]
    in_dims = out_dims[::-1]
    return Denoise(in_dims, out_dims, d_emb_size, norm=norm, dropout=dropout)


def build_gaussian(config: dict) -> GaussianDiffusion:
    return GaussianDiffusion(
        config['noise_scale'],
        config['noise_min'],
        config['noise_max'],
        config['steps'],
        beta_fixed=config.get('beta_fixed', True),
    )
