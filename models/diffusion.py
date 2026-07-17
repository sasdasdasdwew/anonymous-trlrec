from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    # NOTE: `a` is expected to be on the same device as `t`
    # to avoid GPU<->CPU sync (performance critical in RL sampling).
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = (self.dim // 2) + 1
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb[:, :self.dim]


class Block(nn.Module):
    def __init__(self, in_ft, out_ft):
        super(Block, self).__init__()
        self.lin = nn.Linear(in_ft, out_ft)  # 严格复刻：定义但 forward 不使用
        self.time = nn.Sequential(
            nn.SiLU(),
            nn.Linear(out_ft, out_ft * 2)
        )

    def forward(self, h, t):
        t = self.time(t)
        scale, shift = t.chunk(2, dim=1)
        h = (scale + 1) * h + shift
        return h


class Encoder(nn.Module):
    def __init__(self, in_ft, out_ft):
        super(Encoder, self).__init__()
        self.l1 = Block(in_ft, out_ft)
        self.l2 = Block(out_ft, out_ft)

        sinu_pos_emb = SinusoidalPosEmb(out_ft)
        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(out_ft, out_ft),
            nn.GELU(),
            nn.Linear(out_ft, out_ft)
        )

    def forward(self, h, t):
        t = self.time_mlp(t)
        h = self.l1(h, t)
        h = self.l2(h, t)
        return h


class Diffusion(nn.Module):
    def __init__(self, in_feat, out_feat, timesteps=50, loss_type="l1"):
        super(Diffusion, self).__init__()

        self.encoder = Encoder(in_feat, out_feat)
        self.timesteps = timesteps
        self.loss_type = loss_type

        # define beta schedule
        betas = linear_beta_schedule(timesteps=self.timesteps)

        # define alphas
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # Register constants so `.to(device)` moves them correctly.
        self.register_buffer("betas", betas)
        self.register_buffer("sqrt_recip_alphas", sqrt_recip_alphas)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

    def predict_x0(self, x_t, t, pred_noise):
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )
        x0_hat = (x_t - sqrt_one_minus_alphas_cumprod_t * pred_noise) / sqrt_alphas_cumprod_t
        return x0_hat

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, x_start, t, noise=None, loss_type=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        if loss_type is None:
            loss_type = self.loss_type

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.encoder(x_noisy, t)

        if loss_type == 'l1':
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == 'l2':
            loss = F.mse_loss(noise, predicted_noise)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()

        return loss

    def p_losses_x0(self, x_start, t, target_embed=None, noise=None, recon_weight=1.0, align_weight=1.0):
        if noise is None:
            noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        pred_noise = self.encoder(x_noisy, t)
        x0_hat = self.predict_x0(x_noisy, t, pred_noise)

        recon_loss = F.mse_loss(x0_hat, x_start)
        loss = recon_weight * recon_loss

        align_loss = None
        if target_embed is not None:
            align_loss = F.mse_loss(x0_hat, target_embed)
            loss = loss + align_weight * align_loss

        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "align_loss": align_loss,
            "pred_noise": pred_noise,
            "x0_hat": x0_hat,
            "x_noisy": x_noisy,
        }

    def get_time_emb(self, t):
        """RL API: (N,) long timesteps -> (N, out_feat) time embedding."""
        return self.encoder.time_mlp(t.float())

    @torch.no_grad()
    def denoise_step_rl(self, x, t, t_index):
        """RL API: one reverse DDPM step (same as p_sample)."""
        return self.p_sample(self.encoder, x, t, t_index)

    def p_sample(self, model, x, t, t_index):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * model(x, t) / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    def p_sample_loop(self, model, shape):
        device = next(model.parameters()).device
        b = shape[0]
        img = torch.randn(shape, device=device)
        imgs = []

        for i in reversed(range(0, self.timesteps)):
            img = self.p_sample(model, img, torch.full((b,), i, device=device, dtype=torch.long), i)
            imgs.append(img)

        imgs = imgs[::-1]
        steps = [0, int(self.timesteps / 8), int(self.timesteps / 4), int(self.timesteps / 2)]
        out = [imgs[step] for step in steps]
        return out

    @torch.no_grad()
    def sample(self, shape):
        return self.p_sample_loop(self.encoder, shape=shape)

    @torch.no_grad()
    def reconstruct_x0(self, x_start, t=None, t_fixed: int = None, noise: torch.Tensor = None):
        """One-step controlled reconstruction producing x0_hat.

        Args:
            x_start: (N, d)
            t: optional (N,) long per-row timestep in [0, timesteps-1]. If set, overrides t_fixed.
            t_fixed: scalar fallback when t is None; default last step.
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
        x_t = self.q_sample(x_start=x_start, t=t, noise=noise)
        pred_noise = self.encoder(x_t, t)
        x0_hat = self.predict_x0(x_t, t, pred_noise)
        return x0_hat

    def forward(self, input, device):
        t = torch.randint(0, self.timesteps, (input.shape[0],), device=device).long()
        return self.p_losses(input, t)
