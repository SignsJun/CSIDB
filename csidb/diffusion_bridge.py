"""Field-space implementation of the archived four-step diffusion bridge."""

import numpy as np
import torch
from torch import nn


class CoarseStateBridge(nn.Module):
    def __init__(self, steps=4, sigma=2.0, min_noise_level=0.2,
                 terminal_sqrt_gamma=0.99, schedule_power=0.3, weighted_mse=False):
        super().__init__()
        if steps < 2 or sigma <= 0 or schedule_power <= 0:
            raise ValueError("Expected at least two steps and positive sigma and schedule power.")
        start = min(min_noise_level / sigma, min_noise_level)
        if not 0 < start < terminal_sqrt_gamma <= 1:
            raise ValueError("The bridge schedule must be positive, increasing and at most one.")

        # Legacy sqrt_etas is sqrt(Gamma). Index 0 is the first noisy state.
        times = np.linspace(0, 1, steps) ** schedule_power * (steps - 1)
        ratio = np.exp(np.log(terminal_sqrt_gamma / start) / (steps - 1))
        sqrt_gamma = np.power(ratio, times) * start
        gamma = sqrt_gamma ** 2
        previous = np.r_[0, gamma[:-1]]
        increment = gamma - previous
        variance = sigma ** 2 * previous / gamma * increment
        clipped_variance = np.r_[variance[1], variance[1:]]
        coefficients = {
            "gamma": gamma,
            "noise_std": sigma * sqrt_gamma,
            "state_weight": previous / gamma,
            "endpoint_weight": increment / gamma,
            "log_variance": np.log(clipped_variance),
            "loss_weight": 0.5 / clipped_variance * (increment / gamma) ** 2,
        }
        for name, values in coefficients.items():
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float32))
        self.steps = steps
        self.weighted_mse = weighted_mse

    def forward_state(self, x_0, y, t, noise):
        r_0 = x_0 - y
        return x_0 - self.gamma[t, None, None, None] * r_0 + self.noise_std[t, None, None, None] * noise

    def endpoint_loss(self, predictor, x_0, y, ocean_mask=None):
        t = torch.randint(self.steps, (x_0.shape[0],), device=x_0.device)
        x_t = self.forward_state(x_0, y, t, torch.randn_like(x_0))
        x_0_hat = predictor(x_t, t, y, ocean_mask)
        error = (x_0_hat.float() - x_0).square()
        if ocean_mask is None:
            loss = error.mean(dim=(1, 2, 3))
        else:
            # The ocean trainer sums components over valid grid cells per sample.
            loss = (error * ocean_mask).sum(dim=(1, 2, 3)) / ocean_mask.sum(dim=(1, 2, 3)).clamp_min(1)
        if self.weighted_mse:
            loss = loss * self.loss_weight[t]
        return loss.mean()

    @torch.no_grad()
    def sample(self, predictor, y, ocean_mask=None, generator=None):
        x_t = y + self.noise_std[-1] * torch.randn(
            y.shape, device=y.device, dtype=y.dtype, generator=generator
        )
        for step in reversed(range(self.steps)):
            t = torch.full((y.shape[0],), step, device=y.device, dtype=torch.long)
            x_0_hat = predictor(x_t, t, y, ocean_mask).float()
            noise = torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
            # At the clean endpoint the posterior variance is zero.
            if step > 0:
                mean = self.state_weight[step] * x_t + self.endpoint_weight[step] * x_0_hat
                x_t = mean + torch.exp(0.5 * self.log_variance[step]) * noise
        return x_0_hat
