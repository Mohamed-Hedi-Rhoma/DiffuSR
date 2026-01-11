import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

class CosineNoiseScheduler(nn.Module):
    def __init__(self, timesteps=1000, s=0.008):
        super().__init__()
        self.timesteps = timesteps
        
        # Compute cosine schedule
        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((steps / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]  # Normalize
        
        # Compute alphas and betas
        alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
        
        # CRITICAL FIX: Clip alphas to prevent division by near-zero
        alphas = torch.clamp(alphas, min=1e-8, max=1.0)
        
        betas = 1 - alphas
        
        # Recompute alphas_cumprod after clipping (to maintain consistency)
        alphas_cumprod_clipped = torch.cumprod(alphas, dim=0)
        # Prepend 1.0 for t=0
        alphas_cumprod_clipped = torch.cat([torch.tensor([1.0]), alphas_cumprod_clipped])
        
        # Register buffers
        self.register_buffer('alphas_cumprod', alphas_cumprod_clipped)  # [1001]
        self.register_buffer('betas', betas)  # [1000]
        self.register_buffer('alphas', alphas)  # [1000]
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod_clipped))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod_clipped))
    
    def add_noise(self, x_0, noise, t):
        """
        Add noise to clean image at timestep t
        x_0: [B, C, H, W] clean image
        noise: [B, C, H, W] random noise ~ N(0, I)
        t: [B] timesteps (0 to 999)
        Returns: [B, C, H, W] noisy image
        """
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha_cumprod_t * x_0 + sqrt_one_minus_alpha_cumprod_t * noise
    
    def remove_noise(self, x_t, predicted_noise, t):
        """
        Remove noise - simplified CORRECT version using DDIM
        """
        # At t=0, return predicted x_0 directly
        if t[0] == 0:
            sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
            pred_x0 = (x_t - sqrt_one_minus_alpha_cumprod_t * predicted_noise) / sqrt_alpha_cumprod_t
            #pred_x0 = torch.clamp(pred_x0, -3.0, 3.0)
            return pred_x0
        
        # Get values for current and previous timestep
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_alpha_cumprod_t_prev = self.sqrt_alphas_cumprod[t - 1].view(-1, 1, 1, 1)
        
        # Predict x_0 from x_t
        pred_x0 = (x_t - sqrt_one_minus_alpha_cumprod_t * predicted_noise) / sqrt_alpha_cumprod_t
        #pred_x0 = torch.clamp(pred_x0, -3.0, 3.0)
        
        # Compute x_{t-1} using DDIM formula (deterministic, simpler)
        sqrt_one_minus_alpha_cumprod_t_prev = self.sqrt_one_minus_alphas_cumprod[t - 1].view(-1, 1, 1, 1)
        x_t_prev = sqrt_alpha_cumprod_t_prev * pred_x0 + sqrt_one_minus_alpha_cumprod_t_prev * predicted_noise
        
        return x_t_prev


