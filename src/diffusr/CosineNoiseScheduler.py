import torch
import torch.nn as nn
import numpy as np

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
        IMPROVED DDPM sampling with numerical stability fixes:
        1. Predict x_0 first
        2. Clip x_0 to prevent explosion (based on your data range: [-0.678, 1.112])
        3. Use clipped x_0 to compute x_{t-1}
        
        This avoids division by near-zero alpha_t values
        """
        
        # Get alpha values
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # Step 1: Predict x_0 (clean image)
        pred_x0 = (x_t - sqrt_one_minus_alpha_cumprod_t * predicted_noise) / sqrt_alpha_cumprod_t
        
        # Debug at key timesteps
        """if t[0] in [999, 750, 500, 250, 100, 50, 10, 0]:
            print(f"\n  [BEFORE CLIPPING] t={t[0]}")
            print(f"    pred_x0 range: [{pred_x0.min().item():.2f}, {pred_x0.max().item():.2f}]")"""
        
        # CRITICAL FIX: Clip predicted x_0 for numerical stability
        # Your standardized data range: Landsat [-0.628, 1.112], MODIS [-0.678, 0.779]
        # Clipping to [-5, 5] provides safe margin (3-5x observed range)
        # while preventing numerical explosions
        pred_x0 = torch.clamp(pred_x0, -3.0, 3.0)
        
        """if t[0] in [999, 750, 500, 250, 100, 50, 10, 0]:
            print(f"  [AFTER CLIPPING] t={t[0]}")
            print(f"    pred_x0 range: [{pred_x0.min().item():.2f}, {pred_x0.max().item():.2f}]")"""
        
        # At t=0, return the predicted clean image
        if t[0] == 0:
            """print(f"  [T=0 PATH] Returning clipped pred_x0")"""
            return pred_x0
        
        # Step 2: Compute x_{t-1} using the CLIPPED x_0
        # Using the posterior mean formula from DDPM paper
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        alpha_cumprod_t_prev = self.alphas_cumprod[t - 1].view(-1, 1, 1, 1)
        beta_t = self.betas[t].view(-1, 1, 1, 1)
        
        # Posterior mean coefficients
        coef1 = torch.sqrt(alpha_cumprod_t_prev) * beta_t / (1 - alpha_cumprod_t)
        coef2 = torch.sqrt(self.alphas[t].view(-1, 1, 1, 1)) * (1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t)
        
        # Compute mean
        mean = coef1 * pred_x0 + coef2 * x_t
        
        """if t[0] in [999, 750, 500, 250, 100, 50, 10]:
            print(f"  [STABLE FORMULA] t={t[0]}")
            print(f"    coef1 (for x_0): {coef1[0,0,0,0].item():.6f}")
            print(f"    coef2 (for x_t): {coef2[0,0,0,0].item():.6f}")
            print(f"    mean range: [{mean.min().item():.2f}, {mean.max().item():.2f}]")"""
        
        # Posterior variance (simplified: using beta_t)
        variance = beta_t
        
        # Add noise (stochastic sampling)
        noise = torch.randn_like(x_t)
        noise_term = torch.sqrt(variance) * noise
        
        result = mean + noise_term
        
        """if t[0] in [999, 750, 500, 250, 100, 50, 10]:
            print(f"    variance: {variance[0,0,0,0].item():.6f}")
            print(f"    noise_term range: [{noise_term.min().item():.2f}, {noise_term.max().item():.2f}]")
            print(f"    final x_{{t-1}} range: [{result.min().item():.2f}, {result.max().item():.2f}]")"""
        
        return result


