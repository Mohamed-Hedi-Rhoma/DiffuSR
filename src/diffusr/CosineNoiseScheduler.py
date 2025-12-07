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
        betas = 1 - alphas
        
        # Register as buffers (not trainable, but moves with model to GPU)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod[1:])
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod[1:]))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1 - alphas_cumprod[1:]))
    
    def add_noise(self, x_0, noise, t):
        """
        Add noise to clean image at timestep t
        x_0: [B, C, H, W] clean image
        noise: [B, C, H, W] random noise ~ N(0, I)
        t: [B] timesteps
        Returns: [B, C, H, W] noisy image
        """
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha_cumprod_t * x_0 + sqrt_one_minus_alpha_cumprod_t * noise
    
    def remove_noise(self, x_t, predicted_noise, t):
        """
        Remove noise from noisy image (one denoising step)
        x_t: [B, C, H, W] noisy image
        predicted_noise: [B, C, H, W] noise predicted by model
        t: [B] timesteps
        Returns: [B, C, H, W] less noisy image x_{t-1}
        """
        alpha_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # Predicted x_0
        pred_x0 = (x_t - sqrt_one_minus_alpha_cumprod_t * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        
        # Compute x_{t-1}
        if t[0] > 0:
            noise = torch.randn_like(x_t)
            alpha_cumprod_prev = self.alphas_cumprod[t - 1].view(-1, 1, 1, 1)
            sigma_t = torch.sqrt((1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t) * (1 - alpha_t))
            mean = torch.sqrt(alpha_cumprod_prev) * pred_x0 + torch.sqrt(1 - alpha_cumprod_prev - sigma_t**2) * predicted_noise
            return mean + sigma_t * noise
        else:
            return pred_x0


# Test it
scheduler = CosineNoiseScheduler(timesteps=1000)

# Simulate a batch
x_0 = torch.randn(4, 6, 256, 256)  # Clean Landsat
noise = torch.randn_like(x_0)
t = torch.randint(0, 1000, (4,))  # Random timesteps

# Add noise
x_t = scheduler.add_noise(x_0, noise, t)

print(f"Clean image range: [{x_0.min():.3f}, {x_0.max():.3f}]")
print(f"Noisy image range: [{x_t.min():.3f}, {x_t.max():.3f}]")
print(f"Timesteps: {t}")