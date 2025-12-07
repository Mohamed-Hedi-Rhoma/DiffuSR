import torch
import torch.nn as nn
import math


class TimeEmbedding(nn.Module):
    def __init__(self, embedding_dim=512, time_dim=256):
        """
        Time embedding module using sinusoidal encoding + MLP projection
        
        Args:
            embedding_dim: Final output dimension (512)
            time_dim: Dimension of sinusoidal encoding (256)
        """
        super().__init__()
        
        self.time_dim = time_dim
        self.embedding_dim = embedding_dim
        
        # MLP to project sinusoidal embedding to model dimension
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, embedding_dim * 4),  # Expand
            nn.GELU(),
            nn.Linear(embedding_dim * 4, embedding_dim)  # Project back
        )
    
    def sinusoidal_embedding(self, timesteps):
        """
        Create sinusoidal positional embeddings
        
        Args:
            timesteps: [B] - tensor of timestep integers
            
        Returns:
            embeddings: [B, time_dim] - sinusoidal embeddings
        """
        device = timesteps.device
        half_dim = self.time_dim // 2
        
        # Create frequency bands
        # Formula: 1 / (10000 ^ (2i / time_dim))
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        
        # Multiply timesteps by frequencies
        # timesteps: [B] -> [B, 1]
        # emb: [half_dim] -> [1, half_dim]
        # Result: [B, half_dim]
        emb = timesteps[:, None].float() * emb[None, :]
        
        # Apply sin and cos
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # [B, time_dim]
        
        return emb
    
    def forward(self, timesteps):
        """
        Forward pass
        
        Args:
            timesteps: [B] - tensor of timestep integers (0 to T)
            
        Returns:
            time_emb: [B, embedding_dim] - time embeddings
        """
        # Step 1: Sinusoidal encoding
        t_emb = self.sinusoidal_embedding(timesteps)  # [B, time_dim]
        
        # Step 2: MLP projection
        t_emb = self.mlp(t_emb)  # [B, embedding_dim]
        
        return t_emb


# Test the module
if __name__ == "__main__":
    # Create time embedding module
    time_emb = TimeEmbedding(embedding_dim=512, time_dim=256)
    
    # Test with random timesteps
    batch_size = 4
    timesteps = torch.randint(0, 1000, (batch_size,))
    
    print(f"Input timesteps: {timesteps}")
    print(f"Input shape: {timesteps.shape}")
    
    # Forward pass
    embeddings = time_emb(timesteps)
    
    print(f"Output embeddings shape: {embeddings.shape}")
    print(f"Expected: torch.Size([{batch_size}, 512])")
    
    # Check different timesteps produce different embeddings
    t1 = time_emb(torch.tensor([0]))
    t2 = time_emb(torch.tensor([500]))
    t3 = time_emb(torch.tensor([999]))
    
    print(f"\nEmbedding at t=0:   {t1[0, :5]}")  # First 5 values
    print(f"Embedding at t=500: {t2[0, :5]}")
    print(f"Embedding at t=999: {t3[0, :5]}")
    print("(Should be different!)")