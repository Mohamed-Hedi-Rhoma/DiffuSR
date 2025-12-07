import torch
import torch.nn as nn
from diffusr.LandsatEncoder import LandsatEncoder
from diffusr.modis_encoder import MODISEncoder
from diffusr.angle_encoder import angle_encoder
from diffusr.TimeEmbedding import TimeEmbedding
from diffusr.transformer_block import TransformerBlock
from diffusr.landsat_decoder import LandsatDecoder
class DiffusionModel(nn.Module):
    def __init__(
        self,
        # Encoder parameters
        landsat_channels=6,
        modis_250_channels=2,
        modis_500_channels=4,
        embedding_dim=512,
        patch_size=8,
        
        # Transformer parameters
        n_layers=6,
        n_heads=8,
        dropout=0.1,
        
        # Time embedding parameters
        time_dim=256,
        
        # Decoder parameters
        out_channels=6
    ):
        super().__init__()
        
        # 1. Encoders
        
        
        self.landsat_encoder = LandsatEncoder(
            in_channels=landsat_channels,
            embedding_dim=embedding_dim,
            patch_size=patch_size
        )
        
        self.modis_encoder = MODISEncoder(
            in_channel_250=modis_250_channels,
            in_channel_500=modis_500_channels,
            embedding_dim=embedding_dim
        )
        
        self.angle_encoder = angle_encoder(
            embd_dim=embedding_dim,
            hidden_dim=128
        )
        
        self.time_embedding = TimeEmbedding(
            embedding_dim=embedding_dim,
            time_dim=time_dim
        )
        
        # 2. Transformer Blocks
        
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                n_embd=embedding_dim,
                n_head=n_heads,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])
        
        # 3. Decoder
        
        
        self.decoder = LandsatDecoder(
            embedding_dim=embedding_dim,
            out_channels=out_channels
        )
    
    def forward(self, landsat_noisy, modis_250, modis_500, angles_modis, angles_landsat, timesteps):
        """
        Forward pass of the diffusion model
        
        Args:
            landsat_noisy: [B, 6, 256, 256] - noisy Landsat image at timestep t
            modis_250: [B, 2, 32, 32] - MODIS 250m bands
            modis_500: [B, 4, 16, 16] - MODIS 500m bands
            angles_modis: [B, 4] - MODIS viewing angles
            angles_landsat: [B, 4] - Landsat viewing angles
            timesteps: [B] - diffusion timesteps
            
        Returns:
            predicted_noise: [B, 6, 256, 256] - predicted noise
        """
        
        # 1. Encode Landsat (noisy)
        landsat_tokens = self.landsat_encoder(landsat_noisy)  # [B, 1024, 512]
        
        # 2. Encode MODIS
        modis_tokens = self.modis_encoder(modis_250, modis_500)  # [B, 1280, 512]
        
        # 3. Encode Angles
        angle_tokens = self.angle_encoder(angles_modis, angles_landsat)  # [B, 2, 512]
        
        # 4. Encode Time
        time_emb = self.time_embedding(timesteps)  # [B, 512]
        
        # 5. Create context (MODIS + angles)
        context = torch.cat([modis_tokens, angle_tokens], dim=1)  # [B, 1282, 512]
        
        # 6. Pass through Transformer blocks
        out = landsat_tokens
        for block in self.transformer_blocks:
            out = block(out, context, time_emb)  # [B, 1024, 512]
        
        # 7. Decode to predict noise
        predicted_noise = self.decoder(out)  # [B, 6, 256, 256]
        
        return predicted_noise


# Test the full model
if __name__ == "__main__":
    # Create model
    model = DiffusionModel(
        n_layers=6,
        n_heads=8,
        dropout=0.1
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Create dummy inputs
    batch_size = 2
    landsat_noisy = torch.randn(batch_size, 6, 256, 256)
    modis_250 = torch.randn(batch_size, 2, 32, 32)
    modis_500 = torch.randn(batch_size, 4, 16, 16)
    angles_modis = torch.randn(batch_size, 4)
    angles_landsat = torch.randn(batch_size, 4)
    timesteps = torch.randint(0, 1000, (batch_size,))
    
    # Forward pass
    print("\nTesting forward pass...")
    predicted_noise = model(
        landsat_noisy, 
        modis_250, 
        modis_500, 
        angles_modis, 
        angles_landsat, 
        timesteps
    )
    
    print(f"Input shape: {landsat_noisy.shape}")
    print(f"Output shape: {predicted_noise.shape}")
    print(f"Expected: torch.Size([{batch_size}, 6, 256, 256])")
    
    if predicted_noise.shape == landsat_noisy.shape:
        print("\n✓ Model architecture is correct!")
    else:
        print("\n✗ Shape mismatch!")