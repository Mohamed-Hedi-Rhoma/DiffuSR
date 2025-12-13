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
        landsat_channels=6,
        modis_250_channels=2,
        modis_500_channels=4,
        embedding_dim=512,
        patch_size=8,
        n_layers=6,
        n_heads=8,
        dropout=0.1,
        time_dim=256,
        out_channels=6
    ):
        super().__init__()
        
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
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                n_embd=embedding_dim,
                n_head=n_heads,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])
        
        self.decoder = LandsatDecoder(
            embedding_dim=embedding_dim,
            out_channels=out_channels
        )
    
    def forward(self, landsat_noisy, modis_250, modis_500, angles_modis, angles_landsat, timesteps):
        
        # Encode inputs
        landsat_tokens = self.landsat_encoder(landsat_noisy)  # [B, 1024, 512]
        modis_tokens = self.modis_encoder(modis_250, modis_500)  # [B, 1280, 512]
        angle_tokens = self.angle_encoder(angles_modis, angles_landsat)  # [B, 2, 512]
        time_emb = self.time_embedding(timesteps)  # [B, 512]
        
        context = torch.cat([modis_tokens, angle_tokens], dim=1)  # [B, 1282, 512]
        
        skip_connections = []
        skip_connections.append(landsat_tokens)  # [B, 1024, 512]
        
        out = landsat_tokens  # [B, 1024, 512]
        
        # Encoder path
        for i in range(len(self.transformer_blocks) // 2):
            out = self.transformer_blocks[i](out, context, time_emb)  # [B, 1024, 512]
            skip_connections.append(out)  # [B, 1024, 512]
        
        # Bottleneck
        bottleneck_idx = len(self.transformer_blocks) // 2
        out = self.transformer_blocks[bottleneck_idx](out, context, time_emb)  # [B, 1024, 512]
        
        # Decoder path
        for i in range(len(self.transformer_blocks) // 2 + 1, len(self.transformer_blocks)):
            skip = skip_connections.pop()  # [B, 1024, 512]
            out = torch.cat([out, skip], dim=-1)  # [B, 1024, 1024]
            out = self.transformer_blocks[i](out, context, time_emb)  # [B, 1024, 512]
        
        # Final decoder
        final_skip = skip_connections.pop()  # [B, 1024, 512]
        out = torch.cat([out, final_skip], dim=-1)  # [B, 1024, 1024]
        predicted_noise = self.decoder(out,modis_250,modis_500)  # [B, 6, 256, 256]
        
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