import torch
import torch.nn as nn


class LandsatDecoder(nn.Module):
    def __init__(self, embedding_dim=512, out_channels=6):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.out_channels = out_channels
        
        # Input projection for skip connection
        self.input_projection = nn.Linear(embedding_dim * 2, embedding_dim)
        
        # MODIS 500m upsampling: 16x16 -> 32x32
        self.modis_500_upsample = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, padding=1),  # [B, 4, 16, 16] -> [B, 64, 16, 16]
            nn.GELU(),
            nn.Conv2d(64, 64 * 4, kernel_size=3, padding=1),  # [B, 64, 16, 16] -> [B, 256, 16, 16]
            nn.PixelShuffle(2)  # [B, 256, 16, 16] -> [B, 64, 32, 32]
        )
        
        # MODIS 250m upsampling: 32x32 -> 64x64
        self.modis_250_upsample = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),  # [B, 2, 32, 32] -> [B, 32, 32, 32]
            nn.GELU(),
            nn.Conv2d(32, 32 * 4, kernel_size=3, padding=1),  # [B, 32, 32, 32] -> [B, 128, 32, 32]
            nn.PixelShuffle(2)  # [B, 128, 32, 32] -> [B, 32, 64, 64]
        )
        
        # Fusion layer for 32x32 stage
        self.fusion_32 = nn.Conv2d(embedding_dim + 64, embedding_dim, kernel_size=3, padding=1)  # [B, 576, 32, 32] -> [B, 512, 32, 32]
        
        # Stage 1: 32x32 -> 64x64
        self.conv1 = nn.Conv2d(embedding_dim, 256 * 4, kernel_size=3, padding=1)  # [B, 512, 32, 32] -> [B, 1024, 32, 32]
        self.pixel_shuffle1 = nn.PixelShuffle(upscale_factor=2)  # [B, 1024, 32, 32] -> [B, 256, 64, 64]
        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=256)
        self.act1 = nn.GELU()
        
        # Fusion layer for 64x64 stage
        self.fusion_64 = nn.Conv2d(256 + 32, 256, kernel_size=3, padding=1)  # [B, 288, 64, 64] -> [B, 256, 64, 64]
        
        # Stage 2: 64x64 -> 128x128
        self.conv2 = nn.Conv2d(256, 128 * 4, kernel_size=3, padding=1)  # [B, 256, 64, 64] -> [B, 512, 64, 64]
        self.pixel_shuffle2 = nn.PixelShuffle(upscale_factor=2)  # [B, 512, 64, 64] -> [B, 128, 128, 128]
        self.norm2 = nn.GroupNorm(num_groups=16, num_channels=128)
        self.act2 = nn.GELU()
        
        # Stage 3: 128x128 -> 256x256
        self.conv3 = nn.Conv2d(128, out_channels * 4, kernel_size=3, padding=1)  # [B, 128, 128, 128] -> [B, 24, 128, 128]
        self.pixel_shuffle3 = nn.PixelShuffle(upscale_factor=2)  # [B, 24, 128, 128] -> [B, 6, 256, 256]
    
    def forward(self, x, modis_250, modis_500):
        batch_size = x.size(0)
        
        # Handle skip connection
        if x.shape[-1] != self.embedding_dim:
            x = self.input_projection(x)  # [B, 1024, 1024] -> [B, 1024, 512]
        
        # Reshape tokens to spatial
        x = x.transpose(1, 2)  # [B, 1024, 512] -> [B, 512, 1024]
        x = x.reshape(batch_size, self.embedding_dim, 32, 32)  # [B, 512, 32, 32]
        
        # ===== STAGE 0: 32x32 with MODIS 500m injection =====
        modis_500_up = self.modis_500_upsample(modis_500)  # [B, 4, 16, 16] -> [B, 64, 32, 32]
        x = torch.cat([x, modis_500_up], dim=1)  # [B, 512, 32, 32] + [B, 64, 32, 32] -> [B, 576, 32, 32]
        x = self.fusion_32(x)  # [B, 576, 32, 32] -> [B, 512, 32, 32]
        
        # ===== STAGE 1: 32x32 -> 64x64 =====
        out = self.conv1(x)  # [B, 512, 32, 32] -> [B, 1024, 32, 32]
        out = self.pixel_shuffle1(out)  # [B, 1024, 32, 32] -> [B, 256, 64, 64]
        out = self.norm1(out)
        out = self.act1(out)
        
        # ===== STAGE 1: 64x64 with MODIS 250m injection =====
        modis_250_up = self.modis_250_upsample(modis_250)  # [B, 2, 32, 32] -> [B, 32, 64, 64]
        out = torch.cat([out, modis_250_up], dim=1)  # [B, 256, 64, 64] + [B, 32, 64, 64] -> [B, 288, 64, 64]
        out = self.fusion_64(out)  # [B, 288, 64, 64] -> [B, 256, 64, 64]
        
        # ===== STAGE 2: 64x64 -> 128x128 =====
        out = self.conv2(out)  # [B, 256, 64, 64] -> [B, 512, 64, 64]
        out = self.pixel_shuffle2(out)  # [B, 512, 64, 64] -> [B, 128, 128, 128]
        out = self.norm2(out)
        out = self.act2(out)
        
        # ===== STAGE 3: 128x128 -> 256x256 =====
        out = self.conv3(out)  # [B, 128, 128, 128] -> [B, 24, 128, 128]
        out = self.pixel_shuffle3(out)  # [B, 24, 128, 128] -> [B, 6, 256, 256]
        
        return out


# Test
if __name__ == "__main__":
    decoder = LandsatDecoder(embedding_dim=512, out_channels=6)
    
    tokens = torch.randn(2, 1024, 512)
    modis_250 = torch.randn(2, 2, 32, 32)
    modis_500 = torch.randn(2, 4, 16, 16)
    
    output = decoder(tokens, modis_250, modis_500)
    
    print(f"Tokens shape: {tokens.shape}")
    print(f"MODIS 250m shape: {modis_250.shape}")
    print(f"MODIS 500m shape: {modis_500.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected: torch.Size([2, 6, 256, 256])")