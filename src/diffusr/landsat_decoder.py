import torch
import torch.nn as nn


class LandsatDecoder(nn.Module):
    def __init__(self, embedding_dim=512, out_channels=6):
        """
        Decoder using progressive PixelShuffle upsampling
        
        Args:
            embedding_dim: Input dimension (512)
            out_channels: Output channels (6 for Landsat bands)
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.out_channels = out_channels
        
        # Stage 1: 32x32 -> 64x64
        self.conv1 = nn.Conv2d(embedding_dim, 256 * 4, kernel_size=3, padding=1)
        self.pixel_shuffle1 = nn.PixelShuffle(upscale_factor=2)
        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=256)
        self.act1 = nn.GELU()
        
        # Stage 2: 64x64 -> 128x128
        self.conv2 = nn.Conv2d(256, 128 * 4, kernel_size=3, padding=1)
        self.pixel_shuffle2 = nn.PixelShuffle(upscale_factor=2)
        self.norm2 = nn.GroupNorm(num_groups=16, num_channels=128)
        self.act2 = nn.GELU()
        
        # Stage 3: 128x128 -> 256x256
        self.conv3 = nn.Conv2d(128, out_channels * 4, kernel_size=3, padding=1)
        self.pixel_shuffle3 = nn.PixelShuffle(upscale_factor=2)
        # No norm/activation on final output
    
    def forward(self, x):
        """
        Args:
            x: [B, 1024, 512] - transformer output tokens
            
        Returns:
            out: [B, 6, 256, 256] - predicted noise
        """
        batch_size = x.size(0)
        
        # Reshape tokens back to spatial feature map
        # [B, 1024, 512] -> [B, 512, 1024]
        x = x.transpose(1, 2)
        
        # [B, 512, 1024] -> [B, 512, 32, 32]
        x = x.reshape(batch_size, self.embedding_dim, 32, 32)
        
        # Stage 1: 32x32 -> 64x64
        out = self.conv1(x)  # [B, 1024, 32, 32]
        out = self.pixel_shuffle1(out)  # [B, 256, 64, 64]
        out = self.norm1(out)
        out = self.act1(out)
        
        # Stage 2: 64x64 -> 128x128
        out = self.conv2(out)  # [B, 512, 64, 64]
        out = self.pixel_shuffle2(out)  # [B, 128, 128, 128]
        out = self.norm2(out)
        out = self.act2(out)
        
        # Stage 3: 128x128 -> 256x256
        out = self.conv3(out)  # [B, 24, 128, 128]
        out = self.pixel_shuffle3(out)  # [B, 6, 256, 256]
        
        return out


# Test the decoder
if __name__ == "__main__":
    decoder = LandsatDecoder(embedding_dim=512, out_channels=6)
    
    # Test input (transformer output)
    tokens = torch.randn(4, 1024, 512)
    
    print(f"Input tokens shape: {tokens.shape}")
    
    # Forward pass
    output = decoder(tokens)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected: torch.Size([4, 6, 256, 256])")
    
    # Verify it's the right shape for noise prediction
    print(f"\nThis matches the noise shape we need to predict!")