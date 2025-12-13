import torch.nn as nn 
import torch

class MODISEncoder(nn.Module):
    def __init__(self, in_channel_250=2, in_channel_500=4, embedding_dim=512):
        super().__init__()
        
        # Activation (shared across all layers)
        self.gelu = nn.GELU()
        
        # Encoder for MODIS 250m
        self.conv1_250 = nn.Conv2d(in_channels=in_channel_250, out_channels=128, stride=1, kernel_size=3, padding=1)
        self.group_norm1_250 = nn.GroupNorm(num_groups=16, num_channels=128)
        
        self.conv2_250 = nn.Conv2d(in_channels=128, out_channels=256, stride=1, kernel_size=3, padding=1)
        self.group_norm2_250 = nn.GroupNorm(num_groups=32, num_channels=256)
        
        self.conv3_250 = nn.Conv2d(in_channels=256, out_channels=embedding_dim, stride=1, kernel_size=1, padding=0)
        
        # Encoder for MODIS 500m
        self.conv1_500 = nn.Conv2d(in_channels=in_channel_500, out_channels=128, stride=1, kernel_size=3, padding=1)
        self.group_norm1_500 = nn.GroupNorm(num_groups=16, num_channels=128)
        
        self.conv2_500 = nn.Conv2d(in_channels=128, out_channels=256, stride=1, kernel_size=3, padding=1)
        self.group_norm2_500 = nn.GroupNorm(num_groups=32, num_channels=256)
        
        self.conv3_500 = nn.Conv2d(in_channels=256, out_channels=embedding_dim, stride=1, kernel_size=1, padding=0)
        self.pos_embd_250 = nn.Parameter(torch.randn(1, 1024, embedding_dim))
        self.pos_embd_500 = nn.Parameter(torch.randn(1, 256, embedding_dim))
    def forward(self, x_250, x_500):
        batch_size = x_250.size(0)
        
        # Encode MODIS 250m
        out_250 = self.conv1_250(x_250)
        out_250 = self.group_norm1_250(out_250)
        out_250 = self.gelu(out_250)
        
        out_250 = self.conv2_250(out_250)
        out_250 = self.group_norm2_250(out_250)
        out_250 = self.gelu(out_250)
        
        out_250 = self.conv3_250(out_250)
        # Tokenize: [B, 512, 32, 32] -> [B, 512, 1024] -> [B, 1024, 512]
        out_250 = out_250.reshape(batch_size, 512, -1)
        out_250 = out_250.transpose(1, 2)
        out_250 = out_250 + self.pos_embd_250
        # Encode MODIS 500m
        out_500 = self.conv1_500(x_500)
        out_500 = self.group_norm1_500(out_500)
        out_500 = self.gelu(out_500)
        
        out_500 = self.conv2_500(out_500)
        out_500 = self.group_norm2_500(out_500)
        out_500 = self.gelu(out_500)
        
        out_500 = self.conv3_500(out_500)
        # Tokenize: [B, 512, 16, 16] -> [B, 512, 256] -> [B, 256, 512]
        out_500 = out_500.reshape(batch_size, 512, -1)
        out_500 = out_500.transpose(1, 2)
        out_500 = out_500 + self.pos_embd_500
        # Concatenate tokens from both resolutions
        out_modis = torch.cat([out_250, out_500], dim=1)
        
        return out_modis  # [B, 1280, 512]


# Test the encoder
if __name__ == "__main__":
    encoder = MODISEncoder()
    
    # Create dummy inputs
    modis_250 = torch.randn(4, 2, 32, 32)
    modis_500 = torch.randn(4, 4, 16, 16)
    
    # Forward pass
    tokens = encoder(modis_250, modis_500)
    
    print(f"Input 250m shape: {modis_250.shape}")
    print(f"Input 500m shape: {modis_500.shape}")
    print(f"Output tokens shape: {tokens.shape}")
    print(f"Expected: torch.Size([4, 1280, 512])")