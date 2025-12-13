import torch
import torch.nn as nn 


class LandsatEncoder(nn.Module):
    def __init__(self, in_channels=6, embedding_dim=512, patch_size=8):
        super().__init__()

        self.patch_size = patch_size
        self.embedding_dim = embedding_dim
        
        self.pos_embd = nn.Parameter(torch.randn(1, 1024, embedding_dim))
        
        self.patch_embd = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        batch_size = x.size(0)  
        out = self.patch_embd(x)

        out = out.reshape(batch_size, self.embedding_dim, -1)
        out = out.transpose(1, 2)  # [B, 1024, 512]
        
        out = out + self.pos_embd  # [B, 1024, 512] + [1, 1024, 512]
        
        return out