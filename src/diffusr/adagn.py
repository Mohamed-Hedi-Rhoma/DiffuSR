import torch.nn as nn

class AdaGN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim * 2)  # Output: scale + shift
        )
    
    def forward(self, x, time_emb):
        # x: [B, L, C], time_emb: [B, C]
        normalized = self.norm(x)  # [B, L, C]
        
        scale, shift = self.time_mlp(time_emb).chunk(2, dim=1)  # [B, C] each
        scale = scale.unsqueeze(1)  # [B, 1, C]
        shift = shift.unsqueeze(1)  # [B, 1, C]
        
        return normalized * (1 + scale) + shift  # [B, L, C]