import torch
import torch.nn as nn
import torch.nn.functional as F 
from diffusr.adagn import AdaGN


class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head  # Calculate head dimension
        self.adagn = AdaGN(n_embd)
        # Layer normalizations
        self.norm_layer1 = nn.LayerNorm(n_embd)
        self.norm_layer2 = nn.LayerNorm(n_embd)  
        self.norm_layer3 = nn.LayerNorm(n_embd)
        
        # Self-Attention projections
        self.Q_self_attention = nn.Linear(n_embd, n_embd)
        self.K_self_attention = nn.Linear(n_embd, n_embd)
        self.V_self_attention = nn.Linear(n_embd, n_embd)
        self.out_self_attention = nn.Linear(n_embd, n_embd)  # Output projection
        
        # Cross-Attention projections
        self.Q_cross_attention = nn.Linear(n_embd, n_embd)  
        self.K_cross_attention = nn.Linear(n_embd, n_embd)  
        self.V_cross_attention = nn.Linear(n_embd, n_embd)
        self.out_cross_attention = nn.Linear(n_embd, n_embd)  # Output projection
        self.input_projection = nn.Linear(n_embd * 2, n_embd)
        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, n_embd * 4),
            nn.GELU(),  
            nn.Dropout(dropout),  
            nn.Linear(n_embd * 4, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, landsat_image, modis_context, time):
        # landsat_image: [B, 1024, 512]
        # modis_context: [B, 1282, 512]
        # time: [B, 512]
        
        batch_size, patch_size, embd = landsat_image.shape
        _, context_len, _ = modis_context.shape  # Get context length (1282)
        if embd!=self.n_embd:
            landsat_image = self.input_projection(landsat_image)  # [B, 1024, 1024] → [B, 1024, 512]
        # ==========================================
        # STEP 1: SELF-ATTENTION
        # ==========================================
        
        # Normalize
        out1 = self.norm_layer1(landsat_image)  # [B, 1024, 512]
        
        # Project to Q, K, V
        q_self = self.Q_self_attention(out1)  # [B, 1024, 512]
        k_self = self.K_self_attention(out1)  # [B, 1024, 512]
        v_self = self.V_self_attention(out1)  # [B, 1024, 512]
        
        # Reshape for multi-head attention
        # [B, 1024, 512] → [B, 1024, n_head, head_dim] → [B, n_head, 1024, head_dim]
        q_self = q_self.view(batch_size, patch_size, self.n_head, self.head_dim).transpose(1, 2)
        k_self = k_self.view(batch_size, patch_size, self.n_head, self.head_dim).transpose(1, 2)
        v_self = v_self.view(batch_size, patch_size, self.n_head, self.head_dim).transpose(1, 2)
        # Shape: [B, n_head, 1024, head_dim]
        
        # Scaled dot-product attention
        self_attn_output = F.scaled_dot_product_attention(q_self, k_self, v_self)
        # [B, n_head, 1024, head_dim]
        
        # Reshape back
        # [B, n_head, 1024, head_dim] → [B, 1024, n_head, head_dim] → [B, 1024, 512]
        self_attn_output = self_attn_output.transpose(1, 2).contiguous().view(batch_size, patch_size, self.n_embd)
        
        # Output projection
        self_attn_output = self.out_self_attention(self_attn_output)
        
        # Residual connection
        out_self = landsat_image + self_attn_output  # [B, 1024, 512]
        
        # ==========================================
        # STEP 2: CROSS-ATTENTION
        # ==========================================
        
        # Normalize
        out_self_norm = self.norm_layer2(out_self)  # [B, 1024, 512]
        
        # Project to Q, K, V
        q_cross = self.Q_cross_attention(out_self_norm)  # [B, 1024, 512] from Landsat
        k_cross = self.K_cross_attention(modis_context)  # [B, 1282, 512] from MODIS
        v_cross = self.V_cross_attention(modis_context)  # [B, 1282, 512] from MODIS
        
        # Reshape for multi-head attention
        q_cross = q_cross.view(batch_size, patch_size, self.n_head, self.head_dim).transpose(1, 2)
        # [B, n_head, 1024, head_dim]
        
        k_cross = k_cross.view(batch_size, context_len, self.n_head, self.head_dim).transpose(1, 2)
        # [B, n_head, 1282, head_dim]  ← Uses context_len!
        
        v_cross = v_cross.view(batch_size, context_len, self.n_head, self.head_dim).transpose(1, 2)
        # [B, n_head, 1282, head_dim]  ← Uses context_len!
        
        # Scaled dot-product attention
        cross_attn_output = F.scaled_dot_product_attention(q_cross, k_cross, v_cross)
        # [B, n_head, 1024, head_dim]  ← Output matches query shape!
        
        # Reshape back
        cross_attn_output = cross_attn_output.transpose(1, 2).contiguous().view(batch_size, patch_size, self.n_embd)
        # [B, 1024, 512]
        
        # Output projection
        cross_attn_output = self.out_cross_attention(cross_attn_output)
        
        # Residual connection
        out_cross = out_self + cross_attn_output  # [B, 1024, 512]
        
        # ==========================================
        # STEP 3: TIME INJECTION
        # ==========================================
        
        out_time = self.adagn(out_cross, time)  # [B, 1024, 512]

        
        # ==========================================
        # STEP 4: FEEDFORWARD (MLP)
        # ==========================================
        
        # Normalize (pre-norm)
        normed = self.norm_layer3(out_time)  # [B, 1024, 512]
        
        # MLP
        mlp_output = self.mlp(normed)  # [B, 1024, 512]
        
        # Residual connection
        out = out_time + mlp_output  # [B, 1024, 512]
        
        return out  # [B, 1024, 512]


# Test the block
if __name__ == "__main__":
    block = TransformerBlock(n_embd=512, n_head=8, dropout=0.1)
    
    # Test inputs
    landsat = torch.randn(4, 1024, 512)
    modis_context = torch.randn(4, 1282, 512)
    time_emb = torch.randn(4, 512)
    
    # Forward pass
    output = block(landsat, modis_context, time_emb)
    
    print(f"Landsat input shape: {landsat.shape}")
    print(f"MODIS context shape: {modis_context.shape}")
    print(f"Time embedding shape: {time_emb.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected: torch.Size([4, 1024, 512])")
