import torch
import torch.nn as nn

class MODISEncoder(nn.Module):
    def __init__(
        self, 
        in_channel_250=2, 
        in_channel_500=4, 
        embedding_dim=512,
        use_aux=True,
        aux_continuous_channels=4,
        num_landcover_classes=10,
        landcover_embed_dim=16,
        veg_indices_channels=4
    ):
        super().__init__()
        
        self.use_aux = use_aux
        self.gelu = nn.GELU()
        
        # ===== MODIS 250m Encoder =====
        self.conv1_250 = nn.Conv2d(in_channel_250, 128, kernel_size=3, stride=1, padding=1)
        self.group_norm1_250 = nn.GroupNorm(num_groups=16, num_channels=128)
        
        self.conv2_250 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.group_norm2_250 = nn.GroupNorm(num_groups=32, num_channels=256)
        
        self.conv3_250 = nn.Conv2d(256, embedding_dim, kernel_size=1, stride=1, padding=0)
        self.pos_embd_250 = nn.Parameter(torch.randn(1, 1024, embedding_dim))
        
        # ===== MODIS 500m Encoder =====
        self.conv1_500 = nn.Conv2d(in_channel_500, 128, kernel_size=3, stride=1, padding=1)
        self.group_norm1_500 = nn.GroupNorm(num_groups=16, num_channels=128)
        
        self.conv2_500 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.group_norm2_500 = nn.GroupNorm(num_groups=32, num_channels=256)
        
        self.conv3_500 = nn.Conv2d(256, embedding_dim, kernel_size=1, stride=1, padding=0)
        self.pos_embd_500 = nn.Parameter(torch.randn(1, 256, embedding_dim))
        
        if use_aux:
            # ===== Landcover Embedding =====
            self.landcover_embedding = nn.Embedding(num_landcover_classes, landcover_embed_dim)
            
            # ===== Auxiliary Data Encoder =====
            # Input: aux_continuous (4 channels) + embedded landcover (16 channels) = 20 channels at 256x256
            aux_total_channels = aux_continuous_channels + landcover_embed_dim
            
            self.aux_encoder = nn.Sequential(
                # 256x256 -> 128x128
                nn.Conv2d(aux_total_channels, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                
                # 128x128 -> 64x64
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(16, 128),
                nn.GELU(),
                
                # 64x64 -> 32x32
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(32, 256),
                nn.GELU(),
                
                # Project to embedding_dim
                nn.Conv2d(256, embedding_dim, kernel_size=1, stride=1, padding=0)
            )
            # Positional embedding for aux tokens (32x32 = 1024 tokens)
            self.pos_embd_aux = nn.Parameter(torch.randn(1, 1024, embedding_dim))
            
            # ===== Vegetation Indices Encoder =====
            # Input: 4 channels (NDVI, EVI, NDWI, SAVI) at 32x32
            self.veg_encoder = nn.Sequential(
                nn.Conv2d(veg_indices_channels, 64, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(16, 128),
                nn.GELU(),
                
                nn.Conv2d(128, embedding_dim, kernel_size=1, stride=1, padding=0)
            )
            # Positional embedding for veg indices tokens (32x32 = 1024 tokens)
            self.pos_embd_veg = nn.Parameter(torch.randn(1, 1024, embedding_dim))
    
    def forward(self, x_250, x_500, aux_continuous=None, aux_landcover=None, veg_indices=None):
        """
        Args:
            x_250: MODIS 250m [B, 2, 32, 32]
            x_500: MODIS 500m [B, 4, 16, 16]
            aux_continuous: Auxiliary continuous [B, 4, 256, 256] - DEM, slope, aspect_sin, aspect_cos
            aux_landcover: Landcover labels [B, 256, 256] - integer classes
            veg_indices: Vegetation indices [B, 4, 32, 32] - NDVI, EVI, NDWI, SAVI
        
        Returns:
            out_context: [B, N_tokens, 512] where N_tokens depends on use_aux
                        Without aux: [B, 1280, 512]
                        With aux: [B, 1280 + 1024 + 1024, 512] = [B, 3328, 512]
        """
        batch_size = x_250.size(0)
        
        # ===== Encode MODIS 250m =====
        out_250 = self.conv1_250(x_250)  # [B, 2, 32, 32] -> [B, 128, 32, 32]
        out_250 = self.group_norm1_250(out_250)
        out_250 = self.gelu(out_250)
        
        out_250 = self.conv2_250(out_250)  # [B, 128, 32, 32] -> [B, 256, 32, 32]
        out_250 = self.group_norm2_250(out_250)
        out_250 = self.gelu(out_250)
        
        out_250 = self.conv3_250(out_250)  # [B, 256, 32, 32] -> [B, 512, 32, 32]
        
        # Tokenize: [B, 512, 32, 32] -> [B, 512, 1024] -> [B, 1024, 512]
        out_250 = out_250.reshape(batch_size, 512, -1)
        out_250 = out_250.transpose(1, 2)
        out_250 = out_250 + self.pos_embd_250
        
        # ===== Encode MODIS 500m =====
        out_500 = self.conv1_500(x_500)  # [B, 4, 16, 16] -> [B, 128, 16, 16]
        out_500 = self.group_norm1_500(out_500)
        out_500 = self.gelu(out_500)
        
        out_500 = self.conv2_500(out_500)  # [B, 128, 16, 16] -> [B, 256, 16, 16]
        out_500 = self.group_norm2_500(out_500)
        out_500 = self.gelu(out_500)
        
        out_500 = self.conv3_500(out_500)  # [B, 256, 16, 16] -> [B, 512, 16, 16]
        
        # Tokenize: [B, 512, 16, 16] -> [B, 512, 256] -> [B, 256, 512]
        out_500 = out_500.reshape(batch_size, 512, -1)
        out_500 = out_500.transpose(1, 2)
        out_500 = out_500 + self.pos_embd_500
        
        # ===== Concatenate MODIS tokens =====
        out_modis = torch.cat([out_250, out_500], dim=1)  # [B, 1280, 512]
        
        # ===== Encode Auxiliary Data (if provided) =====
        if self.use_aux and aux_continuous is not None and aux_landcover is not None:
            # Embed landcover: [B, 256, 256] -> [B, 256, 256, 16] -> [B, 16, 256, 256]
            landcover_emb = self.landcover_embedding(aux_landcover)  # [B, 256, 256, 16]
            landcover_emb = landcover_emb.permute(0, 3, 1, 2)  # [B, 16, 256, 256]
            
            # Concatenate aux continuous + embedded landcover
            aux_features = torch.cat([aux_continuous, landcover_emb], dim=1)  # [B, 20, 256, 256]
            
            # Encode auxiliary features (downsample to 32x32)
            aux_encoded = self.aux_encoder(aux_features)  # [B, 512, 32, 32]
            
            # Tokenize: [B, 512, 32, 32] -> [B, 512, 1024] -> [B, 1024, 512]
            aux_encoded = aux_encoded.reshape(batch_size, 512, -1)
            aux_encoded = aux_encoded.transpose(1, 2)
            aux_encoded = aux_encoded + self.pos_embd_aux
            
            # Concatenate with MODIS tokens
            out_modis = torch.cat([out_modis, aux_encoded], dim=1)  # [B, 1280 + 1024, 512]
        
        # ===== Encode Vegetation Indices (if provided) =====
        if self.use_aux and veg_indices is not None:
            # Encode vegetation indices
            veg_encoded = self.veg_encoder(veg_indices)  # [B, 4, 32, 32] -> [B, 512, 32, 32]
            
            # Tokenize: [B, 512, 32, 32] -> [B, 512, 1024] -> [B, 1024, 512]
            veg_encoded = veg_encoded.reshape(batch_size, 512, -1)
            veg_encoded = veg_encoded.transpose(1, 2)
            veg_encoded = veg_encoded + self.pos_embd_veg
            
            # Concatenate with previous tokens
            out_modis = torch.cat([out_modis, veg_encoded], dim=1)  # [B, 2304 + 1024, 512]
        
        return out_modis


