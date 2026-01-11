import torch
import torch.nn as nn


class LandsatDecoder(nn.Module):
    def __init__(
        self, 
        embedding_dim=512, 
        out_channels=6,
        use_aux=True,
        aux_continuous_channels=4,
        num_landcover_classes=10,
        landcover_embed_dim=8
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.out_channels = out_channels
        self.use_aux = use_aux
        
        # Input projection for skip connection
        self.input_projection = nn.Linear(embedding_dim * 2, embedding_dim)
        
        # MODIS 500m upsampling: 16x16 -> 32x32
        self.modis_500_upsample = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2)  # -> [B, 64, 32, 32]
        )
        
        # MODIS 250m upsampling: 32x32 -> 64x64
        self.modis_250_upsample = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2)  # -> [B, 32, 64, 64]
        )
        
        if use_aux:
            # ===== Landcover Embedding =====
            self.landcover_embedding = nn.Embedding(num_landcover_classes, landcover_embed_dim)
            
            # ===== Aux processing for 32x32 stage =====
            # Input: aux_continuous (4) + embedded landcover (8) = 12 channels at 256x256
            aux_input_channels = aux_continuous_channels + landcover_embed_dim
            
            self.aux_32_processor = nn.Sequential(
                # 256x256 -> 128x128
                nn.Conv2d(aux_input_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                
                # 128x128 -> 64x64
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                
                # 64x64 -> 32x32
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU()
            )  # -> [B, 64, 32, 32]
            
            # ===== Aux processing for 64x64 stage =====
            self.aux_64_processor = nn.Sequential(
                # 256x256 -> 128x128
                nn.Conv2d(aux_input_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                
                # 128x128 -> 64x64
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU()
            )  # -> [B, 32, 64, 64]
            
            # Fusion layers with aux
            self.fusion_32 = nn.Conv2d(
                embedding_dim + 64 + 64,  # decoder features + modis_500 + aux
                embedding_dim, 
                kernel_size=3, 
                padding=1
            )
            
            self.fusion_64 = nn.Conv2d(
                256 + 32 + 32,  # decoder features + modis_250 + aux
                256, 
                kernel_size=3, 
                padding=1
            )
        else:
            # Original fusion layers without aux
            self.fusion_32 = nn.Conv2d(
                embedding_dim + 64,  # decoder features + modis_500
                embedding_dim, 
                kernel_size=3, 
                padding=1
            )
            
            self.fusion_64 = nn.Conv2d(
                256 + 32,  # decoder features + modis_250
                256, 
                kernel_size=3, 
                padding=1
            )
        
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
    
    def forward(self, x, modis_250, modis_500, aux_continuous=None, aux_landcover=None):
        """
        Args:
            x: Decoder tokens [B, 1024, 512] or [B, 1024, 1024] (with skip)
            modis_250: MODIS 250m [B, 2, 32, 32]
            modis_500: MODIS 500m [B, 4, 16, 16]
            aux_continuous: Auxiliary continuous [B, 4, 256, 256]
            aux_landcover: Landcover labels [B, 256, 256]
        
        Returns:
            out: Predicted noise [B, 6, 256, 256]
        """
        batch_size = x.size(0)
        
        # Handle skip connection
        if x.shape[-1] != self.embedding_dim:
            x = self.input_projection(x)  # [B, 1024, 1024] -> [B, 1024, 512]
        
        # Reshape tokens to spatial
        x = x.transpose(1, 2)  # [B, 1024, 512] -> [B, 512, 1024]
        x = x.reshape(batch_size, self.embedding_dim, 32, 32)  # [B, 512, 32, 32]
        
        # ===== Process auxiliary data if provided =====
        if self.use_aux and aux_continuous is not None and aux_landcover is not None:
            # Embed landcover: [B, 256, 256] -> [B, 8, 256, 256]
            landcover_emb = self.landcover_embedding(aux_landcover)  # [B, 256, 256, 8]
            landcover_emb = landcover_emb.permute(0, 3, 1, 2)  # [B, 8, 256, 256]
            
            # Concatenate aux continuous + embedded landcover
            aux_features = torch.cat([aux_continuous, landcover_emb], dim=1)  # [B, 12, 256, 256]
            
            # Process aux for 32x32 stage
            aux_32 = self.aux_32_processor(aux_features)  # [B, 64, 32, 32]
            
            # Process aux for 64x64 stage
            aux_64 = self.aux_64_processor(aux_features)  # [B, 32, 64, 64]
        
        # ===== STAGE 0: 32x32 with MODIS 500m + Aux injection =====
        modis_500_up = self.modis_500_upsample(modis_500)  # [B, 64, 32, 32]
        
        if self.use_aux and aux_continuous is not None and aux_landcover is not None:
            # Concatenate: decoder + modis_500 + aux
            x = torch.cat([x, modis_500_up, aux_32], dim=1)  # [B, 512+64+64, 32, 32]
        else:
            # Original: decoder + modis_500 only
            x = torch.cat([x, modis_500_up], dim=1)  # [B, 576, 32, 32]
        
        x = self.fusion_32(x)  # [B, 512, 32, 32]
        
        # ===== STAGE 1: 32x32 -> 64x64 =====
        out = self.conv1(x)  # [B, 1024, 32, 32]
        out = self.pixel_shuffle1(out)  # [B, 256, 64, 64]
        out = self.norm1(out)
        out = self.act1(out)
        
        # ===== STAGE 1: 64x64 with MODIS 250m + Aux injection =====
        modis_250_up = self.modis_250_upsample(modis_250)  # [B, 32, 64, 64]
        
        if self.use_aux and aux_continuous is not None and aux_landcover is not None:
            # Concatenate: decoder + modis_250 + aux
            out = torch.cat([out, modis_250_up, aux_64], dim=1)  # [B, 256+32+32, 64, 64]
        else:
            # Original: decoder + modis_250 only
            out = torch.cat([out, modis_250_up], dim=1)  # [B, 288, 64, 64]
        
        out = self.fusion_64(out)  # [B, 256, 64, 64]
        
        # ===== STAGE 2: 64x64 -> 128x128 =====
        out = self.conv2(out)  # [B, 512, 64, 64]
        out = self.pixel_shuffle2(out)  # [B, 128, 128, 128]
        out = self.norm2(out)
        out = self.act2(out)
        
        # ===== STAGE 3: 128x128 -> 256x256 =====
        out = self.conv3(out)  # [B, 24, 128, 128]
        out = self.pixel_shuffle3(out)  # [B, 6, 256, 256]
        
        return out


