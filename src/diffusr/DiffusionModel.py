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
        out_channels=6,
        use_aux=True,
        aux_continuous_channels=4,
        num_landcover_classes=10,
        veg_indices_channels=4
    ):
        super().__init__()
        
        self.use_aux = use_aux
        
        self.landsat_encoder = LandsatEncoder(
            in_channels=landsat_channels,
            embedding_dim=embedding_dim,
            patch_size=patch_size
        )
        
        self.modis_encoder = MODISEncoder(
            in_channel_250=modis_250_channels,
            in_channel_500=modis_500_channels,
            embedding_dim=embedding_dim,
            use_aux=use_aux,
            aux_continuous_channels=aux_continuous_channels,
            num_landcover_classes=num_landcover_classes,
            landcover_embed_dim=16,  # 16 for encoder
            veg_indices_channels=veg_indices_channels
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
            out_channels=out_channels,
            use_aux=use_aux,
            aux_continuous_channels=aux_continuous_channels,
            num_landcover_classes=num_landcover_classes,
            landcover_embed_dim=8  # 8 for decoder (lighter)
        )
    
    def forward(
        self, 
        landsat_noisy, 
        modis_250, 
        modis_500, 
        angles_modis, 
        angles_landsat, 
        timesteps,
        aux_continuous=None,
        aux_landcover=None,
        veg_indices=None
    ):
        """
        Args:
            landsat_noisy: Noisy Landsat [B, 6, 256, 256]
            modis_250: MODIS 250m [B, 2, 32, 32]
            modis_500: MODIS 500m [B, 4, 16, 16]
            angles_modis: MODIS angles [B, 4]
            angles_landsat: Landsat angles [B, 4]
            timesteps: Diffusion timesteps [B]
            aux_continuous: Auxiliary continuous [B, 4, 256, 256] (optional)
            aux_landcover: Landcover labels [B, 256, 256] (optional)
            veg_indices: Vegetation indices [B, 4, 32, 32] (optional)
        
        Returns:
            predicted_noise: [B, 6, 256, 256]
        """
        
        # ===== Encode inputs =====
        # Noisy Landsat
        landsat_tokens = self.landsat_encoder(landsat_noisy)  # [B, 1024, 512]
        
        # MODIS + Aux + VegIndices
        if self.use_aux and aux_continuous is not None and aux_landcover is not None and veg_indices is not None:
            modis_tokens = self.modis_encoder(
                modis_250, 
                modis_500, 
                aux_continuous, 
                aux_landcover, 
                veg_indices
            )  # [B, 3328, 512] = 1024 + 256 + 1024 + 1024
        else:
            modis_tokens = self.modis_encoder(modis_250, modis_500)  # [B, 1280, 512]
        
        # Angles
        angle_tokens = self.angle_encoder(angles_modis, angles_landsat)  # [B, 2, 512]
        
        # Time
        time_emb = self.time_embedding(timesteps)  # [B, 512]
        
        # ===== Build context (MODIS + Angles + Aux + VegIndices) =====
        context = torch.cat([modis_tokens, angle_tokens], dim=1)
        # Without aux: [B, 1282, 512]
        # With aux: [B, 3330, 512]
        
        # ===== U-Net with Transformer Blocks =====
        skip_connections = []
        skip_connections.append(landsat_tokens)  # [B, 1024, 512]
        
        out = landsat_tokens  # [B, 1024, 512]
        
        # Encoder path (with bi-directional cross-attention)
        for i in range(len(self.transformer_blocks) // 2):
            out, context = self.transformer_blocks[i](out, context, time_emb)
            skip_connections.append(out)  # [B, 1024, 512]
        
        # Bottleneck
        bottleneck_idx = len(self.transformer_blocks) // 2
        out, context = self.transformer_blocks[bottleneck_idx](out, context, time_emb)
        
        # Decoder path
        for i in range(len(self.transformer_blocks) // 2 + 1, len(self.transformer_blocks)):
            skip = skip_connections.pop()  # [B, 1024, 512]
            out = torch.cat([out, skip], dim=-1)  # [B, 1024, 1024]
            out, context = self.transformer_blocks[i](out, context, time_emb)
        
        # ===== Final decoder with aux injection =====
        final_skip = skip_connections.pop()  # [B, 1024, 512]
        out = torch.cat([out, final_skip], dim=-1)  # [B, 1024, 1024]
        
        if self.use_aux and aux_continuous is not None and aux_landcover is not None:
            predicted_noise = self.decoder(
                out, 
                modis_250, 
                modis_500, 
                aux_continuous, 
                aux_landcover
            )  # [B, 6, 256, 256]
        else:
            predicted_noise = self.decoder(out, modis_250, modis_500)  # [B, 6, 256, 256]
        
        return predicted_noise


