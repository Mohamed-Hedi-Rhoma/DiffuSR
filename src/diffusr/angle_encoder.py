import torch 
import torch.nn as nn 



class angle_encoder(nn.Module) : 
    def __init__(self,embd_dim=512 , hidden_dim=128):
        super().__init__()
        
        self.gelu = nn.GELU()
        #Angle encoder modis
        self.fc1_modis = nn.Linear(4,hidden_dim)
        self.layer_norm1_modis = nn.LayerNorm(hidden_dim)
        self.fc2_modis = nn.Linear(hidden_dim,embd_dim)
        self.layer_norm2_modis = nn.LayerNorm(embd_dim)

        #Angle encoder landsat 

        self.fc1_landsat = nn.Linear(4,hidden_dim)
        self.layer_norm1_landsat = nn.LayerNorm(hidden_dim)
        self.fc2_landsat = nn.Linear(hidden_dim,embd_dim)
        self.layer_norm2_landsat = nn.LayerNorm(embd_dim)


    def forward(self,angle_modis,angle_landsat):

        out_modis = self.fc1_modis(angle_modis)
        out_modis = self.layer_norm1_modis(out_modis)
        out_modis = self.gelu(out_modis)

        out_modis = self.fc2_modis(out_modis)
        out_modis = self.layer_norm2_modis(out_modis)
        out_modis = out_modis.unsqueeze(1)
        

        out_landsat = self.fc1_landsat(angle_landsat)
        out_landsat = self.layer_norm1_landsat(out_landsat)
        out_landsat = self.gelu(out_landsat)
        
        out_landsat = self.fc2_landsat(out_landsat)
        out_landsat = self.layer_norm2_landsat(out_landsat)
        out_landsat = out_landsat.unsqueeze(1)

        out = torch.cat([out_landsat,out_modis],dim=1)

        return out
