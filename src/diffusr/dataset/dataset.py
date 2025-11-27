import torch 
import torch.nn as nn 
from torch.utils.data import Dataset , DataLoader , random_split
import os
import json
import rasterio
import numpy as np
from torchvision.transforms.functional import resize
def torch_select_unsqueeze(tensor, select_dim, nb_dim):
    """Helper function to unsqueeze tensor to match nb_dim"""
    shape = [1] * nb_dim
    shape[select_dim] = -1
    return tensor.view(shape)

def standardize(x, loc, scale, dim=0):
    nb_dim = len(x.size())
    standardized_x = (
        x - torch_select_unsqueeze(loc, select_dim=dim, nb_dim=nb_dim)
    ) / torch_select_unsqueeze(scale, select_dim=dim, nb_dim=nb_dim)
    return standardized_x

def unstandardize(x, loc, scale, dim=0):
    nb_dim = len(x.size())
    unstandardized_x = (
        x * torch_select_unsqueeze(scale, select_dim=dim, nb_dim=nb_dim)
    ) + torch_select_unsqueeze(loc, select_dim=dim, nb_dim=nb_dim)
    return unstandardized_x


class DiffuSR(Dataset):
    def __init__(self, path_landsat, path_modis, split="train", train_ratio=0.8, val_ratio=0.1, seed=42):
        super().__init__()
        self.band_names = ['blue.tif', 'green.tif', 'red.tif', 'nir.tif', 'swir1.tif', 'swir2.tif']
        self.sites_dates = {}
        self.pairs = []
        self.path_landsat = path_landsat
        self.path_modis = path_modis
        self.split = split
        self.landsat_mean = torch.tensor([0.0419, 0.0693, 0.0722, 0.2396, 0.1884, 0.1144])
        self.landsat_std = torch.tensor([0.2025, 0.2278, 0.2695, 0.3783, 0.3303, 0.2520])
        
        self.modis250_mean = torch.tensor([0.0820, 0.2600])
        self.modis250_std = torch.tensor([0.4077, 0.3577])
        self.modis500_mean = torch.tensor([0.0444, 0.0769, 0.2068, 0.1090])
        self.modis500_std = torch.tensor([0.4022, 0.3921, 0.2903, 0.2198])
        # Angle statistics
        self.modis_angles_loc = torch.tensor([ 0.7086,  0.5948, -0.5015,  0.3901], dtype=torch.float32)
        self.modis_angles_scale = torch.tensor([0.2010, 0.1668, 0.6955, 0.3511], dtype=torch.float32)
        self.landsat_angles_loc = torch.tensor([ 0.7144,  0.9968, -0.4546,  0.0379], dtype=torch.float32)
        self.landsat_angles_scale = torch.tensor([0.2048, 0.0029, 0.6656, 0.4145], dtype=torch.float32)
        # ===== LOOP 1: Collect Valid Sites =====
        modis_sites = set([subdir for subdir in os.listdir(self.path_modis) 
                          if os.path.isdir(os.path.join(self.path_modis, subdir))])
        landsat_sites = set([subdir for subdir in os.listdir(self.path_landsat) 
                            if os.path.isdir(os.path.join(self.path_landsat, subdir))])
        
        # Only sites that exist in BOTH
        valid_sites = list(modis_sites.intersection(landsat_sites))
        print(f"Found {len(valid_sites)} valid sites in both MODIS and Landsat")
        
        # ===== LOOP 2: Split Sites =====
        np.random.seed(seed)
        np.random.shuffle(valid_sites)
        
        n_total = len(valid_sites)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_sites = valid_sites[:n_train]
        val_sites = valid_sites[n_train:n_train + n_val]
        test_sites = valid_sites[n_train + n_val:]
        
        print(f"Split: {len(train_sites)} train, {len(val_sites)} val, {len(test_sites)} test sites")
        
        # Select sites for current split
        if split == "train":
            sites_to_process = train_sites
        elif split == "val":
            sites_to_process = val_sites
        elif split == "test":
            sites_to_process = test_sites
        else:
            raise ValueError(f"Invalid split: {split}. Must be 'train', 'val', or 'test'")
        
        print(f"Processing {len(sites_to_process)} sites for {split} split")
        
        # ===== LOOP 3: Process MODIS Data =====
        for site_name in sites_to_process:
            subdir_path = os.path.join(self.path_modis, site_name)
            json_file_path = os.path.join(subdir_path, "site_metadata.json")
            
            if not os.path.exists(json_file_path):
                print(f"Warning: No metadata for MODIS site {site_name}, skipping...")
                continue
                
            with open(json_file_path, 'r') as f:
                metadata = json.load(f)
            
            self.sites_dates[site_name] = []
            
            for date in os.listdir(subdir_path):
                date_path = os.path.join(subdir_path, date)
                
                if not os.path.isdir(date_path):
                    continue
                
                # Check all bands exist
                all_bands_exist = True
                for band in self.band_names:
                    if not os.path.exists(os.path.join(date_path, band)):
                        all_bands_exist = False
                        break
                
                if not all_bands_exist:
                    continue
                
                # Check all angles exist
                try:
                    sza = metadata["angles"]["SZA"][date]
                    vza = metadata["angles"]["VZA"][date]
                    saa = metadata["angles"]["SAA"][date]
                    vaa = metadata["angles"]["VAA"][date]
                except (KeyError, FileNotFoundError):
                    continue
                
                self.sites_dates[site_name].append(date)
        
        # ===== LOOP 4: Process Landsat Data and Build Pairs =====
        for site_name in sites_to_process:
            if site_name not in self.sites_dates:
                continue
                
            subdir_path = os.path.join(self.path_landsat, site_name)
            json_file_path = os.path.join(subdir_path, "site_metadata.json")
            
            if not os.path.exists(json_file_path):
                print(f"Warning: No metadata for Landsat site {site_name}, skipping...")
                continue
                
            with open(json_file_path, 'r') as f:
                metadata = json.load(f)
            
            for date in os.listdir(subdir_path):
                date_path = os.path.join(subdir_path, date)
                
                if not os.path.isdir(date_path):
                    continue
                
                # Check all bands exist
                all_bands_exist = True
                for band in self.band_names:
                    if not os.path.exists(os.path.join(date_path, band)):
                        all_bands_exist = False
                        break
                
                if not all_bands_exist:
                    continue
                
                # Check all angles exist
                try:
                    sza = metadata["angles"]["SZA"][date]
                    vza = metadata["angles"]["VZA"][date]
                    saa = metadata["angles"]["SAA"][date]
                    vaa = metadata["angles"]["VAA"][date]
                except (KeyError, FileNotFoundError):
                    continue
                
                # Check if this date exists in MODIS
                if date not in self.sites_dates[site_name]:
                    continue
                
                # Valid pair found!
                self.pairs.append((site_name, date))
        
        print(f"Total valid pairs for {split}: {len(self.pairs)}")
    def __len__(self) : 
        return(len(self.pairs))
    def __getitem__(self, index):
        site , date  = self.pairs[index]
        path_landsat  = os.path.join(self.path_landsat,site,date)
        path_modis = os.path.join(self.path_modis,site,date)
        ref_list = []
        for band in self.band_names : 
            tif_path = os.path.join(path_landsat,band)
            with rasterio.open(tif_path) as src:
                        data = src.read(1)
                        data = data.astype(np.float32) * 0.0000275 - 0.2
            data_tensor = torch.from_numpy(data).unsqueeze(0)
            data_resized = resize(data_tensor, [256,256]).squeeze(0)
            ref_list.append(data_resized)
        data_tensor_landsat = torch.stack(ref_list,dim=0)
        data_tensor_landsat = standardize(data_tensor_landsat, self.landsat_mean, self.landsat_std, dim=0)

        ref_list_modis250 = []
        ref_list_modis500 = []
        for band in self.band_names : 
            tif_path = os.path.join(path_modis,band)
            with rasterio.open(tif_path) as src:
                        data = src.read(1)
                        data = data.astype(np.float32) * 0.0001
            if band == "red.tif" or band == "nir.tif" : 
                data_tensor = torch.from_numpy(data).unsqueeze(0)
                data_resized = resize(data_tensor, [32,32]).squeeze(0)
                ref_list_modis250.append(data_resized)
            else: 
                data_tensor = torch.from_numpy(data).unsqueeze(0)
                data_resized = resize(data_tensor, [16,16]).squeeze(0)
                ref_list_modis500.append(data_resized)
        data_tensor_modis250 = torch.stack(ref_list_modis250,dim=0)
        data_tensor_modis250 = standardize(data_tensor_modis250, self.modis250_mean, self.modis250_std, dim=0)
        data_tensor_modis500 = torch.stack(ref_list_modis500,dim=0)
        data_tensor_modis500 = standardize(data_tensor_modis500, self.modis500_mean, self.modis500_std, dim=0)

        json_file_path_landsat = os.path.join(self.path_landsat,site, "site_metadata.json")
        json_file_path_modis = os.path.join(self.path_modis,site, "site_metadata.json")
        
        with open(json_file_path_landsat, 'r') as f:
                metadata_landsat = json.load(f)
        with open(json_file_path_modis, 'r') as f:
                metadata_modis = json.load(f)
        sza_l = metadata_landsat["angles"]["SZA"][date]
        vza_l = metadata_landsat["angles"]["VZA"][date]
        saa_l = metadata_landsat["angles"]["SAA"][date]
        vaa_l = metadata_landsat["angles"]["VAA"][date]
        
        sza_cos_l = np.cos(np.radians(sza_l))
        vza_cos_l = np.cos(np.radians(vza_l))
        saa_cos_l = np.cos(np.radians(saa_l))
        vaa_cos_l = np.cos(np.radians(vaa_l))
        angles_landsat = [sza_cos_l,vza_cos_l,saa_cos_l,vaa_cos_l]      
    
        sza_m = metadata_modis["angles"]["SZA"][date]
        vza_m = metadata_modis["angles"]["VZA"][date]
        saa_m = metadata_modis["angles"]["SAA"][date]
        vaa_m = metadata_modis["angles"]["VAA"][date]

        sza_cos_m = np.cos(np.radians(sza_m))
        vza_cos_m = np.cos(np.radians(vza_m))
        saa_cos_m = np.cos(np.radians(saa_m))
        vaa_cos_m = np.cos(np.radians(vaa_m))

        angles_modis = [sza_cos_m,vza_cos_m,saa_cos_m,vaa_cos_m]


        angles_landsat = standardize(
            torch.tensor(angles_landsat, dtype=torch.float32),
            self.landsat_angles_loc,
            self.landsat_angles_scale,
            dim=0
        )
        angles_modis = standardize(
            torch.tensor(angles_modis, dtype=torch.float32),
            self.modis_angles_loc,
            self.modis_angles_scale,
            dim=0
        )

        return {"landsat_ref" : data_tensor_landsat,"modis_250_ref" : data_tensor_modis250,"modis_500_ref":data_tensor_modis500,
                "landsat_angles":angles_landsat ,"modis_angles":angles_modis
                }
    

import torch
from torch.utils.data import DataLoader

# Paths - adjust to your actual paths
path_landsat = "/home/mrhouma/Documents/DiffuSR/landsat_data"
path_modis = "/home/mrhouma/Documents/DiffuSR/modis_data"

print("="*80)
print("CREATING DATASETS")
print("="*80)

# Create train dataset
train_dataset = DiffuSR(
    path_landsat=path_landsat,
    path_modis=path_modis,
    split="train",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42
)

# Create val dataset
val_dataset = DiffuSR(
    path_landsat=path_landsat,
    path_modis=path_modis,
    split="val",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42
)

print("\n" + "="*80)
print("DATASET SIZES")
print("="*80)
print(f"Train dataset: {len(train_dataset)} samples")
print(f"Val dataset: {len(val_dataset)} samples")

print("\n" + "="*80)
print("TESTING SINGLE SAMPLE")
print("="*80)

# Get one sample
sample = train_dataset[0]

print("\nSample keys:", sample.keys())
print("\nShapes:")
print(f"  Landsat reference:     {sample['landsat_ref'].shape}")
print(f"  MODIS 250m reference:  {sample['modis_250_ref'].shape}")
print(f"  MODIS 500m reference:  {sample['modis_500_ref'].shape}")
print(f"  Landsat angles:        {sample['landsat_angles'].shape}")
print(f"  MODIS angles:          {sample['modis_angles'].shape}")

print("\nValue ranges (after normalization):")
print(f"  Landsat ref:    min={sample['landsat_ref'].min():.3f}, max={sample['landsat_ref'].max():.3f}")
print(f"  MODIS 250m ref: min={sample['modis_250_ref'].min():.3f}, max={sample['modis_250_ref'].max():.3f}")
print(f"  MODIS 500m ref: min={sample['modis_500_ref'].min():.3f}, max={sample['modis_500_ref'].max():.3f}")
print(f"  Landsat angles: {sample['landsat_angles']}")
print(f"  MODIS angles:   {sample['modis_angles']}")

print("\n" + "="*80)
print("CREATING DATALOADERS")
print("="*80)

# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print(f"Train loader: {len(train_loader)} batches")
print(f"Val loader: {len(val_loader)} batches")

print("\n" + "="*80)
print("TESTING BATCH")
print("="*80)

# Get one batch
batch = next(iter(train_loader))

print("\nBatch shapes:")
print(f"  Landsat reference:     {batch['landsat_ref'].shape}")
print(f"  MODIS 250m reference:  {batch['modis_250_ref'].shape}")
print(f"  MODIS 500m reference:  {batch['modis_500_ref'].shape}")
print(f"  Landsat angles:        {batch['landsat_angles'].shape}")
print(f"  MODIS angles:          {batch['modis_angles'].shape}")

print("\n" + "="*80)
print("EXPECTED SHAPES")
print("="*80)
print("Single sample:")
print("  Landsat ref:    [6, 256, 256]")
print("  MODIS 250m ref: [2, 32, 32]")
print("  MODIS 500m ref: [4, 16, 16]")
print("  Landsat angles: [4]")
print("  MODIS angles:   [4]")
print("\nBatch (batch_size=4):")
print("  Landsat ref:    [4, 6, 256, 256]")
print("  MODIS 250m ref: [4, 2, 32, 32]")
print("  MODIS 500m ref: [4, 4, 16, 16]")
print("  Landsat angles: [4, 4]")
print("  MODIS angles:   [4, 4]")

print("\n" + "="*80)
print("TEST COMPLETE!")
print("="*80)