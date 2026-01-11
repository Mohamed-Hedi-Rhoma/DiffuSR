import torch 
import torch.nn as nn 
from torch.utils.data import Dataset, DataLoader, random_split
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


def calculate_vegetation_indices(red, nir, blue, swir1):
    """
    Calculate vegetation indices from MODIS bands.
    
    Args:
        red: Red band (250m)
        nir: NIR band (250m)
        blue: Blue band (500m)
        swir1: SWIR1 band (500m)
    
    Returns:
        dict with NDVI, EVI, NDWI, SAVI tensors
    """
    eps = 1e-8  # Small constant to avoid division by zero
    
    # NDVI: (NIR - Red) / (NIR + Red)
    ndvi = (nir - red) / (nir + red + eps)
    
    # EVI: 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
    # Need to resize blue to match red/nir resolution (250m)
    blue_250 = resize(blue.unsqueeze(0), [red.shape[-2], red.shape[-1]]).squeeze(0)
    evi = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue_250 + 1.0 + eps)
    
    # NDWI: (NIR - SWIR1) / (NIR + SWIR1)
    # Need to resize swir1 to match nir resolution (250m)
    swir1_250 = resize(swir1.unsqueeze(0), [nir.shape[-2], nir.shape[-1]]).squeeze(0)
    ndwi = (nir - swir1_250) / (nir + swir1_250 + eps)
    
    # SAVI: 1.5 * (NIR - Red) / (NIR + Red + 0.5)
    savi = 1.5 * (nir - red) / (nir + red + 0.5 + eps)
    
    # Clip indices to reasonable ranges
    ndvi = torch.clamp(ndvi, -1, 1)
    evi = torch.clamp(evi, -1, 1)
    ndwi = torch.clamp(ndwi, -1, 1)
    savi = torch.clamp(savi, -1, 1)
    
    return {
        'ndvi': ndvi,
        'evi': evi,
        'ndwi': ndwi,
        'savi': savi
    }


class DiffuSR(Dataset):
    def __init__(self, path_landsat, path_modis, path_aux, split="train", train_ratio=0.8, val_ratio=0.1, seed=42):
        super().__init__()
        self.band_names = ['blue.tif', 'green.tif', 'red.tif', 'nir.tif', 'swir1.tif', 'swir2.tif']
        self.sites_dates = {}
        self.pairs = []
        self.path_landsat = path_landsat
        self.path_modis = path_modis
        self.path_aux = path_aux
        self.split = split
        self.seed = seed
        
        # Landsat statistics
        self.landsat_mean = torch.tensor([0.0419, 0.0693, 0.0722, 0.2396, 0.1884, 0.1144])
        self.landsat_std = torch.tensor([0.2025, 0.2278, 0.2695, 0.3783, 0.3303, 0.2520])
        
        # MODIS statistics
        self.modis250_mean = torch.tensor([0.0820, 0.2600])
        self.modis250_std = torch.tensor([0.4077, 0.3577])
        self.modis500_mean = torch.tensor([0.0444, 0.0769, 0.2068, 0.1090])
        self.modis500_std = torch.tensor([0.4022, 0.3921, 0.2903, 0.2198])
        
        # Angle statistics
        self.modis_angles_loc = torch.tensor([0.7086, 0.5948, -0.5015, 0.3901], dtype=torch.float32)
        self.modis_angles_scale = torch.tensor([0.2010, 0.1668, 0.6955, 0.3511], dtype=torch.float32)
        self.landsat_angles_loc = torch.tensor([0.7144, 0.9968, -0.4546, 0.0379], dtype=torch.float32)
        self.landsat_angles_scale = torch.tensor([0.2048, 0.0029, 0.6656, 0.4145], dtype=torch.float32)
        
        # Auxiliary data statistics
        self.dem_mean = torch.tensor(499.49, dtype=torch.float32)
        self.dem_std = torch.tensor(587.87, dtype=torch.float32)
        self.slope_mean = torch.tensor(5.91, dtype=torch.float32)
        self.slope_std = torch.tensor(7.35, dtype=torch.float32)
        self.aspect_sin_mean = torch.tensor(-0.0019, dtype=torch.float32)
        self.aspect_sin_std = torch.tensor(0.6958, dtype=torch.float32)
        self.aspect_cos_mean = torch.tensor(0.0690, dtype=torch.float32)
        self.aspect_cos_std = torch.tensor(0.7149, dtype=torch.float32)
        
        # Vegetation indices statistics (NEWLY ADDED - COMPUTED FROM YOUR DATA)
        self.ndvi_mean = torch.tensor(0.473924, dtype=torch.float32)
        self.ndvi_std = torch.tensor(0.264948, dtype=torch.float32)
        self.evi_mean = torch.tensor(0.290234, dtype=torch.float32)
        self.evi_std = torch.tensor(0.194631, dtype=torch.float32)
        self.ndwi_mean = torch.tensor(0.130527, dtype=torch.float32)
        self.ndwi_std = torch.tensor(0.257540, dtype=torch.float32)
        self.savi_mean = torch.tensor(0.282452, dtype=torch.float32)
        self.savi_std = torch.tensor(0.154835, dtype=torch.float32)
        
        # Landcover class mapping: [10,20,30,40,50,60,70,80,90,100] -> [0,1,2,3,4,5,6,7,8,9]
        self.landcover_mapping = {10: 0, 20: 1, 30: 2, 40: 3, 50: 4, 60: 5, 70: 6, 80: 7, 90: 8, 100: 9}
        
        # ===== LOOP 1: Collect Valid Sites (SORTED for deterministic order) =====
        modis_sites = set([
            subdir for subdir in sorted(os.listdir(self.path_modis)) 
            if os.path.isdir(os.path.join(self.path_modis, subdir))
        ])
        
        landsat_sites = set([
            subdir for subdir in sorted(os.listdir(self.path_landsat)) 
            if os.path.isdir(os.path.join(self.path_landsat, subdir))
        ])
        
        aux_sites = set([
            subdir for subdir in sorted(os.listdir(self.path_aux)) 
            if os.path.isdir(os.path.join(self.path_aux, subdir))
        ])
        
        # Only sites that exist in ALL three datasets (sorted for determinism)
        valid_sites = sorted(list(modis_sites.intersection(landsat_sites).intersection(aux_sites)))
        print(f"Found {len(valid_sites)} valid sites in MODIS, Landsat, and Auxiliary data")
        
        # ===== LOOP 2: Split Sites (deterministic with seed) =====
        np.random.seed(seed)
        np.random.shuffle(valid_sites)  # Now shuffling deterministic sorted input
        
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
        
        # ===== LOOP 3: Process MODIS Data (sorted dates) =====
        for site_name in sites_to_process:
            subdir_path = os.path.join(self.path_modis, site_name)
            json_file_path = os.path.join(subdir_path, "site_metadata.json")
            
            if not os.path.exists(json_file_path):
                print(f"Warning: No metadata for MODIS site {site_name}, skipping...")
                continue
                
            with open(json_file_path, 'r') as f:
                metadata = json.load(f)
            
            self.sites_dates[site_name] = []
            
            # SORT dates for deterministic order
            for date in sorted(os.listdir(subdir_path)):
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
        
        # ===== LOOP 4: Process Landsat Data and Build Pairs (sorted dates) =====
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
            
            # Check if aux data exists for this site
            aux_site_path = os.path.join(self.path_aux, site_name)
            aux_files_exist = all([
                os.path.exists(os.path.join(aux_site_path, "dem.tif")),
                os.path.exists(os.path.join(aux_site_path, "slope.tif")),
                os.path.exists(os.path.join(aux_site_path, "aspect.tif")),
                os.path.exists(os.path.join(aux_site_path, "landcover.tif"))
            ])
            
            if not aux_files_exist:
                print(f"Warning: Missing aux data for site {site_name}, skipping...")
                continue
            
            # SORT dates for deterministic order
            for date in sorted(os.listdir(subdir_path)):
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
        
        # Print first few pairs for verification across runs
        if len(self.pairs) > 0:
            print(f"First 3 pairs: {self.pairs[:3]}")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, index):
        site, date = self.pairs[index]
        path_landsat = os.path.join(self.path_landsat, site, date)
        path_modis = os.path.join(self.path_modis, site, date)
        path_aux = os.path.join(self.path_aux, site)
        
        # ===== Load Landsat Data =====
        ref_list = []
        for band in self.band_names:
            tif_path = os.path.join(path_landsat, band)
            with rasterio.open(tif_path) as src:
                data = src.read(1)
                data = data.astype(np.float32) * 0.0000275 - 0.2
            data_tensor = torch.from_numpy(data).unsqueeze(0)
            data_resized = resize(data_tensor, [256, 256]).squeeze(0)
            ref_list.append(data_resized)
        
        data_tensor_landsat = torch.stack(ref_list, dim=0)
        data_tensor_landsat = standardize(data_tensor_landsat, self.landsat_mean, self.landsat_std, dim=0)
        
        # ===== Load MODIS Data =====
        ref_list_modis250 = []
        ref_list_modis500 = []
        
        # Store raw MODIS data for vegetation indices (before standardization)
        modis_raw = {}
        
        for band in self.band_names:
            tif_path = os.path.join(path_modis, band)
            with rasterio.open(tif_path) as src:
                data = src.read(1)
                data = data.astype(np.float32) * 0.0001
            
            if band == "red.tif" or band == "nir.tif":
                data_tensor = torch.from_numpy(data).unsqueeze(0)
                data_resized = resize(data_tensor, [32, 32]).squeeze(0)
                ref_list_modis250.append(data_resized)
                modis_raw[band.replace('.tif', '')] = data_resized.clone()
            else:
                data_tensor = torch.from_numpy(data).unsqueeze(0)
                data_resized = resize(data_tensor, [16, 16]).squeeze(0)
                ref_list_modis500.append(data_resized)
                modis_raw[band.replace('.tif', '')] = data_resized.clone()
        
        # Calculate vegetation indices (clipped to [-1, 1])
        veg_indices = calculate_vegetation_indices(
            modis_raw['red'],
            modis_raw['nir'],
            modis_raw['blue'],
            modis_raw['swir1']
        )
        
        # NEWLY ADDED: Standardize vegetation indices
        ndvi_std = (veg_indices['ndvi'] - self.ndvi_mean) / self.ndvi_std
        evi_std = (veg_indices['evi'] - self.evi_mean) / self.evi_std
        ndwi_std = (veg_indices['ndwi'] - self.ndwi_mean) / self.ndwi_std
        savi_std = (veg_indices['savi'] - self.savi_mean) / self.savi_std
        
        # Stack STANDARDIZED vegetation indices: [4, 32, 32]
        veg_indices_tensor = torch.stack([ndvi_std, evi_std, ndwi_std, savi_std], dim=0)
        
        # Standardize MODIS reflectance data
        data_tensor_modis250 = torch.stack(ref_list_modis250, dim=0)
        data_tensor_modis250 = standardize(data_tensor_modis250, self.modis250_mean, self.modis250_std, dim=0)
        
        data_tensor_modis500 = torch.stack(ref_list_modis500, dim=0)
        data_tensor_modis500 = standardize(data_tensor_modis500, self.modis500_mean, self.modis500_std, dim=0)
        
        # ===== Load Angles =====
        json_file_path_landsat = os.path.join(self.path_landsat, site, "site_metadata.json")
        json_file_path_modis = os.path.join(self.path_modis, site, "site_metadata.json")
        
        with open(json_file_path_landsat, 'r') as f:
            metadata_landsat = json.load(f)
        with open(json_file_path_modis, 'r') as f:
            metadata_modis = json.load(f)
        
        # Landsat angles
        sza_l = metadata_landsat["angles"]["SZA"][date]
        vza_l = metadata_landsat["angles"]["VZA"][date]
        saa_l = metadata_landsat["angles"]["SAA"][date]
        vaa_l = metadata_landsat["angles"]["VAA"][date]
        
        sza_cos_l = np.cos(np.radians(sza_l))
        vza_cos_l = np.cos(np.radians(vza_l))
        saa_cos_l = np.cos(np.radians(saa_l))
        vaa_cos_l = np.cos(np.radians(vaa_l))
        angles_landsat = [sza_cos_l, vza_cos_l, saa_cos_l, vaa_cos_l]
        
        # MODIS angles
        sza_m = metadata_modis["angles"]["SZA"][date]
        vza_m = metadata_modis["angles"]["VZA"][date]
        saa_m = metadata_modis["angles"]["SAA"][date]
        vaa_m = metadata_modis["angles"]["VAA"][date]
        
        sza_cos_m = np.cos(np.radians(sza_m))
        vza_cos_m = np.cos(np.radians(vza_m))
        saa_cos_m = np.cos(np.radians(saa_m))
        vaa_cos_m = np.cos(np.radians(vaa_m))
        angles_modis = [sza_cos_m, vza_cos_m, saa_cos_m, vaa_cos_m]
        
        # Standardize angles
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
        
        # ===== Load Auxiliary Data =====
        # DEM
        with rasterio.open(os.path.join(path_aux, "dem.tif")) as src:
            dem = src.read(1).astype(np.float32)
            dem[dem < -9000] = self.dem_mean.item()  # Replace nodata with mean
            dem = torch.from_numpy(dem)
            dem = (dem - self.dem_mean) / self.dem_std
        
        # Slope
        with rasterio.open(os.path.join(path_aux, "slope.tif")) as src:
            slope = src.read(1).astype(np.float32)
            slope = torch.from_numpy(slope)
            slope = (slope - self.slope_mean) / self.slope_std
        
        # Aspect (convert to sin/cos)
        with rasterio.open(os.path.join(path_aux, "aspect.tif")) as src:
            aspect = src.read(1).astype(np.float32)
            aspect_rad = np.radians(aspect)
            aspect_sin = np.sin(aspect_rad)
            aspect_cos = np.cos(aspect_rad)
            aspect_sin = torch.from_numpy(aspect_sin)
            aspect_cos = torch.from_numpy(aspect_cos)
            aspect_sin = (aspect_sin - self.aspect_sin_mean) / self.aspect_sin_std
            aspect_cos = (aspect_cos - self.aspect_cos_mean) / self.aspect_cos_std
        
        # Landcover (remap from [10,20,...,100] to [0,1,...,9])
        with rasterio.open(os.path.join(path_aux, "landcover.tif")) as src:
            landcover = src.read(1).astype(np.int64)
            
            # Remap classes to 0-9
            landcover_remapped = np.zeros_like(landcover)
            for original_class, new_class in self.landcover_mapping.items():
                landcover_remapped[landcover == original_class] = new_class
            
            landcover = torch.from_numpy(landcover_remapped)
        
        # Stack auxiliary continuous data: [4, 256, 256]
        aux_continuous = torch.stack([dem, slope, aspect_sin, aspect_cos], dim=0)
        
        return {
            "landsat_ref": data_tensor_landsat,          # [6, 256, 256] - Ground truth
            "modis_250_ref": data_tensor_modis250,       # [2, 32, 32] - Red, NIR (STANDARDIZED)
            "modis_500_ref": data_tensor_modis500,       # [4, 16, 16] - Blue, Green, SWIR1, SWIR2 (STANDARDIZED)
            "landsat_angles": angles_landsat,            # [4] - Viewing geometry (STANDARDIZED)
            "modis_angles": angles_modis,                # [4] - Viewing geometry (STANDARDIZED)
            "aux_continuous": aux_continuous,            # [4, 256, 256] - DEM, Slope, Aspect_sin, Aspect_cos (STANDARDIZED)
            "aux_landcover": landcover,                  # [256, 256] - Integer class labels (0-9)
            "veg_indices": veg_indices_tensor            # [4, 32, 32] - NDVI, EVI, NDWI, SAVI (STANDARDIZED) ✅ NEW!
        }