import rasterio 
import os 
import numpy as np
import shutil
import torch 
from rasterio.warp import reproject, Resampling
from torchvision.transforms.functional import resize

def stats_landsat(path_data):
    """
    Calculate statistics for Landsat data (256x256 pixels, 30m resolution).
    Bands: blue, green, red, nir, swir1, swir2
    """
    band_names = ['blue.tif', 'green.tif', 'red.tif', 'nir.tif', 'swir1.tif', 'swir2.tif']
    
    # Collect all pixel values per band for quantile calculation
    all_pixels = [[] for _ in range(6)]  # One list per band
    
    for subdir in os.listdir(path_data):
        dir_path = os.path.join(path_data, subdir)
        if os.path.isdir(dir_path):
            for date in os.listdir(dir_path):
                date_path = os.path.join(dir_path, date)
                if os.path.isdir(date_path):
                    skip_date = False
                    for i, file_name in enumerate(band_names):
                        file_path = os.path.join(date_path, file_name)
                        if not os.path.exists(file_path):
                            print(f"Warning: Missing {file_path}, skipping date")
                            skip_date = True
                            break
                        
                        with rasterio.open(file_path) as src:
                            data = src.read(1)
                        
                        # Landsat 8/9 Collection 2 scaling
                        data = data.astype(np.float32) * 0.0000275 - 0.2
                        
                        # Convert to tensor (keep as 256x256)
                        data_tensor = torch.from_numpy(data)
                        
                        # Store flattened pixels for this band
                        all_pixels[i].append(data_tensor.flatten())
                    
                    if not skip_date:
                        print(f"Processed {date_path}")
    
    # Concatenate all pixels per band and compute quantile-based stats
    means = []
    stds = []
    max_samples = int(1e7)
    
    for i in range(6):
        if len(all_pixels[i]) > 0:
            band_data = torch.cat(all_pixels[i]).float()
            
            # Sample if too large
            if band_data.numel() > max_samples:
                indices = torch.randperm(band_data.numel())[:max_samples]
                band_data_sampled = band_data[indices]
            else:
                band_data_sampled = band_data
            
            # Quantile-based normalization (median for mean, IQR for std)
            norm_mean = torch.quantile(band_data_sampled, q=0.5)
            norm_std = torch.quantile(band_data_sampled, q=0.95) - torch.quantile(band_data_sampled, q=0.05)
            
            means.append(norm_mean)
            stds.append(norm_std)
            
            # Free memory
            del band_data, band_data_sampled
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return torch.tensor(means), torch.tensor(stds)


def stats_modis_250m(path_data):
    """
    Calculate statistics for MODIS 250m bands (32x32 pixels).
    Bands: red, nir
    """
    band_names = ['red.tif', 'nir.tif']
    
    # Collect all pixel values per band
    all_pixels = [[] for _ in range(2)]  # One list per band
    
    for subdir in os.listdir(path_data):
        dir_path = os.path.join(path_data, subdir)
        if os.path.isdir(dir_path):
            for date in os.listdir(dir_path):
                date_path = os.path.join(dir_path, date)
                if os.path.isdir(date_path):
                    skip_date = False
                    for i, file_name in enumerate(band_names):
                        file_path = os.path.join(date_path, file_name)
                        if not os.path.exists(file_path):
                            print(f"Warning: Missing {file_path}, skipping date")
                            skip_date = True
                            break
                        
                        with rasterio.open(file_path) as src:
                            data = src.read(1)
                        
                        # MODIS scaling: divide by 10000
                        data = data.astype(np.float32) * 0.0001
                        
                        # Convert to tensor (keep as 32x32)
                        data_tensor = torch.from_numpy(data)
                        
                        # Store flattened pixels for this band
                        all_pixels[i].append(data_tensor.flatten())
                    
                    if not skip_date:
                        print(f"Processed 250m: {date_path}")
    
    # Concatenate all pixels per band and compute quantile-based stats
    means = []
    stds = []
    max_samples = int(1e7)
    
    for i in range(2):
        if len(all_pixels[i]) > 0:
            band_data = torch.cat(all_pixels[i]).float()
            
            # Sample if too large
            if band_data.numel() > max_samples:
                indices = torch.randperm(band_data.numel())[:max_samples]
                band_data_sampled = band_data[indices]
            else:
                band_data_sampled = band_data
            
            # Quantile-based normalization
            norm_mean = torch.quantile(band_data_sampled, q=0.5)
            norm_std = torch.quantile(band_data_sampled, q=0.95) - torch.quantile(band_data_sampled, q=0.1)
            
            means.append(norm_mean)
            stds.append(norm_std)
            
            # Free memory
            del band_data, band_data_sampled
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return torch.tensor(means), torch.tensor(stds)


def stats_modis_500m(path_data):
    """
    Calculate statistics for MODIS 500m bands (16x16 pixels).
    Bands: blue, green, swir1, swir2
    """
    band_names = ['blue.tif', 'green.tif', 'swir1.tif', 'swir2.tif']
    
    # Collect all pixel values per band
    all_pixels = [[] for _ in range(4)]  # One list per band
    
    for subdir in os.listdir(path_data):
        dir_path = os.path.join(path_data, subdir)
        if os.path.isdir(dir_path):
            for date in os.listdir(dir_path):
                date_path = os.path.join(dir_path, date)
                if os.path.isdir(date_path):
                    skip_date = False
                    for i, file_name in enumerate(band_names):
                        file_path = os.path.join(date_path, file_name)
                        if not os.path.exists(file_path):
                            print(f"Warning: Missing {file_path}, skipping date")
                            skip_date = True
                            break
                        
                        with rasterio.open(file_path) as src:
                            data = src.read(1)
                        
                        # MODIS scaling: divide by 10000
                        data = data.astype(np.float32) * 0.0001
                        
                        # Convert to tensor (keep as 16x16)
                        data_tensor = torch.from_numpy(data)
                        
                        # Store flattened pixels for this band
                        all_pixels[i].append(data_tensor.flatten())
                    
                    if not skip_date:
                        print(f"Processed 500m: {date_path}")
    
    # Concatenate all pixels per band and compute quantile-based stats
    means = []
    stds = []
    max_samples = int(1e7)
    
    for i in range(4):
        if len(all_pixels[i]) > 0:
            band_data = torch.cat(all_pixels[i]).float()
            
            # Sample if too large
            if band_data.numel() > max_samples:
                indices = torch.randperm(band_data.numel())[:max_samples]
                band_data_sampled = band_data[indices]
            else:
                band_data_sampled = band_data
            
            # Quantile-based normalization
            norm_mean = torch.quantile(band_data_sampled, q=0.5)
            norm_std = torch.quantile(band_data_sampled, q=0.95) - torch.quantile(band_data_sampled, q=0.1)
            
            means.append(norm_mean)
            stds.append(norm_std)
            
            # Free memory
            del band_data, band_data_sampled
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return torch.tensor(means), torch.tensor(stds)


# Usage
print("Landsat stats (256x256):")
landsat_means, landsat_stds = stats_landsat("/home/mrhouma/Documents/DiffuSR/landsat_data")


print("\nMODIS 250m stats (32x32):")
modis_250m_means, modis_250m_stds = stats_modis_250m("/home/mrhouma/Documents/DiffuSR/modis_data")


print("\nMODIS 500m stats (16x16):")
modis_500m_means, modis_500m_stds = stats_modis_500m("/home/mrhouma/Documents/DiffuSR/modis_data")
print(f"Means landsat : {landsat_means}")
print(f"Stds landsat : {landsat_stds}")
print(f"Means modis 250: {modis_250m_means}")
print(f"Stds modis 250: {modis_250m_stds}")
print(f"Means modis 500: {modis_500m_means}")
print(f"Stds modis 500: {modis_500m_stds}")