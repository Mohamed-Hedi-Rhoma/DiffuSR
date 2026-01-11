import os
import rasterio
import numpy as np
import torch
from torchvision.transforms.functional import resize
from tqdm import tqdm


def calculate_vegetation_indices(red, nir, blue, swir1):
    """
    Calculate vegetation indices from MODIS bands.
    """
    eps = 1e-8
    
    # NDVI: (NIR - Red) / (NIR + Red)
    ndvi = (nir - red) / (nir + red + eps)
    
    # EVI: 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
    blue_250 = resize(blue.unsqueeze(0), [red.shape[-2], red.shape[-1]]).squeeze(0)
    evi = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue_250 + 1.0 + eps)
    
    # NDWI: (NIR - SWIR1) / (NIR + SWIR1)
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


def compute_vegetation_indices_statistics(modis_path, max_sites=None):
    """
    Compute mean and std for all vegetation indices across the MODIS dataset.
    
    Args:
        modis_path: Path to MODIS data directory
        max_sites: Maximum number of sites to process (None = all sites)
    
    Returns:
        Dictionary with mean and std for each index
    """
    
    print("="*80)
    print("COMPUTING VEGETATION INDICES STATISTICS")
    print("="*80)
    
    # Get all sites
    sites = sorted([
        s for s in os.listdir(modis_path) 
        if os.path.isdir(os.path.join(modis_path, s))
    ])
    
    if max_sites is not None:
        sites = sites[:max_sites]
        print(f"Processing {len(sites)} sites (limited to {max_sites})")
    else:
        print(f"Processing ALL {len(sites)} sites")
    
    # Storage for all indices
    all_ndvi = []
    all_evi = []
    all_ndwi = []
    all_savi = []
    
    total_dates = 0
    failed_dates = 0
    
    # Process each site
    for site_idx, site in enumerate(tqdm(sites, desc="Processing sites")):
        site_path = os.path.join(modis_path, site)
        
        # Get all dates for this site
        dates = sorted([
            d for d in os.listdir(site_path) 
            if os.path.isdir(os.path.join(site_path, d))
        ])
        
        for date in dates:
            date_path = os.path.join(site_path, date)
            
            try:
                # Check if all required bands exist
                required_bands = ['red.tif', 'nir.tif', 'blue.tif', 'swir1.tif']
                if not all(os.path.exists(os.path.join(date_path, band)) for band in required_bands):
                    failed_dates += 1
                    continue
                
                # Load MODIS bands
                with rasterio.open(os.path.join(date_path, "red.tif")) as src:
                    red = src.read(1).astype(np.float32) * 0.0001
                
                with rasterio.open(os.path.join(date_path, "nir.tif")) as src:
                    nir = src.read(1).astype(np.float32) * 0.0001
                
                with rasterio.open(os.path.join(date_path, "blue.tif")) as src:
                    blue = src.read(1).astype(np.float32) * 0.0001
                
                with rasterio.open(os.path.join(date_path, "swir1.tif")) as src:
                    swir1 = src.read(1).astype(np.float32) * 0.0001
                
                # Convert to tensors
                red = torch.from_numpy(red)
                nir = torch.from_numpy(nir)
                blue = torch.from_numpy(blue)
                swir1 = torch.from_numpy(swir1)
                
                # Calculate vegetation indices
                veg_indices = calculate_vegetation_indices(red, nir, blue, swir1)
                
                # Collect values
                all_ndvi.append(veg_indices['ndvi'].flatten())
                all_evi.append(veg_indices['evi'].flatten())
                all_ndwi.append(veg_indices['ndwi'].flatten())
                all_savi.append(veg_indices['savi'].flatten())
                
                total_dates += 1
                
            except Exception as e:
                failed_dates += 1
                continue
        
        # Print progress every 10 sites
        if (site_idx + 1) % 10 == 0:
            print(f"\n  Processed {site_idx + 1}/{len(sites)} sites, {total_dates} dates successfully")
    
    print(f"\n{'='*80}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*80}")
    print(f"Total dates processed: {total_dates}")
    print(f"Failed dates: {failed_dates}")
    
    if total_dates == 0:
        print("\n❌ ERROR: No valid dates processed!")
        return None
    
    # Concatenate all values
    print("\nConcatenating data...")
    all_ndvi = torch.cat(all_ndvi)
    all_evi = torch.cat(all_evi)
    all_ndwi = torch.cat(all_ndwi)
    all_savi = torch.cat(all_savi)
    
    print(f"Total pixels per index: {len(all_ndvi):,}")
    
    # Compute statistics
    print("\nComputing statistics...")
    
    stats = {
        'ndvi_mean': all_ndvi.mean().item(),
        'ndvi_std': all_ndvi.std().item(),
        'ndvi_min': all_ndvi.min().item(),
        'ndvi_max': all_ndvi.max().item(),
        
        'evi_mean': all_evi.mean().item(),
        'evi_std': all_evi.std().item(),
        'evi_min': all_evi.min().item(),
        'evi_max': all_evi.max().item(),
        
        'ndwi_mean': all_ndwi.mean().item(),
        'ndwi_std': all_ndwi.std().item(),
        'ndwi_min': all_ndwi.min().item(),
        'ndwi_max': all_ndwi.max().item(),
        
        'savi_mean': all_savi.mean().item(),
        'savi_std': all_savi.std().item(),
        'savi_min': all_savi.min().item(),
        'savi_max': all_savi.max().item(),
    }
    
    # Print results
    print("\n" + "="*80)
    print("VEGETATION INDICES STATISTICS")
    print("="*80)
    
    print("\nNDVI (Normalized Difference Vegetation Index):")
    print(f"  Mean: {stats['ndvi_mean']:.6f}")
    print(f"  Std:  {stats['ndvi_std']:.6f}")
    print(f"  Min:  {stats['ndvi_min']:.6f}")
    print(f"  Max:  {stats['ndvi_max']:.6f}")
    
    print("\nEVI (Enhanced Vegetation Index):")
    print(f"  Mean: {stats['evi_mean']:.6f}")
    print(f"  Std:  {stats['evi_std']:.6f}")
    print(f"  Min:  {stats['evi_min']:.6f}")
    print(f"  Max:  {stats['evi_max']:.6f}")
    
    print("\nNDWI (Normalized Difference Water Index):")
    print(f"  Mean: {stats['ndwi_mean']:.6f}")
    print(f"  Std:  {stats['ndwi_std']:.6f}")
    print(f"  Min:  {stats['ndwi_min']:.6f}")
    print(f"  Max:  {stats['ndwi_max']:.6f}")
    
    print("\nSAVI (Soil Adjusted Vegetation Index):")
    print(f"  Mean: {stats['savi_mean']:.6f}")
    print(f"  Std:  {stats['savi_std']:.6f}")
    print(f"  Min:  {stats['savi_min']:.6f}")
    print(f"  Max:  {stats['savi_max']:.6f}")
    
    print("\n" + "="*80)
    print("COPY THESE VALUES TO YOUR DATASET CLASS:")
    print("="*80)
    print(f"""
# Vegetation indices statistics
self.ndvi_mean = torch.tensor({stats['ndvi_mean']:.6f}, dtype=torch.float32)
self.ndvi_std = torch.tensor({stats['ndvi_std']:.6f}, dtype=torch.float32)
self.evi_mean = torch.tensor({stats['evi_mean']:.6f}, dtype=torch.float32)
self.evi_std = torch.tensor({stats['evi_std']:.6f}, dtype=torch.float32)
self.ndwi_mean = torch.tensor({stats['ndwi_mean']:.6f}, dtype=torch.float32)
self.ndwi_std = torch.tensor({stats['ndwi_std']:.6f}, dtype=torch.float32)
self.savi_mean = torch.tensor({stats['savi_mean']:.6f}, dtype=torch.float32)
self.savi_std = torch.tensor({stats['savi_std']:.6f}, dtype=torch.float32)
""")
    print("="*80)
    
    return stats


if __name__ == "__main__":
    # Set your MODIS data path
    modis_path = "/home/mrhouma/Documents/DiffuSR/modis_data"  # CHANGE THIS TO YOUR PATH
    
    # Compute statistics
    # Use max_sites=50 for quick test, or max_sites=None for all sites
    stats = compute_vegetation_indices_statistics(
        modis_path=modis_path,
        max_sites=None  # Set to 50 for quick test, None for all data
    )
    
    if stats:
        print("\n✅ Statistics computed successfully!")
        print("Copy the values above to your DiffuSR dataset class __init__ method")
    else:
        print("\n❌ Failed to compute statistics")