import rasterio 
import os 
import numpy as np
import shutil


def clean_landsat_and_modis_by_modis_quality(path_landsat, path_modis, 
                                               min_valid_percentage=75):
    """
    Delete Landsat and MODIS samples if MODIS data has too many invalid pixels.
    
    Based on MODIS Surface Reflectance User's Guide:
    - Fill value: -28672
    - Valid range: -100 to 16000 (before scaling)
    - Scale factor: 0.0001
    
    Args:
        path_landsat: Path to Landsat data directory
        path_modis: Path to MODIS data directory
        min_valid_percentage: Minimum acceptable valid pixel percentage (default 75%)
    
    Returns:
        dict: Statistics about processed images
    """
    stats = {
        'total_images': 0,
        'deleted_landsat': 0,
        'deleted_modis': 0,
        'kept_images': 0,
        'valid_percentages': [],
        'deleted_dates': []
    }
    
    print("Starting MODIS quality-based cleaning...")
    print("Using MODIS valid range: -100 to 16000 (unscaled)")
    print("Fill value: -28672")
    
    for subdir in os.listdir(path_modis):
        modis_site_dir = os.path.join(path_modis, subdir)
        landsat_site_dir = os.path.join(path_landsat, subdir)
        
        if not os.path.isdir(modis_site_dir):
            continue
        
        print(f"\nProcessing site: {subdir}")
        
        for dir_date in os.listdir(modis_site_dir):
            modis_date_path = os.path.join(modis_site_dir, dir_date)
            landsat_date_path = os.path.join(landsat_site_dir, dir_date)
            
            if not os.path.isdir(modis_date_path):
                continue
            
            # Check MODIS 250m red band (most critical for vegetation)
            ref_band_path = os.path.join(modis_date_path, "red.tif")
            
            if not os.path.exists(ref_band_path):
                print(f"  Warning: No MODIS red band found for {modis_date_path}")
                continue
            
            try:
                # Read MODIS data (BEFORE scaling)
                with rasterio.open(ref_band_path) as src:
                    data = src.read(1)
                
                # Check valid pixels according to MODIS specification
                # Valid range: -100 to 16000 (unscaled)
                # Fill value: -28672
                valid_mask = (data >= -100) & (data <= 16000)
                total_pixels = data.size
                valid_pixels = np.sum(valid_mask)
                valid_percentage = (valid_pixels / total_pixels) * 100
                
                stats['total_images'] += 1
                stats['valid_percentages'].append(valid_percentage)
                
                if valid_percentage < min_valid_percentage:
                    # Delete MODIS folder
                    print(f"  Deleting MODIS {dir_date}: only {valid_percentage:.2f}% valid pixels")
                    shutil.rmtree(modis_date_path)
                    stats['deleted_modis'] += 1
                    stats['deleted_dates'].append(f"{subdir}/{dir_date}")
                    
                    # Delete corresponding Landsat folder if it exists
                    if os.path.exists(landsat_date_path) and os.path.isdir(landsat_date_path):
                        print(f"  Deleting corresponding Landsat {dir_date}")
                        shutil.rmtree(landsat_date_path)
                        stats['deleted_landsat'] += 1
                else:
                    print(f"  Keeping {dir_date}: {valid_percentage:.2f}% valid pixels")
                    stats['kept_images'] += 1
                    
            except Exception as e:
                print(f"  Error processing {modis_date_path}: {e}")
    
    return stats


# Usage
stats = clean_landsat_and_modis_by_modis_quality(
    path_landsat="/home/mrhouma/Documents/DiffuSR/landsat_data",
    path_modis="/home/mrhouma/Documents/DiffuSR/modis_data",
    min_valid_percentage=75  # Require at least 75% valid pixels
)

print(f"\nCleaning completed:")
print(f"  Total images processed: {stats['total_images']}")
print(f"  MODIS folders deleted: {stats['deleted_modis']}")
print(f"  Landsat folders deleted: {stats['deleted_landsat']}")
print(f"  Images kept: {stats['kept_images']}")
if stats['valid_percentages']:
    print(f"  Average valid percentage: {np.mean(stats['valid_percentages']):.2f}%")
    print(f"  Min valid percentage: {np.min(stats['valid_percentages']):.2f}%")
    print(f"  Max valid percentage: {np.max(stats['valid_percentages']):.2f}%")