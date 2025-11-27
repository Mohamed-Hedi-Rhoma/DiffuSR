import rasterio 
import os 
import numpy as np
import shutil


def clean_landsat_and_modis_by_mask(path_landsat, path_modis, mask_threshold=25):
    """
    Delete Landsat and corresponding MODIS samples if more than mask_threshold% of pixels are masked.
    
    Args:
        path_landsat: Path to Landsat data directory
        path_modis: Path to MODIS data directory
        mask_threshold: Maximum acceptable masked percentage (default 50%)
    
    Returns:
        dict: Statistics about processed images
    """
    stats = {
        'total_images': 0,
        'deleted_landsat': 0,
        'deleted_modis': 0,
        'kept_images': 0,
        'masked_percentages': []
    }
    
    print("Starting mask-based cleaning...")
    
    for subdir in os.listdir(path_landsat):
        landsat_site_dir = os.path.join(path_landsat, subdir)
        modis_site_dir = os.path.join(path_modis, subdir)
        
        if not os.path.isdir(landsat_site_dir):
            continue
        
        print(f"\nProcessing site: {subdir}")
        
        for dir_date in os.listdir(landsat_site_dir):
            landsat_date_path = os.path.join(landsat_site_dir, dir_date)
            modis_date_path = os.path.join(modis_site_dir, dir_date)
            
            if not os.path.isdir(landsat_date_path):
                continue
            
            # Check a reference band (e.g., red band) for Landsat
            ref_band_path = os.path.join(landsat_date_path, "red.tif")
            
            if not os.path.exists(ref_band_path):
                print(f"  Warning: No reference band found for {landsat_date_path}")
                continue
            
            try:
                # Read with masking enabled
                with rasterio.open(ref_band_path) as src:
                    # Read as masked array (respects nodata values)
                    data = src.read(1, masked=True)
                
                # Calculate masked percentage
                total_pixels = data.size
                masked_pixels = np.sum(data.mask)  # True values in mask
                masked_percentage = (masked_pixels / total_pixels) * 100
                
                stats['total_images'] += 1
                stats['masked_percentages'].append(masked_percentage)
                
                if masked_percentage > mask_threshold:
                    # Delete Landsat folder
                    print(f"  Deleting Landsat {dir_date}: {masked_percentage:.2f}% masked")
                    shutil.rmtree(landsat_date_path)
                    stats['deleted_landsat'] += 1
                    
                    # Delete corresponding MODIS folder if it exists
                    if os.path.exists(modis_date_path) and os.path.isdir(modis_date_path):
                        print(f"  Deleting corresponding MODIS {dir_date}")
                        shutil.rmtree(modis_date_path)
                        stats['deleted_modis'] += 1
                else:
                    print(f"  Keeping {dir_date}: {masked_percentage:.2f}% masked")
                    stats['kept_images'] += 1
                    
            except Exception as e:
                print(f"  Error processing {landsat_date_path}: {e}")
    
    return stats


# Usage
stats = clean_landsat_and_modis_by_mask(
    path_landsat="/home/mrhouma/Documents/DiffuSR/landsat_data",
    path_modis="/home/mrhouma/Documents/DiffuSR/modis_data",
    mask_threshold=25  # Delete if more than 50% is masked
)

print(f"\nCleaning completed:")
print(f"  Total images processed: {stats['total_images']}")
print(f"  Landsat folders deleted: {stats['deleted_landsat']}")
print(f"  MODIS folders deleted: {stats['deleted_modis']}")
print(f"  Images kept: {stats['kept_images']}")
print(f"  Average masked percentage: {np.mean(stats['masked_percentages']):.2f}%")