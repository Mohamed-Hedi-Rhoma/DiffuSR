import rasterio 
import os 
import numpy as np
import shutil


def clean_landsat_and_modis_data(path_landsat, path_modis, cloud_threshold=10):
    """
    Clean Landsat data and delete corresponding MODIS data for cloudy dates.
    
    Args:
        path_landsat: Path to Landsat data directory
        path_modis: Path to MODIS data directory
        cloud_threshold: Maximum acceptable cloud percentage (default 10%)
    
    Returns:
        dict: Statistics about processed images
    """
    stats = {
        'total_images': 0,
        'deleted_landsat': 0,
        'deleted_modis': 0,
        'kept_images': 0,
        'cloud_percentages': []
    }
    
    print("Starting Landsat and MODIS cleaning...")
    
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
            
            # Read Landsat QA
            qa_pixel_path = os.path.join(landsat_date_path, "qa_pixel.tif")
            
            if not os.path.exists(qa_pixel_path):
                print(f"  Warning: No QA file found for {landsat_date_path}")
                continue
            
            with rasterio.open(qa_pixel_path) as src:
                data = src.read(1)
            
            # Extract cloud information from Landsat QA
            dilated_cloud = (data & (1 << 1)) > 0  # Bit 1
            cirrus = (data & (1 << 2)) > 0         # Bit 2
            cloud = (data & (1 << 3)) > 0          # Bit 3
            cloud_shadow = (data & (1 << 4)) > 0   # Bit 4
            
            cloud_mask = dilated_cloud | cirrus | cloud | cloud_shadow
            cloud_mask = cloud_mask.astype(np.uint8)
            total_pixels = cloud_mask.size
            cloud_pixels = np.sum(cloud_mask)
            cloud_percentage = (cloud_pixels / total_pixels) * 100
            
            stats['total_images'] += 1
            stats['cloud_percentages'].append(cloud_percentage)
            
            if cloud_percentage > cloud_threshold:
                # Delete Landsat folder
                print(f"  Deleting Landsat {dir_date}: {cloud_percentage:.2f}% clouds")
                shutil.rmtree(landsat_date_path)
                stats['deleted_landsat'] += 1
                
                # Delete corresponding MODIS folder if it exists
                if os.path.exists(modis_date_path) and os.path.isdir(modis_date_path):
                    print(f"  Deleting corresponding MODIS {dir_date}")
                    shutil.rmtree(modis_date_path)
                    stats['deleted_modis'] += 1
            else:
                print(f"  Keeping {dir_date}: {cloud_percentage:.2f}% clouds")
                stats['kept_images'] += 1
    
    return stats


# Usage
stats = clean_landsat_and_modis_data(
    path_landsat="/home/mrhouma/Documents/DiffuSR/landsat_data",
    path_modis="/home/mrhouma/Documents/DiffuSR/modis_data",
    cloud_threshold=12
)

print(f"\nCleaning completed:")
print(f"  Total images processed: {stats['total_images']}")
print(f"  Landsat folders deleted: {stats['deleted_landsat']}")
print(f"  MODIS folders deleted: {stats['deleted_modis']}")
print(f"  Images kept: {stats['kept_images']}")