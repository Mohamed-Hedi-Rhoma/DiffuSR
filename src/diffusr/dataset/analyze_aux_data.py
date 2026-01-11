import os
import rasterio
import numpy as np

aux_path = "auxiliary_data"
sites = sorted([s for s in os.listdir(aux_path) if os.path.isdir(os.path.join(aux_path, s))])

dem_values = []
slope_values = []
aspect_values = []
landcover_values = []

for site in sites:
    site_path = os.path.join(aux_path, site)
    
    if os.path.exists(os.path.join(site_path, "dem.tif")):
        with rasterio.open(os.path.join(site_path, "dem.tif")) as src:
            dem = src.read(1).astype(np.float32)
            valid_dem = dem[dem > -9000]
            dem_values.extend(valid_dem.flatten())
    
    if os.path.exists(os.path.join(site_path, "slope.tif")):
        with rasterio.open(os.path.join(site_path, "slope.tif")) as src:
            slope = src.read(1).astype(np.float32)
            slope_values.extend(slope.flatten())
    
    if os.path.exists(os.path.join(site_path, "aspect.tif")):
        with rasterio.open(os.path.join(site_path, "aspect.tif")) as src:
            aspect = src.read(1).astype(np.float32)
            aspect_values.extend(aspect.flatten())
    
    if os.path.exists(os.path.join(site_path, "landcover.tif")):
        with rasterio.open(os.path.join(site_path, "landcover.tif")) as src:
            landcover = src.read(1)
            landcover_values.extend(landcover.flatten())

print("CORRECTED GLOBAL STATISTICS")
print("="*60)

dem_array = np.array(dem_values)
print(f"DEM (filtered): mean={dem_array.mean():.2f}, std={dem_array.std():.2f}, min={dem_array.min():.1f}, max={dem_array.max():.1f}")

slope_array = np.array(slope_values)
print(f"Slope: mean={slope_array.mean():.2f}, std={slope_array.std():.2f}")

aspect_array = np.array(aspect_values)
aspect_sin = np.sin(np.radians(aspect_array))
aspect_cos = np.cos(np.radians(aspect_array))
print(f"Aspect sin: mean={aspect_sin.mean():.4f}, std={aspect_sin.std():.4f}")
print(f"Aspect cos: mean={aspect_cos.mean():.4f}, std={aspect_cos.std():.4f}")

# ===== NEW: LANDCOVER ANALYSIS =====
print("\n" + "="*60)
print("LANDCOVER CLASS ANALYSIS")
print("="*60)

landcover_array = np.array(landcover_values)

# Get unique classes
unique_classes = np.unique(landcover_array)
print(f"\nUnique landcover classes found: {sorted(unique_classes.tolist())}")
print(f"Number of unique classes: {len(unique_classes)}")
print(f"Min class value: {landcover_array.min()}")
print(f"Max class value: {landcover_array.max()}")

# Count pixels per class
print("\nClass distribution:")
for class_val in sorted(unique_classes):
    count = np.sum(landcover_array == class_val)
    percentage = (count / len(landcover_array)) * 100
    print(f"  Class {class_val:3d}: {count:12,} pixels ({percentage:5.2f}%)")

# Check for problematic values
print("\nPotential issues:")
if landcover_array.min() < 0:
    print(f"  ⚠️ NEGATIVE values found! Min: {landcover_array.min()}")
if landcover_array.max() >= 11:
    print(f"  ⚠️ Values >= 11 found! Max: {landcover_array.max()}")
    print(f"     Your embedding expects 0-10, but data has up to {landcover_array.max()}")
if len(unique_classes) > 11:
    print(f"  ⚠️ More than 11 classes found! ({len(unique_classes)} classes)")

print("\n" + "="*60)
print("FINAL NORMALIZATION STRATEGY:")
print("="*60)
print("DEM: (x - mean) / std, filter nodata first")
print("Slope: (x - mean) / std OR x / 90")
print("Aspect: [sin(radians(x)), cos(radians(x))], then standardize each")
print(f"Landcover: Use embedding layer ({len(unique_classes)} classes → 8-16 dim) OR one-hot")
print("="*60)