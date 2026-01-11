import rasterio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
import sys

def visualize_auxiliary_data(site_path):
    """
    Visualize DEM, slope, aspect, and land cover for a given site.
    
    Args:
        site_path (str): Path to the site directory (e.g., 'auxiliary_data/US_Harvard_DBF')
    """
    # Define the files to visualize
    files = {
        'dem.tif': 'DEM (Elevation)',
        'slope.tif': 'Slope (degrees)',
        'aspect.tif': 'Aspect (degrees)',
        'landcover.tif': 'Land Cover'
    }
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # ESA WorldCover color scheme
    landcover_colors = {
        10: '#006400',   # Tree cover - dark green
        20: '#ffbb22',   # Shrubland - orange
        30: '#ffff4c',   # Grassland - yellow
        40: '#f096ff',   # Cropland - pink
        50: '#fa0000',   # Built-up - red
        60: '#b4b4b4',   # Bare/sparse - gray
        70: '#f0f0f0',   # Snow/ice - white
        80: '#0064c8',   # Water - blue
        90: '#0096a0',   # Wetland - cyan
        95: '#00cf75',   # Mangroves - teal
        100: '#fae6a0'   # Moss/lichen - beige
    }
    
    landcover_labels = {
        10: 'Tree cover',
        20: 'Shrubland',
        30: 'Grassland',
        40: 'Cropland',
        50: 'Built-up',
        60: 'Bare/sparse',
        70: 'Snow/ice',
        80: 'Water',
        90: 'Wetland',
        95: 'Mangroves',
        100: 'Moss/lichen'
    }
    
    for idx, (filename, title) in enumerate(files.items()):
        file_path = f"{site_path}/{filename}"
        
        try:
            # Read the GeoTIFF
            with rasterio.open(file_path) as src:
                data = src.read(1)
                
                # Handle no-data values
                nodata = src.nodata
                if nodata is not None:
                    data = np.ma.masked_equal(data, nodata)
                
                # Plot based on file type
                if filename == 'landcover.tif':
                    # Get unique classes in the data
                    unique_classes = np.unique(data[~data.mask] if hasattr(data, 'mask') else data)
                    unique_classes = unique_classes[unique_classes > 0]  # Remove 0 if present
                    
                    # Create custom colormap for present classes
                    colors_list = [landcover_colors.get(int(c), '#000000') for c in unique_classes]
                    cmap = ListedColormap(colors_list)
                    
                    im = axes[idx].imshow(data, cmap=cmap, interpolation='nearest')
                    
                    # Create legend
                    legend_labels = [landcover_labels.get(int(c), f'Class {c}') for c in unique_classes]
                    legend_elements = [plt.Rectangle((0,0),1,1, fc=landcover_colors.get(int(c), '#000000'), 
                                                     label=f'{int(c)}: {landcover_labels.get(int(c), "Unknown")}') 
                                      for c in unique_classes]
                    axes[idx].legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5), 
                                    fontsize=8, framealpha=0.9)
                    
                elif filename == 'aspect.tif':
                    # Use circular colormap for aspect (0-360 degrees)
                    im = axes[idx].imshow(data, cmap='hsv', vmin=0, vmax=360)
                    cbar = plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
                    cbar.set_label('Degrees (0=N, 90=E, 180=S, 270=W)', fontsize=8)
                    
                else:
                    # Regular colormap for DEM and slope
                    im = axes[idx].imshow(data, cmap='terrain' if filename == 'dem.tif' else 'YlOrRd')
                    cbar = plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)
                    cbar.set_label('Meters' if filename == 'dem.tif' else 'Degrees', fontsize=8)
                
                axes[idx].set_title(f"{title}\nShape: {data.shape}", fontsize=10, fontweight='bold')
                axes[idx].axis('off')
                
                # Print statistics
                print(f"\n{title}:")
                print(f"  Shape: {data.shape}")
                print(f"  Min: {np.min(data):.2f}")
                print(f"  Max: {np.max(data):.2f}")
                print(f"  Mean: {np.mean(data):.2f}")
                print(f"  Std: {np.std(data):.2f}")
                
                if filename == 'landcover.tif':
                    print(f"  Unique classes: {unique_classes}")
                
        except FileNotFoundError:
            axes[idx].text(0.5, 0.5, f'{filename}\nNot Found', 
                          ha='center', va='center', fontsize=12, color='red')
            axes[idx].set_title(title, fontsize=10, fontweight='bold')
            axes[idx].axis('off')
            print(f"\n{title}: FILE NOT FOUND")
    
    # Add main title with site name
    site_name = site_path.split('/')[-1]
    fig.suptitle(f'Auxiliary Data Visualization - {site_name}', 
                fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(f'{site_path}/visualization.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {site_path}/visualization.png")
    plt.show()


if __name__ == '__main__':
    # Example usage
    if len(sys.argv) > 1:
        site_path = sys.argv[1]
    else:
        # Default example
        site_path = "auxiliary_data/US_Harvard_DBF"
        print(f"No path provided. Using default: {site_path}")
        print(f"Usage: python visualize_auxiliary.py <path_to_site>")
        print(f"Example: python visualize_auxiliary.py auxiliary_data/Urban_Tokyo_Yoyogi\n")
    
    visualize_auxiliary_data(site_path)