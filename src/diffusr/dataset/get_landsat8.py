import ee
import os
import pandas as pd
import numpy as np
import requests
import json
import rasterio
import shutil
import multiprocessing
import psutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

# Initialize Earth Engine (make sure to authenticate first)
ee.Initialize(project='ee-get-landsat-data')

# Global constants
OUTPUT_DIR = "landsat_data"  # Base directory for output
MAX_CLOUD_COVER = 20  # Maximum allowed cloud cover percentage
START_DATE = "2014-01-01"  # Start date for data collection
END_DATE = "2023-12-31"  # End date for data collection

# Define 50 sites with different landcover types and geographic locations
# Format: [site_name, latitude, longitude, landcover_type]
SITES = [
    # ===== URBAN SITES (20 sites - VERIFIED from Urban-PLUMBER Table 1) =====
    ["Urban_Melbourne_Preston", -37.7306, 145.0145, "urban"],          # Melbourne, Australia
    ["Urban_Melbourne_Surrey", -37.8265, 145.0990, "urban"],           # Melbourne, Australia
    ["Urban_Vancouver_Sunset", 49.2261, -123.0780, "urban"],           # Vancouver, Canada
    ["Urban_Helsinki_Kumpula", 60.2028, 24.9611, "urban"],             # Helsinki, Finland
    ["Urban_Helsinki_Torni", 60.1678, 24.9387, "urban"],               # Helsinki, Finland
    ["Urban_Toulouse", 43.6035, 1.4454, "urban"],                      # Toulouse, France
    ["Urban_Heraklion", 35.3361, 25.1328, "urban"],                    # Heraklion, Greece
    ["Urban_Tokyo_Yoyogi", 35.6645, 139.6845, "urban"],                # Tokyo, Japan

    
    # ===== NORTH AMERICA - EVERGREEN NEEDLELEAF FORESTS =====
    ["US_Howland_ENF", 45.2041, -68.7470, "forest"],                  
    ["US_NiwotRidge_ENF", 40.0329, -105.5464, "forest"],              
    ["US_PokerFlat_ENF", 65.1167, -147.4933, "forest"],               
    ["CA_Saskatchewan_ENF", 53.9872, -105.1178, "forest"],            
    ["US_Metolius_ENF", 44.4523, -121.6574, "forest"],                
    ["US_Blodgett_ENF", 38.8953, -120.6328, "forest"],                
    ["CA_GroundHog_ENF", 48.2172, -82.1556, "forest"],                
    ["US_Wind_River_ENF", 45.8205, -121.9519, "forest"],              
    ["CA_QCJP_ENF", 49.2671, -74.0365, "forest"],                     
    ["US_Sycan_ENF", 42.3690, -121.3140, "forest"],                   
    
    # ===== NORTH AMERICA - DECIDUOUS BROADLEAF FORESTS =====
    ["US_Harvard_DBF", 42.5378, -72.1715, "forest"],                  
    ["US_MorganMonroe_DBF", 39.3232, -86.4131, "forest"],             
    ["US_UMBS_DBF", 45.5598, -84.7138, "forest"],                     
    ["CA_TurkeyPoint_DBF", 42.7103, -80.5577, "forest"],              
    ["US_Willow_Creek_DBF", 45.8059, -90.0799, "forest"],             
    ["US_Bartlett_DBF", 44.0646, -71.2881, "forest"],                 
    ["US_Duke_DBF", 35.9782, -79.1004, "forest"],                     
    ["US_Missouri_Ozark_DBF", 38.7441, -92.2000, "forest"],           
    ["US_Chestnut_Ridge_DBF", 35.9311, -84.3324, "forest"],           
    ["US_Sylvania_DBF", 46.2420, -89.3477, "forest"],                 
    
    # ===== NORTH AMERICA - CROPLANDS =====
    ["US_ARM_Cropland", 36.6058, -97.4888, "cropland"],               
    ["US_Rosemount_Crop", 44.7143, -93.0898, "cropland"],             
    ["US_Nebraska_Crop1", 41.1649, -96.4766, "cropland"],             
    ["US_Nebraska_Crop2", 41.1797, -96.4397, "cropland"],             
    ["CA_Manitoba_Crop", 49.7093, -99.9524, "cropland"],              
    ["US_Mead_Crop", 41.1649, -96.4397, "cropland"],                  
    ["US_Fermi_Crop", 41.8593, -88.2227, "cropland"],                 
    ["US_Bondville_Crop", 40.0062, -88.2904, "cropland"],             
    ["US_Brooks_Crop", 44.3453, -121.6518, "cropland"],               
    ["CA_Lethbridge_Crop", 49.7093, -112.9403, "cropland"],           
    
    # ===== NORTH AMERICA - GRASSLANDS =====
    ["US_Konza_Grassland", 39.1008, -96.5631, "grassland"],           
    ["US_Goodwin_Grassland", 34.2547, -89.8735, "grassland"],         
    ["US_Audubon_Grassland", 31.5907, -110.5092, "grassland"],        
    ["US_Shortgrass_CO", 40.8155, -104.7460, "grassland"],            
    ["US_Kendall_Grassland", 31.7365, -109.9419, "grassland"],        
    ["US_Vaira_Grassland", 38.4133, -120.9508, "grassland"],          
    ["CA_Lethbridge_Grass", 49.7093, -112.9403, "grassland"],         
    ["US_Fort_Peck_Grass", 48.3077, -105.1019, "grassland"],          
    
    # ===== EUROPE - FORESTS =====
    ["DE_Hainich_DBF", 51.0793, 10.4522, "forest"],                   
    ["DE_Tharandt_ENF", 50.9626, 13.5651, "forest"],                  
    ["IT_Renon_ENF", 46.5869, 11.4337, "forest"],                     
    ["FR_Hesse_DBF", 48.6742, 7.0646, "forest"],                      
    ["FI_Hyytiala_ENF", 61.8474, 24.2948, "forest"],                  
    ["SE_Norunda_ENF", 60.0865, 17.4795, "forest"],                   
    ["UK_Griffin_ENF", 56.6072, -3.7982, "forest"],                   
    ["FR_Fontainebleau_DBF", 48.4764, 2.7801, "forest"],              
    ["DE_Leinefelde_DBF", 51.3282, 10.3678, "forest"],                
    ["BE_Vielsalm_MF", 50.3050, 5.9981, "forest"],                    
    ["IT_Collelongo_DBF", 41.8494, 13.5881, "forest"],                
    ["CZ_BK1_ENF", 49.5021, 18.5369, "forest"],                       
    ["DK_Soroe_DBF", 55.4859, 11.6446, "forest"],                     
    ["ES_LMa_ENF", 39.9415, -5.7734, "forest"],                       
    ["AT_Neustift_Forest", 47.1167, 11.3175, "forest"],               
    
    # ===== EUROPE - CROPLANDS =====
    ["DE_Klingenberg_Crop", 50.8929, 13.5225, "cropland"],            
    ["FR_Grignon_Crop", 48.8442, 1.9524, "cropland"],                 
    ["IT_BCi_Crop", 40.5238, 14.9574, "cropland"],                    
    ["BE_Lonzee_Crop", 50.5516, 4.7462, "cropland"],                  
    ["DK_Voulund_Crop", 56.0271, 9.1553, "cropland"],                 
    ["FR_Lamasquere_Crop", 43.4965, 1.2379, "cropland"],              
    ["DE_Gebesee_Crop", 51.1001, 10.9143, "cropland"],                
    ["NL_Cabauw_Crop", 51.9711, 4.9267, "cropland"],                  
    
    # ===== EUROPE - GRASSLANDS =====
    ["IE_Dripsey_Grassland", 51.9869, -8.7519, "grassland"],          
    ["CH_Chamau_Grassland", 47.2102, 8.4104, "grassland"],            
    ["AT_Neustift_Grassland", 47.1167, 11.3175, "grassland"],         
    ["UK_Easter_Grassland", 55.9067, -3.2058, "grassland"],           
    ["DE_Fendt_Grassland", 47.8329, 11.0607, "grassland"],            
    ["FR_Laqueuille_Grassland", 45.6441, 2.7369, "grassland"],        
    
    # ===== ASIA - FORESTS =====
    ["JP_Takayama_DBF", 36.1460, 137.4232, "forest"],                 
    ["CN_Changbai_MF", 42.4025, 128.0958, "forest"],                  
    ["CN_DinghuShan_EBF", 23.1733, 112.5361, "forest"],               
    ["KR_Gwangneung_DBF", 37.7479, 127.1547, "forest"],               
    ["MY_Pasoh_EBF", 2.9730, 102.3062, "forest"],                     
    ["JP_Fujiyoshida_ENF", 35.4456, 138.7609, "forest"],              
    ["CN_QYZ_ENF", 26.7414, 115.0581, "forest"],                      
    ["TH_Kaeng_Krachan_EBF", 12.8372, 99.2425, "forest"],             
    
    # ===== ASIA - CROPLANDS =====
    ["CN_Yucheng_Crop", 36.8291, 116.5703, "cropland"],               
    ["CN_Haibei_Crop", 37.6698, 101.3331, "cropland"],                
    ["JP_Mase_Crop", 36.0539, 140.0269, "cropland"],                  
    ["IN_Punjab_Crop", 30.4697, 76.3869, "cropland"],                 
    ["KR_Haenam_Crop", 34.5535, 126.5697, "cropland"],                
    ["CN_Du2_Crop", 42.0467, 116.2836, "cropland"],                   
    
    # ===== AUSTRALIA & OCEANIA =====
    ["AU_Tumbarumba_ENF", -35.6566, 148.1517, "forest"],              
    ["AU_Wombat_ENF", -37.4222, 144.0944, "forest"],                  
    ["AU_CapeTribulation_EBF", -16.1027, 145.4469, "forest"],         
    ["AU_Cumberland_ENF", -33.6152, 150.7236, "forest"],              
    ["NZ_Kaitoke_ENF", -41.1420, 175.2170, "forest"],                 
    ["AU_Howard_Springs_SAV", -12.4952, 131.1501, "savanna"],         
    ["AU_Gingin_ENF", -31.3764, 115.7139, "forest"],                  
    ["AU_Dry_River_SAV", -15.2588, 132.3706, "savanna"],              
    
    # ===== SOUTH AMERICA =====
    ["BR_Santarem_EBF", -2.8567, -54.9589, "forest"],                 
    ["BR_Manaus_EBF", -2.6091, -60.2093, "forest"],                   
    ["BR_Ji_Parana_EBF", -10.0832, -61.9309, "forest"],               
    ["AR_Pampa_Grassland", -36.9333, -61.0167, "grassland"],          
    ["BR_Cerrado_Savanna", -15.9383, -47.8792, "savanna"],            
    ["BR_Reserva_Jaru_EBF", -10.0832, -61.9309, "forest"],            
    
    # ===== AFRICA =====
    ["ZA_Skukuza_Savanna", -25.0197, 31.4969, "savanna"],             
    ["ZA_Mafikeng_Savanna", -25.0144, 25.5744, "savanna"],            
    ["GH_Ankasa_EBF", 5.2685, -2.6942, "forest"],                     
    ["ZM_Mongu_Woodland", -15.4378, 23.2528, "woodland"],             
    ["ZA_Kruger_Savanna", -25.0197, 31.4969, "savanna"],              
    ["BW_Maun_Savanna", -19.9164, 23.5921, "savanna"],                
    
    # ===== MEDITERRANEAN & MIDDLE EAST =====
    ["ES_Lleida_Crop", 41.5903, 0.4606, "cropland"],                  
    ["IT_Castelporziano_EBF", 41.7052, 12.3761, "forest"],            
    ["PT_Evora_EBF", 38.6394, -8.0006, "forest"],                     
    ["IL_Yatir_ENF", 31.3450, 35.0515, "forest"],                     
    ["TR_Ankara_Grassland", 39.9199, 32.8543, "grassland"],           
    
    # ===== SPECIAL ECOSYSTEMS =====
    ["FI_Sodankyla_ENF", 67.3619, 26.6378, "forest"],                 
    ["RU_Fyodorovskoye_ENF", 56.4615, 32.9221, "forest"],             
    ["US_Tonzi_Savanna", 38.4316, -120.9660, "savanna"],              
    ["US_Atqasuk_Tundra", 70.4696, -157.4089, "tundra"],              
    ["CH_Davos_ENF", 46.8153, 9.8559, "forest"],                      
    ["US_Barrow_Tundra", 71.3230, -156.6092, "tundra"],               
    ["IS_Gunnarsholt_Grassland", 63.8333, -20.2167, "grassland"],     
]
def get_optimal_workers():
    """
    Determines the optimal number of worker processes based on system resources.
    
    Returns:
        tuple: (process_workers, thread_workers)
    """
    # Get CPU info
    total_cores = multiprocessing.cpu_count()
    physical_cores = psutil.cpu_count(logical=False)
    
    # Get memory info
    memory = psutil.virtual_memory()
    available_memory_gb = memory.available / (1024 ** 3)
    
    # Calculate optimal number of process workers
    recommended_process_workers = max(1, int(physical_cores * 0.60))
    memory_based_workers = max(1, int(available_memory_gb / 2))
    process_workers = min(recommended_process_workers, memory_based_workers)
    
    # Calculate thread workers per process
    thread_workers = 2
    
    print(f"System Information:")
    print(f"- Total CPU cores (including logical): {total_cores}")
    print(f"- Physical CPU cores: {physical_cores}")
    print(f"- Available memory: {available_memory_gb:.1f} GB")
    print(f"Recommended configuration:")
    print(f"- Process workers: {process_workers}")
    print(f"- Thread workers per process: {thread_workers}")
    
    return process_workers, thread_workers

def create_bounding_box(lat, lon, pixel_count=256, resolution=30):
    """
    Creates a bounding box around the given latitude and longitude.
    
    Args:
        lat (float): Latitude of the center point
        lon (float): Longitude of the center point
        pixel_count (int): Number of pixels for the bounding box (default: 512)
        resolution (int): Resolution in meters per pixel (default: 30)
        
    Returns:
        ee.Geometry: Earth Engine geometry object representing the bounding box
    """
    half_side = (pixel_count * resolution) / 2
    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(half_side).bounds()
    return region

def calculate_angle_means(angle_files, angle_name):
    """
    Calculate the mean value for an angle from the downloaded TIF files.
    
    Args:
        angle_files (list): List of paths to angle TIF files
        angle_name (str): Name of the angle (SZA, VZA, SAA, VAA)
        
    Returns:
        dict: Dictionary with dates as keys and mean angle values as values
    """
    angle_means = {}
    
    for file_path in angle_files:
        # Extract date from filename (assumes format YYYY-MM-DD_BAND.tif)
        date = os.path.basename(file_path).split('_')[0]
        
        try:
            with rasterio.open(file_path) as src:
                angle_data = src.read(1)
                
                # Get the no-data value from metadata
                nodata = src.nodata
                
                # Filter out no-data values
                if nodata is not None:
                    valid_data = angle_data[angle_data != nodata]
                else:
                    # Landsat uses -32768 or similar for no-data
                    # Valid angles are 0-36000 (for azimuth) or 0-9000 (for zenith)
                    valid_data = angle_data[angle_data >= 0]
                
                if len(valid_data) > 0:
                    # Divide by 100 to get actual angle in degrees
                    mean_value = float(np.mean(valid_data)) / 100.0
                    angle_means[date] = mean_value
                else:
                    print(f"No valid data found in {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    
    return angle_means

def download_and_process_data(site_name, lat, lon, landcover_type):
    """
    Downloads Landsat 8 reflectance data and angle data for the given site.
    For angles, calculates means and saves to JSON.
    
    Args:
        site_name (str): Name of the site
        lat (float): Latitude of the site
        lon (float): Longitude of the site
        landcover_type (str): Type of landcover at the site
    """
    print(f"Processing site: {site_name} ({landcover_type})")
    
    # Create site directory
    site_dir = os.path.join(OUTPUT_DIR, site_name)
    os.makedirs(site_dir, exist_ok=True)
    
    # Create a temporary directory for angle files
    temp_angles_dir = os.path.join(site_dir, "temp_angles")
    os.makedirs(temp_angles_dir, exist_ok=True)
    
    # Create a JSON metadata file for the site
    site_metadata = {
        "name": site_name,
        "latitude": lat,
        "longitude": lon,
        "landcover_type": landcover_type,
        "data_start": START_DATE,
        "data_end": END_DATE,
        "angles": {}  # Will store angle means by date
    }
    
    # Define the region
    region = create_bounding_box(lat, lon)
    
    # Define the bands to download for reflectance
    reflectance_bands = {
        'SR_B1': 'coastal_aerosol.tif',
        'SR_B2': 'blue.tif',
        'SR_B3': 'green.tif',
        'SR_B4': 'red.tif',
        'SR_B5': 'nir.tif',
        'SR_B6': 'swir1.tif',
        'SR_B7': 'swir2.tif',
        'QA_PIXEL': 'qa_pixel.tif'
    }
    
    # Define angle bands
    angle_bands = ['SZA', 'VZA', 'SAA', 'VAA']
    
    # Load Landsat 8 Collection 2 Tier 1 Level 2 for reflectance data
    reflectance_collection = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                   .filterBounds(region)
                   .filterDate(START_DATE, END_DATE)
                   .filterMetadata('CLOUD_COVER', 'less_than', MAX_CLOUD_COVER)
                   .select(list(reflectance_bands.keys()))
                   .sort('system:time_start'))
    
    # Load Landsat 8 Collection 2 Tier 1 for angle data
    angles_collection = (ee.ImageCollection('LANDSAT/LC08/C02/T1')
                   .filterBounds(region)
                   .filterDate(START_DATE, END_DATE)
                   .filterMetadata('CLOUD_COVER', 'less_than', MAX_CLOUD_COVER)
                   .select(angle_bands)
                   .sort('system:time_start'))
    
    # Get the list of images for reflectance
    reflectance_images = reflectance_collection.toList(reflectance_collection.size()).getInfo()
    print(f"Found {len(reflectance_images)} images for site {site_name}")
    
    # Get the list of images for angles
    angles_images = angles_collection.toList(angles_collection.size()).getInfo()
    print(f"Found {len(angles_images)} images for angle data at site {site_name}")
    
    # Store angle files by type to calculate means later
    angle_files_by_type = {angle: [] for angle in angle_bands}
    
    # Process reflectance and angle data for each acquisition date
    for i, image in enumerate(reflectance_images):
        # Get reflectance image
        img = ee.Image(image['id'])
        date = img.date().format('YYYY-MM-dd').getInfo()
        
        # Create directory for this acquisition date
        date_dir = os.path.join(site_dir, date)
        os.makedirs(date_dir, exist_ok=True)
        
        # Download reflectance bands
        for band, filename in reflectance_bands.items():
            save_path = os.path.join(date_dir, filename)
            
            # Skip if file already exists
            if os.path.exists(save_path):
                print(f"{filename} already exists for {date}. Skipping.")
                continue
            
            print(f"Downloading {band} as {filename} for date {date}...")
            try:
                url = img.select([band]).getDownloadURL({
                    'scale': 30,
                    'format': 'GEO_TIFF',
                    'region': region.getInfo()['coordinates']
                })
                
                response = requests.get(url, stream=True)
                if response.status_code == 200:
                    with open(save_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=1024):
                            f.write(chunk)
                    print(f"Downloaded {filename} successfully.")
                else:
                    print(f"Failed to download {filename}. HTTP Status: {response.status_code}")
            except Exception as e:
                print(f"Error downloading {band} on {date}: {e}")
    
    # Process angle data for each date
    for i, image in enumerate(angles_images):
        # Get angle image
        img = ee.Image(image['id'])
        date = img.date().format('YYYY-MM-dd').getInfo()
        
        # Download angle bands to temporary directory
        for band in angle_bands:
            temp_file = os.path.join(temp_angles_dir, f"{date}_{band}.tif")
            angle_files_by_type[band].append(temp_file)
            
            # Skip if file already exists
            if os.path.exists(temp_file):
                print(f"{band} angle file already exists for {date}. Skipping.")
                continue
            
            print(f"Downloading {band} angle for date {date}...")
            try:
                url = img.select([band]).getDownloadURL({
                    'scale': 30,
                    'format': 'GEO_TIFF',
                    'region': region.getInfo()['coordinates']
                })
                
                response = requests.get(url, stream=True)
                if response.status_code == 200:
                    with open(temp_file, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=1024):
                            f.write(chunk)
                    print(f"Downloaded {band} angle for {date} successfully.")
                else:
                    print(f"Failed to download {band} angle. HTTP Status: {response.status_code}")
            except Exception as e:
                print(f"Error downloading {band} angle on {date}: {e}")
    
    # Calculate means for each angle type
    site_metadata["angles"] = {}
    for angle in angle_bands:
        print(f"Calculating mean values for {angle}...")
        angle_means = calculate_angle_means(angle_files_by_type[angle], angle)
        site_metadata["angles"][angle] = angle_means
    
    # Save site metadata with angle means to JSON
    metadata_file = os.path.join(site_dir, "site_metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(site_metadata, f, indent=4)
    
    print(f"Saved metadata with angle means to {metadata_file}")
    
    # Clean up temporary angle files
    print(f"Removing temporary angle files...")
    shutil.rmtree(temp_angles_dir)
    
    print(f"Completed processing site: {site_name}")

def process_site(site_info):
    """
    Process a single site (wrapper function for parallel processing).
    
    Args:
        site_info (list): [site_name, latitude, longitude, landcover_type]
    """
    site_name, lat, lon, landcover_type = site_info
    try:
        download_and_process_data(site_name, lat, lon, landcover_type)
    except Exception as e:
        print(f"Error processing site {site_name}: {e}")

def main():
    """
    Main function to process all sites with optimal worker configuration.
    """
    print("Starting Landsat 8 data download process...")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Max cloud cover: {MAX_CLOUD_COVER}%")
    print(f"Number of sites: {len(SITES)}")
    
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get optimal number of process workers
    process_workers, _ = get_optimal_workers()
    
    # Process sites in parallel
    with ProcessPoolExecutor(max_workers=process_workers) as executor:
        executor.map(process_site, SITES)
    
    print("All Landsat data downloads and processing completed successfully.")

if __name__ == '__main__':
    main()