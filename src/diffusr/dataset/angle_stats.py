import os 
import json
import torch
import numpy as np

# MODIS angles
path_data_modis = "/home/mrhouma/Documents/DiffuSR/modis_data"
angles_modis = []
problematic_paths_modis = []

for subdir in os.listdir(path_data_modis):
    subdir_path = os.path.join(path_data_modis, subdir)
    if os.path.isdir(subdir_path):
        site_name = os.path.basename(subdir_path)
        json_file_path = os.path.join(subdir_path, "site_metadata.json")
        
        if not os.path.exists(json_file_path):
            continue
            
        with open(json_file_path, 'r') as f:
            metadata = json.load(f)
        
        # MODIS stores angles in metadata["angles"]
        for date in metadata["angles"]["SZA"].keys():
            try:
                sza = metadata["angles"]["SZA"][date] 
                vza = metadata["angles"]["VZA"][date]
                saa = metadata["angles"]["SAA"][date]
                vaa = metadata["angles"]["VAA"][date]
                
                # Convert to radians and apply cos
                sza_cos = np.cos(np.radians(sza))
                vza_cos = np.cos(np.radians(vza))
                saa_cos = np.cos(np.radians(saa))
                vaa_cos = np.cos(np.radians(vaa))
                
                angles_modis.append(torch.tensor([sza_cos, vza_cos, saa_cos, vaa_cos]))
                        
            except KeyError as e:
                problematic_paths_modis.append({
                    'path': json_file_path,
                    'date': date,
                    'issue': f'Missing key: {str(e)}'
                })


# Landsat angles
path_data_landsat = "/home/mrhouma/Documents/DiffuSR/landsat_data"
angles_landsat = []
problematic_paths_landsat = []

for subdir in os.listdir(path_data_landsat):
    subdir_path = os.path.join(path_data_landsat, subdir)
    if os.path.isdir(subdir_path):
        site_name = os.path.basename(subdir_path)
        json_file_path = os.path.join(subdir_path, "site_metadata.json")
        
        if not os.path.exists(json_file_path):
            continue
            
        with open(json_file_path, 'r') as f:
            metadata = json.load(f)
        
        for date in metadata["angles"]["SZA"].keys():
            try:
                sza = metadata["angles"]["SZA"][date] 
                vza = metadata["angles"]["VZA"][date]
                saa = metadata["angles"]["SAA"][date]
                vaa = metadata["angles"]["VAA"][date]
                
                # Convert to radians and apply cos
                sza_cos = np.cos(np.radians(sza))
                vza_cos = np.cos(np.radians(vza))
                saa_cos = np.cos(np.radians(saa))
                vaa_cos = np.cos(np.radians(vaa))
                
                angles_landsat.append(torch.tensor([sza_cos, vza_cos, saa_cos, vaa_cos]))
                        
            except KeyError as e:
                problematic_paths_landsat.append({
                    'path': json_file_path,
                    'date': date,
                    'issue': f'Missing key: {str(e)}'
                })


# MODIS statistics
if len(angles_modis) > 0:
    angles_tensor_modis = torch.stack(angles_modis, dim=0)
    print("="*80)
    print("MODIS STATISTICS")
    print("="*80)
    print("Number of observations:", angles_tensor_modis.shape[0])

    mean_modis = angles_tensor_modis.mean(dim=0)
    std_modis = angles_tensor_modis.std(dim=0)

    print("\nMean of cosines:", mean_modis)
    print("Std of cosines:", std_modis)
else:
    print("\nNo valid MODIS angles found!")


# Landsat statistics
if len(angles_landsat) > 0:
    angles_tensor_landsat = torch.stack(angles_landsat, dim=0)
    print("\n" + "="*80)
    print("LANDSAT STATISTICS")
    print("="*80)
    print("Number of observations:", angles_tensor_landsat.shape[0])

    mean_landsat = angles_tensor_landsat.mean(dim=0)
    std_landsat = angles_tensor_landsat.std(dim=0)

    print("\nMean of cosines:", mean_landsat)
    print("Std of cosines:", std_landsat)
else:
    print("\nNo valid Landsat angles found!")


# Print problematic paths
if problematic_paths_modis:
    print("\n" + "="*80)
    print("PROBLEMATIC MODIS PATHS:")
    print("="*80)
    print(f"Total: {len(problematic_paths_modis)}")
    for item in problematic_paths_modis[:5]:
        print(f"Path: {item['path']}, Date: {item['date']}, Issue: {item['issue']}")

if problematic_paths_landsat:
    print("\n" + "="*80)
    print("PROBLEMATIC LANDSAT PATHS:")
    print("="*80)
    print(f"Total: {len(problematic_paths_landsat)}")
    for item in problematic_paths_landsat[:5]:
        print(f"Path: {item['path']}, Date: {item['date']}, Issue: {item['issue']}")


# Comparison table
if len(angles_modis) > 0 and len(angles_landsat) > 0:
    print("\n" + "="*80)
    print("COMPARISON: Mean ± Std of COSINE values")
    print("="*80)
    print(f"{'Angle':<12} | {'MODIS':<25} | {'Landsat':<25}")
    print("-"*80)
    angle_names = ['SZA_cos', 'VZA_cos', 'SAA_cos', 'VAA_cos']
    for i, name in enumerate(angle_names):
        modis_str = f"{mean_modis[i]:6.4f} ± {std_modis[i]:.4f}"
        landsat_str = f"{mean_landsat[i]:6.4f} ± {std_landsat[i]:.4f}"
        print(f"{name:<12} | {modis_str:<25} | {landsat_str:<25}")


# Save normalization parameters
print("\n" + "="*80)
print("SAVING NORMALIZATION PARAMETERS")
print("="*80)

normalization_params = {
    'modis': {
        'mean': mean_modis.tolist(),
        'std': std_modis.tolist()
    },
    'landsat': {
        'mean': mean_landsat.tolist(),
        'std': std_landsat.tolist()
    },
    'angle_names': angle_names,
    'note': 'Statistics computed on cosine-transformed angles'
}

output_file = '/home/mrhouma/Documents/DiffuSR/angle_normalization_params.json'
with open(output_file, 'w') as f:
    json.dump(normalization_params, f, indent=2)

print(f"Saved to: {output_file}")