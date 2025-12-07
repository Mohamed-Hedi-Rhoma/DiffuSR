# DiffuSR: MODIS to Landsat Super-Resolution

## Project Goal
Generate high-resolution Landsat 8 imagery (30m resolution) from low-resolution MODIS satellite data (250m/500m resolution) using a diffusion model.

## Model Architecture

### Inputs
- **MODIS 250m**: [B, 2, 32, 32] - Red, NIR bands
- **MODIS 500m**: [B, 4, 16, 16] - Blue, Green, SWIR1, SWIR2 bands
- **Noisy Landsat**: [B, 6, 256, 256] - Landsat image with added noise at timestep t
- **Viewing Angles**: [B, 4] - Solar and viewing angles for both MODIS and Landsat
- **Timestep**: [B] - Current diffusion timestep

### Architecture Flow
1. **Landsat Encoder**: Converts noisy Landsat into patch tokens [B, 1024, 512]
2. **MODIS Encoder**: Processes both resolutions into tokens [B, 1280, 512]
3. **Angle Encoder**: Encodes viewing angles into tokens [B, 2, 512]
4. **Time Embedding**: Converts timestep into embedding [B, 512]
5. **Transformer Blocks (×6)**: Self-attention + Cross-attention with MODIS context
6. **Decoder**: Progressive PixelShuffle upsampling to reconstruct [B, 6, 256, 256]

### Output
- **Predicted Noise**: [B, 6, 256, 256] - The noise to remove from the noisy Landsat

## Training

### How It Works
The model learns to predict and remove noise from Landsat images, conditioned on MODIS observations. During training:
1. Take clean Landsat image
2. Add random noise at random timestep
3. Model predicts the added noise
4. Compare predicted noise with actual noise (MSE loss)

### Training Settings
- **Optimizer**: AdamW (lr=1e-4)
- **Loss**: MSE between predicted and actual noise
- **Batch Size**: 4
- **Epochs**: 100 with early stopping
- **Scheduler**: ReduceLROnPlateau

### Usage
```bash
python train.py
```
## Installation
First, install pixi package manager:
```bash
curl -fsSL https://pixi.sh/install.sh | bash 
# Install project dependencies
pixi install
```

## Outputs
- **Checkpoints**: `checkpoints/best_model.pth` (saved when validation improves)
- **Visualizations**: `visualizations/reconstruction_epoch_XXX.png` (every 5 epochs)