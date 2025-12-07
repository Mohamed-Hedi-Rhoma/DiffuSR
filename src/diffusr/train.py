import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Import your classes
from diffusr.DiffusionModel import DiffusionModel
from diffusr.CosineNoiseScheduler import CosineNoiseScheduler
from diffusr.dataset.dataset import DiffuSR, unstandardize


def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch_idx, batch in enumerate(pbar):
        # Move to device
        landsat_clean = batch['landsat_ref'].to(device)
        modis_250 = batch['modis_250_ref'].to(device)
        modis_500 = batch['modis_500_ref'].to(device)
        angles_landsat = batch['landsat_angles'].to(device)
        angles_modis = batch['modis_angles'].to(device)
        
        batch_size = landsat_clean.shape[0]
        
        # Sample random timesteps for each image in batch
        t = torch.randint(0, scheduler.timesteps, (batch_size,), device=device)
        
        # Sample noise
        noise = torch.randn_like(landsat_clean)
        
        # Add noise to clean Landsat
        landsat_noisy = scheduler.add_noise(landsat_clean, noise, t)
        
        # Forward pass
        predicted_noise = model(
            landsat_noisy,
            modis_250,
            modis_500,
            angles_modis,
            angles_landsat,
            t
        )
        
        # Compute loss
        loss = F.mse_loss(predicted_noise, noise)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Track loss
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


@torch.no_grad()
def validate(model, dataloader, scheduler, device, epoch):
    """Validate the model"""
    model.eval()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
    
    for batch in pbar:
        # Move to device
        landsat_clean = batch['landsat_ref'].to(device)
        modis_250 = batch['modis_250_ref'].to(device)
        modis_500 = batch['modis_500_ref'].to(device)
        angles_landsat = batch['landsat_angles'].to(device)
        angles_modis = batch['modis_angles'].to(device)
        
        batch_size = landsat_clean.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, scheduler.timesteps, (batch_size,), device=device)
        
        # Sample noise
        noise = torch.randn_like(landsat_clean)
        
        # Add noise
        landsat_noisy = scheduler.add_noise(landsat_clean, noise, t)
        
        # Forward pass
        predicted_noise = model(
            landsat_noisy,
            modis_250,
            modis_500,
            angles_modis,
            angles_landsat,
            t
        )
        
        # Compute loss
        loss = F.mse_loss(predicted_noise, noise)
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


@torch.no_grad()
def visualize_reconstruction(model, val_batch, scheduler, dataset, device, epoch, save_dir):
    """
    Generate a full reconstruction using the denoising process
    """
    model.eval()
    
    # Take first sample from batch
    modis_250 = val_batch['modis_250_ref'][:1].to(device)
    modis_500 = val_batch['modis_500_ref'][:1].to(device)
    angles_modis = val_batch['modis_angles'][:1].to(device)
    angles_landsat = val_batch['landsat_angles'][:1].to(device)
    landsat_gt = val_batch['landsat_ref'][:1].to(device)
    
    # Start from pure noise
    x_t = torch.randn_like(landsat_gt)
    
    # Denoise step by step (skip some steps for speed)
    timesteps = list(range(scheduler.timesteps - 1, -1, -20))  # Every 20 steps
    
    for t_val in timesteps:
        t = torch.tensor([t_val], device=device)
        
        # Predict noise
        predicted_noise = model(
            x_t,
            modis_250,
            modis_500,
            angles_modis,
            angles_landsat,
            t
        )
        
        # Remove noise
        x_t = scheduler.remove_noise(x_t, predicted_noise, t)
    
    # Final result
    reconstructed = x_t
    
    # Denormalize for visualization
    landsat_gt_denorm = unstandardize(
        landsat_gt[0].cpu(),
        dataset.landsat_mean,
        dataset.landsat_std,
        dim=0
    )
    
    reconstructed_denorm = unstandardize(
        reconstructed[0].cpu(),
        dataset.landsat_mean,
        dataset.landsat_std,
        dim=0
    )
    
    # Create visualization (RGB bands: 2, 1, 0 = Red, Green, Blue)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Ground truth
    rgb_gt = torch.stack([landsat_gt_denorm[2], landsat_gt_denorm[1], landsat_gt_denorm[0]], dim=-1)
    rgb_gt = torch.clamp(rgb_gt * 3, 0, 1)  # Scale for visualization
    axes[0].imshow(rgb_gt.numpy())
    axes[0].set_title('Ground Truth Landsat')
    axes[0].axis('off')
    
    # Reconstructed
    rgb_recon = torch.stack([reconstructed_denorm[2], reconstructed_denorm[1], reconstructed_denorm[0]], dim=-1)
    rgb_recon = torch.clamp(rgb_recon * 3, 0, 1)
    axes[1].imshow(rgb_recon.numpy())
    axes[1].set_title('Reconstructed Landsat')
    axes[1].axis('off')
    
    # Difference
    diff = torch.abs(rgb_gt - rgb_recon)
    axes[2].imshow(diff.numpy())
    axes[2].set_title('Absolute Difference')
    axes[2].axis('off')
    
    plt.suptitle(f'Epoch {epoch}')
    plt.tight_layout()
    
    # Save
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'reconstruction_epoch_{epoch:03d}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved visualization for epoch {epoch}")


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    lr_scheduler,
    noise_scheduler,
    train_dataset,
    device,
    num_epochs=100,
    save_dir='checkpoints',
    vis_dir='visualizations',
    patience=10
):
    """Main training loop"""
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Get a fixed validation batch for visualization
    val_iter = iter(val_loader)
    fixed_val_batch = next(val_iter)
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, noise_scheduler, device, epoch)
        print(f"Train Loss: {train_loss:.6f}")
        
        # Validate
        val_loss = validate(model, val_loader, noise_scheduler, device, epoch)
        print(f"Val Loss: {val_loss:.6f}")
        
        # Learning rate scheduler step
        lr_scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning Rate: {current_lr:.6e}")
        
        # Visualize every 5 epochs
        if epoch % 5 == 0:
            visualize_reconstruction(
                model, fixed_val_batch, noise_scheduler, 
                train_dataset, device, epoch, vis_dir
            )
        
        # Save ONLY if validation improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': lr_scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }
            
            torch.save(checkpoint, os.path.join(save_dir, 'best_model.pth'))
            print(f"✓ Saved best model (val_loss: {val_loss:.6f})")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter}/{patience} epochs")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n{'='*50}")
            print(f"Early stopping triggered at epoch {epoch}")
            print(f"Best val loss: {best_val_loss:.6f}")
            print(f"{'='*50}")
            break
    
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("="*50)



if __name__ == "__main__":
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Paths
    path_landsat = "/home/mrhouma/Documents/DiffuSR/landsat_data"
    path_modis = "/home/mrhouma/Documents/DiffuSR/modis_data"
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = DiffuSR(
        path_landsat=path_landsat,
        path_modis=path_modis,
        split="train",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    )
    
    val_dataset = DiffuSR(
        path_landsat=path_landsat,
        path_modis=path_modis,
        split="val",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create model
    print("\nCreating model...")
    model = DiffusionModel(
        n_layers=6,
        n_heads=8,
        dropout=0.1
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Create noise scheduler
    noise_scheduler = CosineNoiseScheduler(timesteps=1000).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.01
    )
    
    # Learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
    )
    
    # Train
    print("\nStarting training...")
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        noise_scheduler=noise_scheduler,
        train_dataset=train_dataset,
        device=device,
        num_epochs=100,
        save_dir='checkpoints',
        vis_dir='visualizations',
        patience=10
    )