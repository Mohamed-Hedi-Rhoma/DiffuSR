# Import your classes
from diffusr.DiffusionModel import DiffusionModel
from diffusr.CosineNoiseScheduler import CosineNoiseScheduler
from diffusr.dataset.dataset import DiffuSR, unstandardize


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage
from torch.optim.lr_scheduler import OneCycleLR
from contextlib import nullcontext
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import random
from torch.cuda.amp import autocast, GradScaler

def load_checkpoint(checkpoint_path, model, optimizer, lr_scheduler, ema=None):
    """Load checkpoint and resume training"""
    print(f"\n{'='*80}")
    print(f"LOADING CHECKPOINT FROM: {checkpoint_path}")
    print(f"{'='*80}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    if ema is not None and 'ema_state_dict' in checkpoint:
        ema.load_state_dict(checkpoint['ema_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['best_val_loss']
    patience_counter = checkpoint.get('patience_counter', 0)
    
    print(f"✓ Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"✓ Resuming from epoch {start_epoch}")
    print(f"✓ Best validation loss so far: {best_val_loss:.6f}")
    print(f"✓ Patience counter: {patience_counter}")
    print(f"{'='*80}\n")
    
    return start_epoch, best_val_loss, patience_counter


def spectral_angle_loss(pred, target):
    """Spectral Angle Mapper loss for satellite imagery"""
    pred_norm = F.normalize(pred, dim=1, eps=1e-8)
    target_norm = F.normalize(target, dim=1, eps=1e-8)
    cos_sim = (pred_norm * target_norm).sum(dim=1)
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    angle = torch.acos(cos_sim)
    return angle.mean()


def train_one_epoch(model, dataloader, optimizer, lr_scheduler, noise_scheduler, device, epoch, ema=None, scaler=None, max_grad_norm=1.0):
    model.train()
    total_noise_loss = 0
    total_x0_loss = 0
    total_sam_loss = 0
    total_combined_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch_idx, batch in enumerate(pbar):
        landsat_clean = batch['landsat_ref'].to(device)
        modis_250 = batch['modis_250_ref'].to(device)
        modis_500 = batch['modis_500_ref'].to(device)
        angles_landsat = batch['landsat_angles'].to(device)
        angles_modis = batch['modis_angles'].to(device)
        
        batch_size = landsat_clean.shape[0]
        t = torch.randint(0, noise_scheduler.timesteps, (batch_size,), device=device)
        noise = torch.randn_like(landsat_clean)
        landsat_noisy = noise_scheduler.add_noise(landsat_clean, noise, t)
        
        predicted_noise = model(landsat_noisy, modis_250, modis_500, angles_modis, angles_landsat, t)
        
        # Loss 1: Noise prediction
        noise_loss = F.mse_loss(predicted_noise, noise)
        
        # Loss 2: X0 reconstruction
        sqrt_alpha_t = noise_scheduler.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t = noise_scheduler.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        pred_x0 = (landsat_noisy - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
        pred_x0 = torch.clamp(pred_x0, -3.0, 3.0)
        x0_loss = F.mse_loss(pred_x0, landsat_clean)
        
        # Loss 3: Spectral angle
        sam_loss = spectral_angle_loss(pred_x0, landsat_clean)
        
        # Combined loss
        combined_loss = noise_loss + 0.3 * x0_loss + 0.1 * sam_loss
        
        optimizer.zero_grad()
        combined_loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        
        optimizer.step()
        lr_scheduler.step()
        
        if ema is not None:
            ema.update()
        
        total_noise_loss += noise_loss.item()
        total_x0_loss += x0_loss.item()
        total_sam_loss += sam_loss.item()
        total_combined_loss += combined_loss.item()
        
        pbar.set_postfix({
            'loss': combined_loss.item(),
            'noise': noise_loss.item(),
            'x0': x0_loss.item(),
            'sam': sam_loss.item(),
            'lr': optimizer.param_groups[0]['lr']
        })
    
    avg_noise_loss = total_noise_loss / len(dataloader)
    avg_x0_loss = total_x0_loss / len(dataloader)
    avg_sam_loss = total_sam_loss / len(dataloader)
    avg_combined_loss = total_combined_loss / len(dataloader)
    
    return avg_combined_loss, avg_noise_loss, avg_x0_loss, avg_sam_loss


@torch.no_grad()
def validate(model, dataloader, noise_scheduler, device, epoch, ema=None):
    """Validate the model"""
    model.eval()
    total_noise_loss = 0
    total_x0_loss = 0
    total_sam_loss = 0
    total_combined_loss = 0
    
    all_pred_x0 = []
    all_gt_x0 = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
    
    context = ema.average_parameters() if ema is not None else nullcontext()
    
    with context:
        for batch in pbar:
            landsat_clean = batch['landsat_ref'].to(device)
            modis_250 = batch['modis_250_ref'].to(device)
            modis_500 = batch['modis_500_ref'].to(device)
            angles_landsat = batch['landsat_angles'].to(device)
            angles_modis = batch['modis_angles'].to(device)
            
            batch_size = landsat_clean.shape[0]
            t = torch.randint(0, noise_scheduler.timesteps, (batch_size,), device=device)
            noise = torch.randn_like(landsat_clean)
            landsat_noisy = noise_scheduler.add_noise(landsat_clean, noise, t)
            
            predicted_noise = model(landsat_noisy, modis_250, modis_500, angles_modis, angles_landsat, t)
            
            # Loss 1: Noise prediction
            noise_loss = F.mse_loss(predicted_noise, noise)
            
            # Loss 2: X0 reconstruction
            sqrt_alpha_t = noise_scheduler.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_t = noise_scheduler.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
            pred_x0 = (landsat_noisy - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
            pred_x0 = torch.clamp(pred_x0, -3.0, 3.0)
            x0_loss = F.mse_loss(pred_x0, landsat_clean)
            
            # Loss 3: Spectral angle
            sam_loss = spectral_angle_loss(pred_x0, landsat_clean)
            
            # Combined loss
            combined_loss = noise_loss + 0.3 * x0_loss + 0.1 * sam_loss
            
            total_noise_loss += noise_loss.item()
            total_x0_loss += x0_loss.item()
            total_sam_loss += sam_loss.item()
            total_combined_loss += combined_loss.item()
            
            all_pred_x0.append(pred_x0.cpu())
            all_gt_x0.append(landsat_clean.cpu())
            
            pbar.set_postfix({
                'loss': combined_loss.item(),
                'noise': noise_loss.item(),
                'x0': x0_loss.item(),
                'sam': sam_loss.item()
            })
    
    avg_noise_loss = total_noise_loss / len(dataloader)
    avg_x0_loss = total_x0_loss / len(dataloader)
    avg_sam_loss = total_sam_loss / len(dataloader)
    avg_combined_loss = total_combined_loss / len(dataloader)
    
    # Compute band statistics
    all_pred_x0 = torch.cat(all_pred_x0, dim=0)
    all_gt_x0 = torch.cat(all_gt_x0, dim=0)
    
    print(f"\n{'='*80}")
    print(f"VALIDATION BAND STATISTICS (Epoch {epoch})")
    print(f"{'='*80}")
    
    band_names = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
    
    for band_idx, band_name in enumerate(band_names):
        pred_band = all_pred_x0[:, band_idx, :, :]
        gt_band = all_gt_x0[:, band_idx, :, :]
        
        pred_mean = pred_band.mean().item()
        pred_std = pred_band.std().item()
        pred_min = pred_band.min().item()
        pred_max = pred_band.max().item()
        
        gt_mean = gt_band.mean().item()
        gt_std = gt_band.std().item()
        gt_min = gt_band.min().item()
        gt_max = gt_band.max().item()
        
        mse = F.mse_loss(pred_band, gt_band).item()
        mae = F.l1_loss(pred_band, gt_band).item()
        
        print(f"\n{band_name:6s}:")
        print(f"  Ground Truth  - Mean: {gt_mean:7.4f}, Std: {gt_std:7.4f}, Min: {gt_min:7.4f}, Max: {gt_max:7.4f}")
        print(f"  Predicted     - Mean: {pred_mean:7.4f}, Std: {pred_std:7.4f}, Min: {pred_min:7.4f}, Max: {pred_max:7.4f}")
        print(f"  Difference    - MSE: {mse:7.4f}, MAE: {mae:7.4f}")
    
    print(f"\n{'='*80}\n")
    
    return avg_combined_loss, avg_noise_loss, avg_x0_loss, avg_sam_loss


@torch.no_grad()
def visualize_reconstruction(model, val_batch, scheduler, dataset, device, epoch, save_dir, ema=None):
    """Generate full reconstructions using proper denoising process"""
    model.eval()
    
    print("\n" + "="*80)
    print("STARTING VISUALIZATION")
    print("="*80)
    
    num_samples = min(4, val_batch['landsat_ref'].shape[0])
    
    modis_250 = val_batch['modis_250_ref'][:num_samples].to(device)
    modis_500 = val_batch['modis_500_ref'][:num_samples].to(device)
    angles_modis = val_batch['modis_angles'][:num_samples].to(device)
    angles_landsat = val_batch['landsat_angles'][:num_samples].to(device)
    landsat_gt = val_batch['landsat_ref'][:num_samples].to(device)
    
    context = ema.average_parameters() if ema is not None else nullcontext()
    
    all_results = []
    
    with context:
        for idx in range(num_samples):
            m250 = modis_250[idx:idx+1]
            m500 = modis_500[idx:idx+1]
            ang_m = angles_modis[idx:idx+1]
            ang_l = angles_landsat[idx:idx+1]
            gt = landsat_gt[idx:idx+1]
            
            x_t = torch.randn_like(gt)
            
            for t_val in range(scheduler.timesteps - 1, -1, -1):
                t = torch.tensor([t_val], device=device)
                predicted_noise = model(x_t, m250, m500, ang_m, ang_l, t)
                x_t = scheduler.remove_noise(x_t, predicted_noise, t)
                
                if torch.isnan(x_t).any():
                    print(f"WARNING: NaN at t={t_val}")
                    break
            
            all_results.append({'ground_truth': gt[0].cpu(), 'reconstructed': x_t[0].cpu()})
    
    # Visualization code
    band_combinations = [
        {'name': 'RGB (True Color)', 'bands': [2, 1, 0], 'labels': ['Red', 'Green', 'Blue']},
        {'name': 'False Color NIR', 'bands': [3, 2, 1], 'labels': ['NIR', 'Red', 'Green']},
        {'name': 'SWIR Composite', 'bands': [5, 4, 2], 'labels': ['SWIR2', 'SWIR1', 'Red']}
    ]
    
    for combo in band_combinations:
        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
        
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for idx, result in enumerate(all_results):
            gt_denorm = unstandardize(result['ground_truth'], dataset.landsat_mean, dataset.landsat_std, dim=0)
            recon_denorm = unstandardize(result['reconstructed'], dataset.landsat_mean, dataset.landsat_std, dim=0)
            
            composite_gt = torch.stack([gt_denorm[combo['bands'][0]], gt_denorm[combo['bands'][1]], gt_denorm[combo['bands'][2]]], dim=-1)
            composite_gt = torch.clamp(composite_gt * 3, 0, 1)
            
            composite_recon = torch.stack([recon_denorm[combo['bands'][0]], recon_denorm[combo['bands'][1]], recon_denorm[combo['bands'][2]]], dim=-1)
            composite_recon = torch.clamp(composite_recon * 3, 0, 1)
            
            diff = torch.abs(composite_gt - composite_recon)
            
            axes[idx, 0].imshow(composite_gt.numpy())
            axes[idx, 0].set_title(f'Sample {idx+1}: Ground Truth')
            axes[idx, 0].axis('off')
            
            axes[idx, 1].imshow(composite_recon.numpy())
            axes[idx, 1].set_title(f'Reconstructed')
            axes[idx, 1].axis('off')
            
            axes[idx, 2].imshow(diff.numpy())
            axes[idx, 2].set_title(f'Absolute Difference')
            axes[idx, 2].axis('off')
        
        plt.suptitle(f'Epoch {epoch} - {combo["name"]}', fontsize=16, y=0.995)
        plt.tight_layout()
        
        os.makedirs(save_dir, exist_ok=True)
        safe_name = combo['name'].replace(' ', '_').replace('(', '').replace(')', '').lower()
        filename = f'reconstruction_epoch_{epoch:03d}_{safe_name}.png'
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"✓ Saved visualizations for epoch {epoch}")
    print("="*80 + "\n")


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
    patience=10,
    start_epoch=1,
    best_val_loss=float('inf'),
    patience_counter=0,
    ema=None,
    scaler=None,
    num_vis_samples=6
):
    """Main training loop"""
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"SAVE DIRECTORY: {save_dir}")
    print(f"VISUALIZATION DIRECTORY: {vis_dir}")
    print(f"{'='*80}\n")
    
    val_iter = iter(val_loader)
    batch_size = val_loader.batch_size
    num_batches_needed = (num_vis_samples + batch_size - 1) // batch_size
    
    collected_batches = []
    for _ in range(num_batches_needed):
        try:
            collected_batches.append(next(val_iter))
        except StopIteration:
            break
    
    fixed_val_batch = {
        'landsat_ref': torch.cat([b['landsat_ref'] for b in collected_batches], dim=0)[:num_vis_samples],
        'modis_250_ref': torch.cat([b['modis_250_ref'] for b in collected_batches], dim=0)[:num_vis_samples],
        'modis_500_ref': torch.cat([b['modis_500_ref'] for b in collected_batches], dim=0)[:num_vis_samples],
        'landsat_angles': torch.cat([b['landsat_angles'] for b in collected_batches], dim=0)[:num_vis_samples],
        'modis_angles': torch.cat([b['modis_angles'] for b in collected_batches], dim=0)[:num_vis_samples],
    }
    
    print(f"✓ Prepared {fixed_val_batch['landsat_ref'].shape[0]} samples for visualization\n")
    
    for epoch in range(start_epoch, num_epochs + 1):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*80}")
        
        train_loss, train_noise, train_x0, train_sam = train_one_epoch(model, train_loader, optimizer, lr_scheduler, noise_scheduler, device, epoch, ema, scaler)
        print(f"\nTrain Losses:")
        print(f"  Combined: {train_loss:.6f}")
        print(f"  Noise:    {train_noise:.6f}")
        print(f"  X0:       {train_x0:.6f}")
        print(f"  SAM:      {train_sam:.6f}")
        
        val_loss, val_noise, val_x0, val_sam = validate(model, val_loader, noise_scheduler, device, epoch, ema)
        print(f"\nValidation Losses:")
        print(f"  Combined: {val_loss:.6f}")
        print(f"  Noise:    {val_noise:.6f}")
        print(f"  X0:       {val_x0:.6f}")
        print(f"  SAM:      {val_sam:.6f}")
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nLearning Rate: {current_lr:.6e}")
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': lr_scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'patience_counter': patience_counter,
            'ema_state_dict': ema.state_dict() if ema is not None else None
        }
        
        latest_path = os.path.join(save_dir, 'latest_checkpoint.pth')
        torch.save(checkpoint, latest_path)
        print(f"\n✓ Saved checkpoint: {latest_path}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint['best_val_loss'] = best_val_loss
            checkpoint['patience_counter'] = patience_counter
            
            best_path = os.path.join(save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"✓ NEW BEST MODEL! Saved to: {best_path} (val_loss: {val_loss:.6f})")
            
            print("\n🎨 Generating visualizations...")
            visualize_reconstruction(model, fixed_val_batch, noise_scheduler, train_dataset, device, epoch, vis_dir, ema)
        else:
            patience_counter += 1
            print(f"\nNo improvement for {patience_counter}/{patience} epochs")
        
        if patience_counter >= patience:
            print(f"\n{'='*80}")
            print(f"Early stopping triggered at epoch {epoch}")
            print(f"Best val loss: {best_val_loss:.6f}")
            print(f"{'='*80}")
            break
    
    print("\n" + "="*80)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved in: {save_dir}")
    print(f"Visualizations saved in: {vis_dir}")
    print("="*80)


if __name__ == "__main__":
    seed = 50
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Random seed: {seed}")
    
    path_landsat = ""
    path_modis = ""
    
    save_dir = ''
    vis_dir = ''
    
    print("\nCreating datasets...")
    train_dataset = DiffuSR(path_landsat=path_landsat, path_modis=path_modis, split="train", train_ratio=0.8, val_ratio=0.1, seed=seed)
    val_dataset = DiffuSR(path_landsat=path_landsat, path_modis=path_modis, split="val", train_ratio=0.8, val_ratio=0.1, seed=seed)
    
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=4, pin_memory=True)
    scaler = GradScaler()
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    print("\nCreating model...")
    model = DiffusionModel(n_layers=8, n_heads=8, dropout=0.1).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
    print("✓ Created EMA with decay=0.9999")
    
    noise_scheduler = CosineNoiseScheduler(timesteps=1000).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    
    num_epochs = 100
    
    accumulation_steps = 8
    effective_batches_per_epoch = len(train_loader) // accumulation_steps
    total_steps = num_epochs * len(train_loader)
    lr_scheduler = OneCycleLR(
        optimizer,
        max_lr=1e-4,
        total_steps=total_steps,
        pct_start=0.05,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1000.0
    )
    print(f"✓ Created OneCycleLR with {total_steps} total steps")
    
    start_epoch = 1
    best_val_loss = float('inf')
    patience_counter = 0
    
    checkpoint_path = os.path.join(save_dir, 'latest_checkpoint.pth')
    
    if os.path.exists(checkpoint_path):
        print(f"\n{'='*80}")
        print(f"🔄 FOUND EXISTING CHECKPOINT!")
        print(f"{'='*80}")
        
        try:
            start_epoch, best_val_loss, patience_counter = load_checkpoint(checkpoint_path, model, optimizer, lr_scheduler, ema)
            print("✅ Successfully resumed training from checkpoint")
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
            print("Starting training from scratch...")
            start_epoch = 1
            best_val_loss = float('inf')
            patience_counter = 0
    else:
        print(f"\nNo existing checkpoint found")
        print("Starting training from scratch...")
    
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
        num_epochs=num_epochs,
        save_dir=save_dir,
        vis_dir=vis_dir,
        patience=25,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
        patience_counter=patience_counter,
        ema=ema,
        scaler=scaler,
        num_vis_samples=6 
    )