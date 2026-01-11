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


def verify_dataset_consistency(dataset, split_name, save_dir, seed):
    """
    Verify that the dataset is consistent across runs by saving and checking sample pairs
    """
    split_info_path = os.path.join(save_dir, f'dataset_split_{split_name}.pth')
    
    current_info = {
        'split': split_name,
        'size': len(dataset),
        'seed': seed,
        'first_10_pairs': dataset.pairs[:10] if len(dataset) >= 10 else dataset.pairs,
        'last_10_pairs': dataset.pairs[-10:] if len(dataset) >= 10 else dataset.pairs,
    }
    
    if os.path.exists(split_info_path):
        # Load and verify
        saved_info = torch.load(split_info_path, weights_only=False)
        
        print(f"\n{'='*80}")
        print(f"VERIFYING {split_name.upper()} DATASET CONSISTENCY")
        print(f"{'='*80}")
        
        if saved_info['size'] != current_info['size']:
            print(f"❌ ERROR: Dataset size mismatch!")
            print(f"   Saved: {saved_info['size']}, Current: {current_info['size']}")
            print(f"   This indicates the data has changed between runs!")
            raise ValueError(f"{split_name} dataset size changed from {saved_info['size']} to {current_info['size']}")
        
        if saved_info['first_10_pairs'] != current_info['first_10_pairs']:
            print(f"❌ ERROR: First samples don't match!")
            print(f"   Saved: {saved_info['first_10_pairs'][:3]}")
            print(f"   Current: {current_info['first_10_pairs'][:3]}")
            raise ValueError(f"{split_name} dataset order has changed!")
        
        if saved_info['last_10_pairs'] != current_info['last_10_pairs']:
            print(f"❌ ERROR: Last samples don't match!")
            raise ValueError(f"{split_name} dataset order has changed!")
        
        print(f"✅ {split_name.upper()} dataset is CONSISTENT")
        print(f"   Size: {current_info['size']}")
        print(f"   First pair: {current_info['first_10_pairs'][0]}")
        print(f"   Last pair: {current_info['last_10_pairs'][-1]}")
        print(f"{'='*80}\n")
    else:
        # First run - save the info
        torch.save(current_info, split_info_path)
        print(f"\n{'='*80}")
        print(f"SAVED {split_name.upper()} DATASET INFO (First Run)")
        print(f"{'='*80}")
        print(f"✓ Size: {current_info['size']}")
        print(f"✓ First pair: {current_info['first_10_pairs'][0]}")
        print(f"✓ Last pair: {current_info['last_10_pairs'][-1]}")
        print(f"✓ Saved to: {split_info_path}")
        print(f"✓ Future runs will verify against this")
        print(f"{'='*80}\n")


def sample_timesteps_biased_high(batch_size, device='cuda', high_bias=0.7, max_t=999):
    """
    Sample timesteps with bias toward high values for better MODIS context reliance
    """
    high_count = int(batch_size * high_bias)
    low_count = batch_size - high_count
    
    t_high = torch.randint(600, max_t + 1, (high_count,), device=device)
    t_low = torch.randint(0, 600, (low_count,), device=device)
    
    t = torch.cat([t_high, t_low])
    t = t[torch.randperm(batch_size, device=device)]
    
    return t


def create_fixed_noise_and_timesteps(dataloader, device, seed, high_bias=0.7, max_t=999):
    """
    Create fixed noise and timesteps for validation/visualization
    This ensures reproducible validation metrics across epochs
    """
    print(f"\n{'='*80}")
    print(f"CREATING FIXED NOISE AND TIMESTEPS (seed={seed})")
    print(f"{'='*80}")
    
    # Set seed for reproducible noise generation
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    
    fixed_data = {}
    total_samples = 0
    batch_sizes = []
    
    for batch_idx, batch in enumerate(dataloader):
        landsat_clean = batch['landsat_ref']
        batch_size = landsat_clean.shape[0]
        batch_sizes.append(batch_size)
        
        # Generate fixed noise
        noise = torch.randn_like(landsat_clean)
        
        # Generate fixed timesteps
        t = sample_timesteps_biased_high(batch_size, device='cpu', high_bias=high_bias, max_t=max_t)
        
        fixed_data[batch_idx] = {
            'noise': noise,
            'timesteps': t,
            'batch_size': batch_size
        }
        
        total_samples += batch_size
    
    print(f"✓ Created fixed noise and timesteps for {len(fixed_data)} batches")
    print(f"✓ Total validation samples: {total_samples}")
    print(f"✓ Batch sizes: {batch_sizes[:5]}... (showing first 5)")
    print(f"✓ This ensures consistent validation metrics across epochs")
    print(f"{'='*80}\n")
    
    return fixed_data


def spectral_angle_loss(pred, target):
    """Stable SAM using 1 - cosine similarity"""
    pred_norm = F.normalize(pred, dim=1, eps=1e-8)
    target_norm = F.normalize(target, dim=1, eps=1e-8)
    cos_sim = (pred_norm * target_norm).sum(dim=1)
    loss = (1 - cos_sim).mean()
    return loss


def frequency_loss(pred, target):
    """
    Standard frequency loss from ICCV 2021 paper
    Uses both amplitude AND phase
    """
    # Apply Hann window
    H, W = pred.shape[-2:]
    hann_h = torch.hann_window(H, device=pred.device).view(-1, 1)
    hann_w = torch.hann_window(W, device=pred.device).view(1, -1)
    hann_window = hann_h * hann_w
    
    pred_windowed = pred * hann_window.unsqueeze(0).unsqueeze(0)
    target_windowed = target * hann_window.unsqueeze(0).unsqueeze(0)
    
    # FFT
    pred_fft = torch.fft.rfft2(pred_windowed, dim=(-2, -1))
    target_fft = torch.fft.rfft2(target_windowed, dim=(-2, -1))
    
    # Amplitude loss
    pred_amp = torch.abs(pred_fft)
    target_amp = torch.abs(target_fft)
    amp_loss = F.l1_loss(pred_amp, target_amp)
    
    # Phase loss
    pred_phase = torch.angle(pred_fft)
    target_phase = torch.angle(target_fft)
    phase_diff = pred_phase - target_phase
    phase_diff = torch.atan2(torch.sin(phase_diff), torch.cos(phase_diff))
    phase_loss = torch.abs(phase_diff).mean()
    
    # Combined
    freq_loss = (amp_loss + phase_loss) / 2.0
    freq_loss = freq_loss * 2.0 / (H * W)
    
    return freq_loss


def compute_attention_entropy(attention_weights):
    """
    Compute entropy of attention distribution
    High entropy = uniform attention (bad)
    Low entropy = focused attention (good)
    """
    # attention_weights: [B, n_heads, query_len, key_len]
    
    # Average over batch and heads
    attn = attention_weights.mean(dim=(0, 1))  # [query_len, key_len]
    
    # Compute entropy for each query position
    # H = -sum(p * log(p))
    eps = 1e-10
    entropy = -(attn * torch.log(attn + eps)).sum(dim=-1).mean()
    
    return entropy.item()


def downsample_by_averaging(attn_map, factor=32):
    """
    Average attention in blocks instead of subsampling
    Better preserves attention patterns
    """
    H, W = attn_map.shape[0], attn_map.shape[1]
    new_H = H // factor
    new_W = W // factor
    
    # Crop to make dimensions divisible by factor
    attn_map_cropped = attn_map[:new_H*factor, :new_W*factor]
    
    # Reshape and average
    downsampled = attn_map_cropped.reshape(new_H, factor, new_W, factor).mean(dim=(1, 3))
    
    return downsampled


@torch.no_grad()
def analyze_attention_patterns(model, val_loader, noise_scheduler, device, epoch, save_dir, ema=None):
    """
    Analyze attention patterns to detect uniformity vs selectivity
    IMPROVED: Better statistics and per-layer tracking
    """
    model.eval()
    
    print(f"\n{'='*80}")
    print(f"🔍 ATTENTION ANALYSIS - Epoch {epoch}")
    print(f"{'='*80}")
    
    # Enable attention saving in all transformer blocks
    for block in model.transformer_blocks:
        block.save_attention = True
    
    # Get one batch from validation
    batch = next(iter(val_loader))
    landsat_clean = batch['landsat_ref'].to(device)
    modis_250 = batch['modis_250_ref'].to(device)
    modis_500 = batch['modis_500_ref'].to(device)
    angles_landsat = batch['landsat_angles'].to(device)
    angles_modis = batch['modis_angles'].to(device)
    aux_continuous = batch['aux_continuous'].to(device)
    aux_landcover = batch['aux_landcover'].to(device)
    veg_indices = batch['veg_indices'].to(device)
    
    # Use fixed high timestep for analysis (t=800)
    batch_size = landsat_clean.shape[0]
    t = torch.full((batch_size,), 800, device=device, dtype=torch.long)
    noise = torch.randn_like(landsat_clean)
    landsat_noisy = noise_scheduler.add_noise(landsat_clean, noise, t)
    
    # Forward pass with EMA weights if available
    context = ema.average_parameters() if ema is not None else nullcontext()
    
    with context:
        _ = model(
            landsat_noisy, modis_250, modis_500, angles_modis, angles_landsat, t,
            aux_continuous, aux_landcover, veg_indices
        )
    
    # Analyze cross-attention (Landsat → MODIS + Aux)
    print("\n📊 CROSS-ATTENTION ANALYSIS (Landsat queries MODIS+Aux):")
    print("-" * 80)
    
    cross_attn_data = []
    
    for block_idx, block in enumerate(model.transformer_blocks):
        if block.cross_attn_weights is not None:
            weights = block.cross_attn_weights  # [B, n_heads, 1024, context_len]
            
            # Compute statistics
            entropy = compute_attention_entropy(weights)
            max_attention = weights.max(dim=-1)[0].mean().item()
            min_attention = weights.min(dim=-1)[0].mean().item()
            std_attention = weights.std(dim=-1).mean().item()
            
            # Expected value if uniform
            expected_uniform = 1.0 / weights.shape[-1]  # 1/context_len (3330 with aux)
            
            print(f"\nBlock {block_idx}:")
            print(f"  Entropy:          {entropy:.4f} (lower = more focused)")
            print(f"  Max attention:    {max_attention:.6f}")
            print(f"  Min attention:    {min_attention:.6f}")
            print(f"  Std attention:    {std_attention:.6f}")
            print(f"  Expected uniform: {expected_uniform:.6f}")
            
            # Determine status
            if std_attention < expected_uniform * 0.5:
                status = "⚠️  VERY UNIFORM (ignoring spatial info)"
            elif std_attention < expected_uniform * 2:
                status = "⚠️  MOSTLY UNIFORM (weak spatial selectivity)"
            else:
                status = "✅ SELECTIVE (using spatial patterns)"
            
            print(f"  Status: {status}")
            
            cross_attn_data.append({
                'block': block_idx,
                'entropy': entropy,
                'max': max_attention,
                'std': std_attention,
                'weights': weights.mean(dim=(0, 1)).cpu().numpy()  # [1024, context_len]
            })
    
    # Analyze reverse cross-attention (MODIS+Aux → Landsat)
    print("\n" + "-" * 80)
    print("📊 REVERSE CROSS-ATTENTION ANALYSIS (MODIS+Aux queries Landsat):")
    print("-" * 80)
    
    reverse_attn_data = []
    
    for block_idx, block in enumerate(model.transformer_blocks):
        if block.reverse_attn_weights is not None:
            weights = block.reverse_attn_weights  # [B, n_heads, context_len, 1024]
            
            entropy = compute_attention_entropy(weights)
            max_attention = weights.max(dim=-1)[0].mean().item()
            min_attention = weights.min(dim=-1)[0].mean().item()
            std_attention = weights.std(dim=-1).mean().item()
            expected_uniform = 1.0 / weights.shape[-1]  # 1/1024
            
            print(f"\nBlock {block_idx}:")
            print(f"  Entropy:          {entropy:.4f}")
            print(f"  Max attention:    {max_attention:.6f}")
            print(f"  Min attention:    {min_attention:.6f}")
            print(f"  Std attention:    {std_attention:.6f}")
            print(f"  Expected uniform: {expected_uniform:.6f}")
            
            if std_attention < expected_uniform * 0.5:
                status = "⚠️  VERY UNIFORM"
            elif std_attention < expected_uniform * 2:
                status = "⚠️  MOSTLY UNIFORM"
            else:
                status = "✅ SELECTIVE"
            
            print(f"  Status: {status}")
            
            reverse_attn_data.append({
                'block': block_idx,
                'entropy': entropy,
                'max': max_attention,
                'std': std_attention,
                'weights': weights.mean(dim=(0, 1)).cpu().numpy()  # [context_len, 1024]
            })
    
    # Plot attention heatmaps for first, middle, and last blocks
    print("\n📈 Generating attention visualizations...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Plot cross-attention heatmaps (IMPROVED with averaging)
    if len(cross_attn_data) > 0:
        fig, axes = plt.subplots(1, min(3, len(cross_attn_data)), figsize=(18, 5))
        if len(cross_attn_data) == 1:
            axes = [axes]
        
        # Plot first, middle, and last blocks
        plot_indices = [0, len(cross_attn_data)//2, len(cross_attn_data)-1] if len(cross_attn_data) >= 3 else list(range(len(cross_attn_data)))
        
        for idx, block_idx in enumerate(plot_indices[:min(3, len(cross_attn_data))]):
            data = cross_attn_data[block_idx]
            
            # Downsample attention map using averaging (better than subsampling)
            attn_map = data['weights']  # [1024, context_len]
            attn_downsampled = downsample_by_averaging(attn_map, factor=32)
            
            im = axes[idx].imshow(attn_downsampled, cmap='hot', aspect='auto', interpolation='nearest')
            axes[idx].set_title(
                f'Block {data["block"]}\nEntropy: {data["entropy"]:.2f}, Std: {data["std"]:.4f}',
                fontsize=11, fontweight='bold'
            )
            axes[idx].set_xlabel('Context tokens (MODIS+Aux)', fontsize=10)
            axes[idx].set_ylabel('Landsat patches', fontsize=10)
            plt.colorbar(im, ax=axes[idx])
        
        plt.suptitle(
            f'Cross-Attention Heatmaps (Landsat → MODIS+Aux) - Epoch {epoch}', 
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()
        
        filename = f'attention_cross_epoch_{epoch:03d}.png'
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {filename}")
    
    # Plot reverse attention heatmaps
    if len(reverse_attn_data) > 0:
        fig, axes = plt.subplots(1, min(3, len(reverse_attn_data)), figsize=(18, 5))
        if len(reverse_attn_data) == 1:
            axes = [axes]
        
        plot_indices = [0, len(reverse_attn_data)//2, len(reverse_attn_data)-1] if len(reverse_attn_data) >= 3 else list(range(len(reverse_attn_data)))
        
        for idx, block_idx in enumerate(plot_indices[:min(3, len(reverse_attn_data))]):
            data = reverse_attn_data[block_idx]
            
            attn_map = data['weights']  # [context_len, 1024]
            attn_downsampled = downsample_by_averaging(attn_map, factor=32)
            
            im = axes[idx].imshow(attn_downsampled, cmap='hot', aspect='auto', interpolation='nearest')
            axes[idx].set_title(
                f'Block {data["block"]}\nEntropy: {data["entropy"]:.2f}, Std: {data["std"]:.4f}',
                fontsize=11, fontweight='bold'
            )
            axes[idx].set_xlabel('Landsat patches', fontsize=10)
            axes[idx].set_ylabel('Context tokens (MODIS+Aux)', fontsize=10)
            plt.colorbar(im, ax=axes[idx])
        
        plt.suptitle(
            f'Reverse Attention Heatmaps (MODIS+Aux → Landsat) - Epoch {epoch}', 
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()
        
        filename = f'attention_reverse_epoch_{epoch:03d}.png'
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {filename}")
    
    # Disable attention saving and clear memory
    for block in model.transformer_blocks:
        block.save_attention = False
        block.cross_attn_weights = None
        block.reverse_attn_weights = None
    
    print(f"\n{'='*80}\n")


@torch.no_grad()
def visualize_with_modis_ablation(model, val_batch, scheduler, dataset, device, epoch, save_dir, seed, ema=None):
    """
    Visualization with MODIS ablation test using FIXED noise
    Tests t=800 with 4 conditions, NOW WITH AUXILIARY DATA
    """
    model.eval()
    
    print("\n" + "="*80)
    print("VISUALIZATION WITH MODIS ABLATION TEST (t=800)")
    print(f"Using FIXED NOISE (seed={seed})")
    print("="*80)
    
    num_samples = min(2, val_batch['landsat_ref'].shape[0])
    
    modis_250 = val_batch['modis_250_ref'][:num_samples].to(device)
    modis_500 = val_batch['modis_500_ref'][:num_samples].to(device)
    angles_modis = val_batch['modis_angles'][:num_samples].to(device)
    angles_landsat = val_batch['landsat_angles'][:num_samples].to(device)
    landsat_gt = val_batch['landsat_ref'][:num_samples].to(device)
    
    # Auxiliary data
    aux_continuous = val_batch['aux_continuous'][:num_samples].to(device)
    aux_landcover = val_batch['aux_landcover'][:num_samples].to(device)
    veg_indices = val_batch['veg_indices'][:num_samples].to(device)
    
    context = ema.average_parameters() if ema is not None else nullcontext()
    
    start_t = 800
    
    print(f"Testing timestep: {start_t}")
    print(f"Processing {num_samples} samples")
    print("Testing 4 MODIS conditions:")
    print("  1. Normal: Correct MODIS + Aux")
    print("  2. Shuffled: Wrong MODIS spatial locations")
    print("  3. Mean (zero): No MODIS spatial info")
    print("  4. Extreme: Wrong MODIS values\n")
    
    all_results = {'normal': [], 'shuffled': [], 'mean': [], 'extreme': []}
    modis_importance = []
    
    # Set seed for FIXED noise in visualization
    torch.manual_seed(seed + 999)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed + 999)
    
    with context:
        for idx in range(num_samples):
            m250 = modis_250[idx:idx+1]
            m500 = modis_500[idx:idx+1]
            ang_m = angles_modis[idx:idx+1]
            ang_l = angles_landsat[idx:idx+1]
            gt = landsat_gt[idx:idx+1]
            aux_cont = aux_continuous[idx:idx+1]
            aux_land = aux_landcover[idx:idx+1]
            veg_idx = veg_indices[idx:idx+1]
            
            # Generate FIXED noise for this sample
            fixed_noise = torch.randn_like(gt)
            
            print(f"Sample {idx+1} (t={start_t}, FIXED noise):")
            
            # ===== Condition 1: Normal MODIS + Aux =====
            x_t = fixed_noise.clone()
            for t_val in range(start_t, -1, -1):
                t = torch.tensor([t_val], device=device)
                predicted_noise = model(
                    x_t, m250, m500, ang_m, ang_l, t,
                    aux_cont, aux_land, veg_idx
                )
                x_t = scheduler.remove_noise(x_t, predicted_noise, t)
            mse_normal = F.mse_loss(x_t, gt).item()
            all_results['normal'].append({'image': x_t[0].cpu(), 'mse': mse_normal})
            print(f"  Normal MODIS+Aux:    MSE = {mse_normal:.6f}")
            
            # ===== Condition 2: Shuffled MODIS (spatial importance test) =====
            x_t = fixed_noise.clone()
            B, C250, H250, W250 = m250.shape
            B, C500, H500, W500 = m500.shape
            
            # Set seed for reproducible shuffling
            torch.manual_seed(seed + 1000 + idx)
            if device.type == 'cuda':
                torch.cuda.manual_seed(seed + 1000 + idx)
            
            # Shuffle MODIS 250m
            m250_flat = m250.view(B, C250, -1)
            perm_250 = torch.randperm(m250_flat.size(2), device=device)
            m250_shuffled = m250_flat[:, :, perm_250].view(B, C250, H250, W250)
            
            # Shuffle MODIS 500m
            m500_flat = m500.view(B, C500, -1)
            perm_500 = torch.randperm(m500_flat.size(2), device=device)
            m500_shuffled = m500_flat[:, :, perm_500].view(B, C500, H500, W500)
            
            # Shuffle vegetation indices (derived from MODIS)
            _, C_veg, H_veg, W_veg = veg_idx.shape
            veg_flat = veg_idx.view(B, C_veg, -1)
            perm_veg = torch.randperm(veg_flat.size(2), device=device)
            veg_shuffled = veg_flat[:, :, perm_veg].view(B, C_veg, H_veg, W_veg)
            
            for t_val in range(start_t, -1, -1):
                t = torch.tensor([t_val], device=device)
                predicted_noise = model(
                    x_t, m250_shuffled, m500_shuffled, ang_m, ang_l, t,
                    aux_cont, aux_land, veg_shuffled
                )
                x_t = scheduler.remove_noise(x_t, predicted_noise, t)
            mse_shuffled = F.mse_loss(x_t, gt).item()
            all_results['shuffled'].append({'image': x_t[0].cpu(), 'mse': mse_shuffled})
            print(f"  Shuffled MODIS:      MSE = {mse_shuffled:.6f} ({mse_shuffled/mse_normal:.2f}x worse)")
            
            # ===== Condition 3: Mean MODIS (no spatial info) =====
            x_t = fixed_noise.clone()
            m250_mean = torch.zeros_like(m250)
            m500_mean = torch.zeros_like(m500)
            veg_mean = torch.zeros_like(veg_idx)
            
            for t_val in range(start_t, -1, -1):
                t = torch.tensor([t_val], device=device)
                predicted_noise = model(
                    x_t, m250_mean, m500_mean, ang_m, ang_l, t,
                    aux_cont, aux_land, veg_mean
                )
                x_t = scheduler.remove_noise(x_t, predicted_noise, t)
            mse_mean = F.mse_loss(x_t, gt).item()
            all_results['mean'].append({'image': x_t[0].cpu(), 'mse': mse_mean})
            print(f"  Mean MODIS (zero):   MSE = {mse_mean:.6f} ({mse_mean/mse_normal:.2f}x worse)")
            
            # ===== Condition 4: Extreme MODIS (wrong values) =====
            x_t = fixed_noise.clone()
            m250_extreme = torch.ones_like(m250) * 3.0
            m500_extreme = torch.ones_like(m500) * 3.0
            veg_extreme = torch.ones_like(veg_idx) * 0.9  # High vegetation indices
            
            for t_val in range(start_t, -1, -1):
                t = torch.tensor([t_val], device=device)
                predicted_noise = model(
                    x_t, m250_extreme, m500_extreme, ang_m, ang_l, t,
                    aux_cont, aux_land, veg_extreme
                )
                x_t = scheduler.remove_noise(x_t, predicted_noise, t)
            mse_extreme = F.mse_loss(x_t, gt).item()
            all_results['extreme'].append({'image': x_t[0].cpu(), 'mse': mse_extreme})
            print(f"  Extreme MODIS:       MSE = {mse_extreme:.6f} ({mse_extreme/mse_normal:.2f}x worse)")
            
            modis_importance.append({
                'normal': mse_normal,
                'shuffled': mse_shuffled,
                'mean': mse_mean,
                'extreme': mse_extreme
            })
    
    # Visualization
    print("\nGenerating visualizations...")
    
    band_combinations = [
        {'name': 'RGB', 'bands': [2, 1, 0]},
        {'name': 'False Color NIR', 'bands': [3, 2, 1]}
    ]
    
    os.makedirs(save_dir, exist_ok=True)
    
    for sample_idx in range(num_samples):
        gt = landsat_gt[sample_idx].cpu()
        gt_denorm = unstandardize(gt, dataset.landsat_mean, dataset.landsat_std, dim=0)
        
        for combo in band_combinations:
            fig, axes = plt.subplots(1, 5, figsize=(25, 5))
            
            # Ground truth
            composite_gt = torch.stack([
                gt_denorm[combo['bands'][0]],
                gt_denorm[combo['bands'][1]],
                gt_denorm[combo['bands'][2]]
            ], dim=-1)
            composite_gt = torch.clamp(composite_gt * 3, 0, 1)
            
            axes[0].imshow(composite_gt.numpy())
            axes[0].set_title(f'Ground Truth\n(Landsat)\nt={start_t}', fontsize=12, fontweight='bold')
            axes[0].axis('off')
            
            # Four MODIS conditions
            conditions = ['normal', 'shuffled', 'mean', 'extreme']
            titles = ['Normal MODIS+Aux', 'Shuffled MODIS', 'Mean MODIS', 'Extreme MODIS']
            colors = ['green', 'orange', 'red', 'darkred']
            
            for col_idx, (condition, title, color) in enumerate(zip(conditions, titles, colors)):
                result = all_results[condition][sample_idx]
                img = unstandardize(result['image'], dataset.landsat_mean, dataset.landsat_std, dim=0)
                composite = torch.stack([
                    img[combo['bands'][0]],
                    img[combo['bands'][1]],
                    img[combo['bands'][2]]
                ], dim=-1)
                composite = torch.clamp(composite * 3, 0, 1)
                
                axes[col_idx + 1].imshow(composite.numpy())
                axes[col_idx + 1].set_title(
                    f't={start_t}→0\n{title}\nMSE: {result["mse"]:.4f}', 
                    fontsize=11, 
                    fontweight='bold',
                    color=color
                )
                axes[col_idx + 1].axis('off')
            
            plt.suptitle(
                f'Epoch {epoch} - Sample {sample_idx + 1} - {combo["name"]}\n'
                f'MODIS Ablation Study with Auxiliary Data (DEM, Slope, Aspect, Landcover, VegIndices)',
                fontsize=14,
                fontweight='bold'
            )
            
            plt.tight_layout()
            
            safe_name = combo['name'].replace(' ', '_').lower()
            filename = f'modis_ablation_t{start_t}_epoch_{epoch:03d}_sample_{sample_idx + 1}_{safe_name}.png'
            plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
            plt.close()
    
    # Summary
    print("\n" + "="*80)
    print(f"MODIS IMPORTANCE SUMMARY (t={start_t})")
    print("="*80)
    
    avg_normal = np.mean([r['normal'] for r in modis_importance])
    avg_shuffled = np.mean([r['shuffled'] for r in modis_importance])
    avg_mean = np.mean([r['mean'] for r in modis_importance])
    avg_extreme = np.mean([r['extreme'] for r in modis_importance])
    
    print(f"\nt={start_t}→0:")
    print(f"  Normal MODIS+Aux: MSE = {avg_normal:.6f} (baseline)")
    print(f"  Shuffled MODIS:   MSE = {avg_shuffled:.6f} ({avg_shuffled/avg_normal:.2f}x worse)")
    print(f"  Mean MODIS:       MSE = {avg_mean:.6f} ({avg_mean/avg_normal:.2f}x worse)")
    print(f"  Extreme MODIS:    MSE = {avg_extreme:.6f} ({avg_extreme/avg_normal:.2f}x worse)")
    
    print("\n📊 INTERPRETATION:")
    if avg_shuffled > avg_normal * 1.5:
        print(f"  ✅ STRONG spatial dependency on MODIS!")
    elif avg_shuffled > avg_normal * 1.2:
        print(f"  ⚠️  MODERATE spatial dependency")
    else:
        print(f"  ❌ WEAK spatial dependency")
        
    if avg_extreme > avg_mean * 1.3:
        print(f"  ✅ Model sensitive to MODIS values")
    else:
        print(f"  ⚠️  Model less sensitive to MODIS magnitude")
    
    print("\n✓ Visualizations saved to:", save_dir)
    print("="*80 + "\n")


def train_one_epoch(model, dataloader, optimizer, lr_scheduler, noise_scheduler, device, epoch, ema=None, scaler=None, max_grad_norm=1.0, high_bias=0.7, max_t=999):
    model.train()
    total_noise_loss = 0
    total_x0_loss = 0
    total_sam_loss = 0
    total_freq_loss = 0
    total_combined_loss = 0
    
    timestep_stats = {'high': 0, 'low': 0}
    nan_count = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch_idx, batch in enumerate(pbar):
        # ===== Extract ALL batch data including aux =====
        landsat_clean = batch['landsat_ref'].to(device)
        modis_250 = batch['modis_250_ref'].to(device)
        modis_500 = batch['modis_500_ref'].to(device)
        angles_landsat = batch['landsat_angles'].to(device)
        angles_modis = batch['modis_angles'].to(device)
        
        # Auxiliary data
        aux_continuous = batch['aux_continuous'].to(device)
        aux_landcover = batch['aux_landcover'].to(device)
        veg_indices = batch['veg_indices'].to(device)
        
        batch_size = landsat_clean.shape[0]
        
        # Sample timesteps and noise
        t = sample_timesteps_biased_high(batch_size, device=device, high_bias=high_bias, max_t=max_t)
        
        timestep_stats['high'] += (t >= 600).sum().item()
        timestep_stats['low'] += (t < 600).sum().item()
        
        noise = torch.randn_like(landsat_clean)
        landsat_noisy = noise_scheduler.add_noise(landsat_clean, noise, t)
        
        # Forward pass with aux data
        predicted_noise = model(
            landsat_noisy, 
            modis_250, 
            modis_500, 
            angles_modis, 
            angles_landsat, 
            t,
            aux_continuous,
            aux_landcover,
            veg_indices
        )
        
        # Loss computation
        noise_loss = F.mse_loss(predicted_noise, noise)
        
        sqrt_alpha_t = noise_scheduler.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t = noise_scheduler.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        pred_x0 = (landsat_noisy - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
        x0_loss = F.mse_loss(pred_x0, landsat_clean)
        
        sam_loss = spectral_angle_loss(pred_x0, landsat_clean)
        freq_loss = frequency_loss(pred_x0, landsat_clean)
        
        combined_loss = noise_loss + x0_loss + 0.5*sam_loss + 0.2*freq_loss
        
        if torch.isnan(combined_loss) or torch.isinf(combined_loss):
            nan_count += 1
            print(f"\n⚠️  NaN/Inf detected in batch {batch_idx}!")
            print(f"  Noise: {noise_loss.item()}, X0: {x0_loss.item()}, SAM: {sam_loss.item()}, Freq: {freq_loss.item()}")
            optimizer.zero_grad()
            continue
        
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
        total_freq_loss += freq_loss.item()
        total_combined_loss += combined_loss.item()
        
        pbar.set_postfix({
            'loss': combined_loss.item(),
            'noise': noise_loss.item(),
            'x0': x0_loss.item(),
            'sam': sam_loss.item(),
            'freq': freq_loss.item(),
            'lr': optimizer.param_groups[0]['lr']
        })
    
    avg_noise_loss = total_noise_loss / len(dataloader)
    avg_x0_loss = total_x0_loss / len(dataloader)
    avg_sam_loss = total_sam_loss / len(dataloader)
    avg_freq_loss = total_freq_loss / len(dataloader)
    avg_combined_loss = total_combined_loss / len(dataloader)
    
    total_samples = timestep_stats['high'] + timestep_stats['low']
    high_pct = (timestep_stats['high'] / total_samples) * 100
    low_pct = (timestep_stats['low'] / total_samples) * 100
    
    print(f"\n📊 Timestep Distribution:")
    print(f"  High (600-999): {timestep_stats['high']:5d} samples ({high_pct:.1f}%)")
    print(f"  Low  (0-600):   {timestep_stats['low']:5d} samples ({low_pct:.1f}%)")
    
    if nan_count > 0:
        print(f"\n⚠️  NaN/Inf Warning: {nan_count} batches skipped")
    
    return avg_combined_loss, avg_noise_loss, avg_x0_loss, avg_sam_loss, avg_freq_loss


@torch.no_grad()
def validate(model, dataloader, noise_scheduler, device, epoch, fixed_noise_data, ema=None):
    """
    Validate the model using FIXED noise and timesteps
    """
    model.eval()
    total_noise_loss = 0
    total_x0_loss = 0
    total_sam_loss = 0
    total_freq_loss = 0
    total_combined_loss = 0
    
    all_pred_x0 = []
    all_gt_x0 = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val - FIXED NOISE]")
    
    context = ema.average_parameters() if ema is not None else nullcontext()
    
    with context:
        for batch_idx, batch in enumerate(pbar):
            # Extract ALL batch data including aux
            landsat_clean = batch['landsat_ref'].to(device)
            modis_250 = batch['modis_250_ref'].to(device)
            modis_500 = batch['modis_500_ref'].to(device)
            angles_landsat = batch['landsat_angles'].to(device)
            angles_modis = batch['modis_angles'].to(device)
            
            # Auxiliary data
            aux_continuous = batch['aux_continuous'].to(device)
            aux_landcover = batch['aux_landcover'].to(device)
            veg_indices = batch['veg_indices'].to(device)
            
            actual_batch_size = landsat_clean.shape[0]
            
            if batch_idx not in fixed_noise_data:
                print(f"\n⚠️  Batch {batch_idx} not in fixed_noise_data!")
                continue
            
            # Use fixed noise and timesteps
            noise = fixed_noise_data[batch_idx]['noise'].to(device)
            t = fixed_noise_data[batch_idx]['timesteps'].to(device)
            stored_batch_size = fixed_noise_data[batch_idx]['batch_size']
            
            if actual_batch_size != stored_batch_size:
                print(f"\n⚠️  Warning: Batch size mismatch at batch {batch_idx}")
                min_size = min(actual_batch_size, stored_batch_size)
                
                landsat_clean = landsat_clean[:min_size]
                modis_250 = modis_250[:min_size]
                modis_500 = modis_500[:min_size]
                angles_landsat = angles_landsat[:min_size]
                angles_modis = angles_modis[:min_size]
                aux_continuous = aux_continuous[:min_size]
                aux_landcover = aux_landcover[:min_size]
                veg_indices = veg_indices[:min_size]
                noise = noise[:min_size]
                t = t[:min_size]
            
            landsat_noisy = noise_scheduler.add_noise(landsat_clean, noise, t)
            
            # Forward pass with aux data
            predicted_noise = model(
                landsat_noisy, 
                modis_250, 
                modis_500, 
                angles_modis, 
                angles_landsat, 
                t,
                aux_continuous,
                aux_landcover,
                veg_indices
            )
            
            # Loss computation
            noise_loss = F.mse_loss(predicted_noise, noise)
            
            sqrt_alpha_t = noise_scheduler.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_t = noise_scheduler.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
            pred_x0 = (landsat_noisy - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t
            x0_loss = F.mse_loss(pred_x0, landsat_clean)
            
            sam_loss = spectral_angle_loss(pred_x0, landsat_clean)
            freq_loss = frequency_loss(pred_x0, landsat_clean)
            
            combined_loss = noise_loss + x0_loss + 0.5*sam_loss + 0.2*freq_loss
            
            total_noise_loss += noise_loss.item()
            total_x0_loss += x0_loss.item()
            total_sam_loss += sam_loss.item()
            total_freq_loss += freq_loss.item()
            total_combined_loss += combined_loss.item()
            
            all_pred_x0.append(pred_x0.cpu())
            all_gt_x0.append(landsat_clean.cpu())
            
            pbar.set_postfix({
                'loss': combined_loss.item(),
                'noise': noise_loss.item(),
                'x0': x0_loss.item(),
                'sam': sam_loss.item(),
                'freq': freq_loss.item()
            })
    
    avg_noise_loss = total_noise_loss / len(dataloader)
    avg_x0_loss = total_x0_loss / len(dataloader)
    avg_sam_loss = total_sam_loss / len(dataloader)
    avg_freq_loss = total_freq_loss / len(dataloader)
    avg_combined_loss = total_combined_loss / len(dataloader)
    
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
    
    return avg_combined_loss, avg_noise_loss, avg_x0_loss, avg_sam_loss, avg_freq_loss


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    lr_scheduler,
    noise_scheduler,
    train_dataset,
    device,
    seed,
    num_epochs=100,
    save_dir='checkpoints',
    vis_dir='visualizations',
    patience=10,
    start_epoch=1,
    best_val_loss=float('inf'),
    patience_counter=0,
    ema=None,
    scaler=None,
    num_vis_samples=6,
    high_bias=0.7,
    max_t=999
):
    """Main training loop with auxiliary data support and visualization"""
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*80}")
    print(f"SAVE DIRECTORY: {save_dir}")
    print(f"VISUALIZATION DIRECTORY: {vis_dir}")
    print(f"RANDOM SEED: {seed}")
    print(f"HIGH TIMESTEP BIAS: {high_bias:.1%}")
    print(f"MAX TIMESTEP: {max_t}")
    print(f"NEW: Auxiliary data (DEM, Slope, Aspect, Landcover)")
    print(f"NEW: Vegetation indices (NDVI, EVI, NDWI, SAVI)")
    print(f"NEW: Bi-directional cross-attention + Frequency loss (0.2 weight)")
    print(f"VALIDATION: Using SAVED fixed noise for guaranteed reproducibility")
    print(f"{'='*80}\n")
    
    # Fixed validation noise
    fixed_noise_path = os.path.join(save_dir, 'fixed_val_noise.pth')
    
    print(f"GPU Memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"GPU Memory reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")
    
    if os.path.exists(fixed_noise_path):
        print(f"\n{'='*80}")
        print(f"📂 LOADING EXISTING FIXED VALIDATION NOISE")
        print(f"{'='*80}")
        fixed_val_noise_data = torch.load(fixed_noise_path, weights_only=False)
        print(f"✅ Loaded from: {fixed_noise_path}")
        print(f"✅ Contains {len(fixed_val_noise_data)} batches")
        print(f"{'='*80}\n")
    else:
        print(f"\n{'='*80}")
        print(f"🔧 CREATING NEW FIXED VALIDATION NOISE (First Run)")
        print(f"{'='*80}")
        fixed_val_noise_data = create_fixed_noise_and_timesteps(
            val_loader, device, seed=seed, high_bias=high_bias, max_t=max_t
        )
        torch.save(fixed_val_noise_data, fixed_noise_path)
        print(f"💾 Saved to: {fixed_noise_path}")
        print(f"{'='*80}\n")
    
    # Prepare fixed validation batch for visualization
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
        'aux_continuous': torch.cat([b['aux_continuous'] for b in collected_batches], dim=0)[:num_vis_samples],
        'aux_landcover': torch.cat([b['aux_landcover'] for b in collected_batches], dim=0)[:num_vis_samples],
        'veg_indices': torch.cat([b['veg_indices'] for b in collected_batches], dim=0)[:num_vis_samples],
    }
    
    print(f"✓ Prepared {fixed_val_batch['landsat_ref'].shape[0]} samples for visualization\n")
    
    # Training loop
    for epoch in range(start_epoch, num_epochs + 1):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*80}")
        
        train_loss, train_noise, train_x0, train_sam, train_freq = train_one_epoch(
            model, train_loader, optimizer, lr_scheduler, noise_scheduler, 
            device, epoch, ema, scaler, high_bias=high_bias, max_t=max_t
        )
        print(f"\nTrain Losses:")
        print(f"  Combined: {train_loss:.6f}")
        print(f"  Noise:    {train_noise:.6f}")
        print(f"  X0:       {train_x0:.6f}")
        print(f"  SAM:      {train_sam:.6f}")
        print(f"  Freq:     {train_freq:.6f}")
        
        val_loss, val_noise, val_x0, val_sam, val_freq = validate(
            model, val_loader, noise_scheduler, device, epoch, 
            fixed_val_noise_data, ema
        )
        
        print(f"\nValidation Losses:")
        print(f"  Combined: {val_loss:.6f}")
        print(f"  Noise:    {val_noise:.6f}")
        print(f"  X0:       {val_x0:.6f}")
        print(f"  SAM:      {val_sam:.6f}")
        print(f"  Freq:     {val_freq:.6f}")
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nLearning Rate: {current_lr:.6e}")
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': lr_scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_noise_loss': val_noise,
            'val_x0_loss': val_x0,
            'val_sam_loss': val_sam,
            'val_freq_loss': val_freq,
            'best_val_loss': best_val_loss,
            'patience_counter': patience_counter,
            'ema_state_dict': ema.state_dict() if ema is not None else None,
            'high_bias': high_bias,
            'max_t': max_t,
            'seed': seed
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
            print(f"✓ NEW BEST MODEL! Saved to: {best_path} (Val Loss: {val_loss:.6f})")
            
            # Run attention analysis on new best model
            print("\n🔍 Analyzing attention patterns (new best model)...")
            """analyze_attention_patterns(
                model, val_loader, noise_scheduler, device, epoch, vis_dir, ema
            )"""
            
            print("\n🎨 Generating visualization with MODIS ablation test (FIXED NOISE)...")
            visualize_with_modis_ablation(
                model, fixed_val_batch, noise_scheduler, train_dataset, 
                device, epoch, vis_dir, seed, ema
            )
        else:
            patience_counter += 1
            print(f"\nNo improvement for {patience_counter}/{patience} epochs")
        
        # Also run visualizations at key epochs
        if epoch in [1, 10, 25, 50, 75, 100, 150, 200]:
            print(f"\n🔍 Running attention analysis at epoch {epoch} (milestone)...")
            """analyze_attention_patterns(
                model, val_loader, noise_scheduler, device, epoch, vis_dir, ema
            )"""
            
            print(f"\n🎨 Generating visualization at epoch {epoch} (milestone)...")
            visualize_with_modis_ablation(
                model, fixed_val_batch, noise_scheduler, train_dataset, 
                device, epoch, vis_dir, seed, ema
            )
        
        if patience_counter >= patience:
            print(f"\n{'='*80}")
            print(f"Early stopping triggered at epoch {epoch}")
            print(f"Best validation loss: {best_val_loss:.6f}")
            print(f"{'='*80}")
            break
    
    print("\n" + "="*80)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Checkpoints saved in: {save_dir}")
    print(f"Visualizations saved in: {vis_dir}")
    print("="*80)


if __name__ == "__main__":
    seed = 30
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
    
    path_landsat = "/kaggle/input/landsat-data/landsat_data"
    path_modis = "/kaggle/input/modis-data/modis_data"
    path_aux = "/kaggle/input/auxiliary-data/auxiliary_data"
    
    save_dir = '/kaggle/working/checkpoints_with_aux_seed30'
    vis_dir = '/kaggle/working/visualizations_with_aux_seed30'
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    HIGH_BIAS = 0.7
    MAX_TIMESTEP = 999
    
    print("\nCreating datasets with auxiliary data...")
    train_dataset = DiffuSR(
        path_landsat=path_landsat, 
        path_modis=path_modis, 
        path_aux=path_aux,
        split="train", 
        train_ratio=0.9, 
        val_ratio=0.08, 
        seed=seed
    )
    val_dataset = DiffuSR(
        path_landsat=path_landsat, 
        path_modis=path_modis, 
        path_aux=path_aux,
        split="val", 
        train_ratio=0.9, 
        val_ratio=0.08, 
        seed=seed
    )
    
    verify_dataset_consistency(train_dataset, 'train', save_dir, seed)
    verify_dataset_consistency(val_dataset, 'val', save_dir, seed)
    
    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=10, shuffle=False, num_workers=4, pin_memory=True)
    torch.cuda.empty_cache()
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    print("\nCreating model with auxiliary data support...")
    model = DiffusionModel(
        n_layers=8, 
        n_heads=8, 
        dropout=0.1,
        use_aux=True
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
    print("✓ Created EMA with decay=0.9999")
    
    noise_scheduler = CosineNoiseScheduler(timesteps=1000).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    
    num_epochs = 300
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
    
    print("\n🆕 NEW FEATURES:")
    print(f"  ✅ Auxiliary data: DEM, Slope, Aspect, Landcover")
    print(f"  ✅ Vegetation indices: NDVI, EVI, NDWI, SAVI")
    print(f"  ✅ Multi-scale injection (encoder + decoder)")
    print(f"  ✅ Bi-directional cross-attention (MODIS ↔ Landsat)")
    print(f"  ✅ Frequency loss (weight 0.2) for high-freq details")
    print(f"  ✅ Context size: [B, 3330, 512] (vs original 1282)")
    print(f"  ✅ IMPROVED attention analysis with averaging downsampling")
    print(f"  ✅ MODIS ablation study with auxiliary data")
    
    start_epoch = 1
    best_val_loss = float('inf')
    patience_counter = 0
    
    checkpoint_path = os.path.join(save_dir, 'latest_checkpoint.pth')
    
    if os.path.exists(checkpoint_path):
        print(f"\n{'='*80}")
        print(f"🔄 FOUND EXISTING CHECKPOINT!")
        print(f"{'='*80}")
        
        try:
            start_epoch, best_val_loss, patience_counter = load_checkpoint(
                checkpoint_path, model, optimizer, lr_scheduler, ema
            )
            print("✅ Successfully resumed training")
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
            print("Starting from scratch...")
            start_epoch = 1
            best_val_loss = float('inf')
            patience_counter = 0
    else:
        print(f"\nNo checkpoint found, starting from scratch...")
    
    print("\nStarting training with auxiliary data...")
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        noise_scheduler=noise_scheduler,
        train_dataset=train_dataset,
        device=device,
        seed=seed,
        num_epochs=num_epochs,
        save_dir=save_dir,
        vis_dir=vis_dir,
        patience=50,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
        patience_counter=patience_counter,
        ema=ema,
        scaler=None,
        num_vis_samples=6,
        high_bias=HIGH_BIAS,
        max_t=MAX_TIMESTEP
    )