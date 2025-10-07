#!/usr/bin/env python3
"""
Layer Importance Analysis for GaborWaveNet

Implements multiple methods to identify which layers contribute most to performance:
1. Gradient magnitude analysis (which layers learn most)
2. Activation variance (which layers extract most information)
3. Weight sensitivity (Frobenius norm - which layers have most capacity)
4. Fisher Information approximation (parameter importance)
"""

import sys
sys.path.append('.')

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from dataloader import train_dataset, test_dataset
from src.experiment_02 import GaborWaveNet
from utils import dataset_split


def load_model(cfg, checkpoint_path):
    """Load trained model"""
    model = GaborWaveNet(cfg, num_classes=41, c_dim=128, m=0.4, s=30)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    return model


def analyze_gradient_magnitude(model, dataloader, device, num_batches=50):
    """
    Analyze gradient magnitudes per layer during training.
    Higher gradient = layer is learning more actively.
    """
    print("\n" + "="*80)
    print("GRADIENT MAGNITUDE ANALYSIS")
    print("="*80)

    model.train()
    criterion = nn.CrossEntropyLoss()

    # Accumulate gradients
    grad_norms = {}

    for batch_idx, (x_wavs, x_mels, labels) in enumerate(tqdm(dataloader, total=num_batches, desc="Analyzing gradients")):
        if batch_idx >= num_batches:
            break

        x_wavs = x_wavs.to(device)
        x_mels = x_mels.to(device)
        labels = labels.to(device)

        model.zero_grad()

        # Forward pass
        logits, _ = model(x_wavs, x_mels, labels, train=True)
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()

        # Collect gradient norms
        for name, param in model.named_parameters():
            if param.grad is not None and param.requires_grad:
                if name not in grad_norms:
                    grad_norms[name] = []
                grad_norms[name].append(param.grad.norm().item())

    # Average gradient norms
    avg_grad_norms = {name: np.mean(norms) for name, norms in grad_norms.items()}

    # Group by layer/module
    layer_grads = {}
    for name, grad_norm in sorted(avg_grad_norms.items(), key=lambda x: x[1], reverse=True):
        # Extract layer name (first part before first digit or dot)
        layer = name.split('.')[0] + '.' + name.split('.')[1] if '.' in name else name.split('.')[0]
        if layer not in layer_grads:
            layer_grads[layer] = []
        layer_grads[layer].append(grad_norm)

    # Sum gradients per layer
    layer_grad_sums = {layer: sum(grads) for layer, grads in layer_grads.items()}

    print("\nGradient Magnitude per Layer (higher = more learning):")
    print("-" * 80)
    for layer, grad_sum in sorted(layer_grad_sums.items(), key=lambda x: x[1], reverse=True):
        print(f"  {layer:40s}: {grad_sum:12.6f}")

    return layer_grad_sums


def analyze_activation_variance(model, dataloader, device, num_batches=50):
    """
    Analyze activation variance per layer.
    Higher variance = layer extracts more diverse/informative features.
    """
    print("\n" + "="*80)
    print("ACTIVATION VARIANCE ANALYSIS")
    print("="*80)

    model.eval()

    # Hook to capture activations
    activations = {}

    def get_activation(name):
        def hook(model, input, output):
            if name not in activations:
                activations[name] = []
            # Store output variance
            if isinstance(output, torch.Tensor):
                activations[name].append(output.detach().var().item())
        return hook

    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            hooks.append(module.register_forward_hook(get_activation(name)))

    # Run forward passes
    with torch.no_grad():
        for batch_idx, (x_wavs, x_mels, labels) in enumerate(tqdm(dataloader, total=num_batches, desc="Analyzing activations")):
            if batch_idx >= num_batches:
                break

            x_wavs = x_wavs.to(device)
            x_mels = x_mels.to(device)
            labels = labels.to(device)

            model(x_wavs, x_mels, labels, train=False)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Average activation variances
    avg_act_vars = {name: np.mean(vars) for name, vars in activations.items()}

    print("\nActivation Variance per Layer (higher = more information):")
    print("-" * 80)
    for name, var in sorted(avg_act_vars.items(), key=lambda x: x[1], reverse=True)[:20]:
        print(f"  {name:40s}: {var:12.6f}")

    return avg_act_vars


def analyze_weight_sensitivity(model):
    """
    Analyze weight magnitude (Frobenius norm) per layer.
    Higher norm = layer has more capacity/influence.
    """
    print("\n" + "="*80)
    print("WEIGHT SENSITIVITY ANALYSIS (Frobenius Norm)")
    print("="*80)

    layer_norms = {}
    layer_params = {}

    for name, param in model.named_parameters():
        if param.requires_grad:
            # Extract layer name
            layer = name.split('.')[0] + '.' + name.split('.')[1] if '.' in name else name.split('.')[0]

            # Compute Frobenius norm
            norm = param.norm().item()
            num_params = param.numel()

            if layer not in layer_norms:
                layer_norms[layer] = 0
                layer_params[layer] = 0

            layer_norms[layer] += norm
            layer_params[layer] += num_params

    print("\nWeight Magnitude per Layer (higher = more capacity):")
    print("-" * 80)
    print(f"  {'Layer':<40s} {'Frobenius Norm':>15s} {'Num Params':>15s} {'Norm/Param':>15s}")
    print("-" * 80)

    for layer in sorted(layer_norms.keys(), key=lambda x: layer_norms[x], reverse=True):
        norm = layer_norms[layer]
        params = layer_params[layer]
        norm_per_param = norm / params if params > 0 else 0
        print(f"  {layer:<40s} {norm:>15.4f} {params:>15,d} {norm_per_param:>15.6f}")

    return layer_norms, layer_params


def analyze_fisher_information(model, dataloader, device, num_batches=50):
    """
    Approximate Fisher Information Matrix diagonal.
    Measures how much each parameter affects the loss.
    """
    print("\n" + "="*80)
    print("FISHER INFORMATION ANALYSIS")
    print("="*80)

    model.eval()
    criterion = nn.CrossEntropyLoss()

    # Accumulate squared gradients (Fisher diagonal approximation)
    fisher = {}

    for batch_idx, (x_wavs, x_mels, labels) in enumerate(tqdm(dataloader, total=num_batches, desc="Computing Fisher")):
        if batch_idx >= num_batches:
            break

        x_wavs = x_wavs.to(device)
        x_mels = x_mels.to(device)
        labels = labels.to(device)

        model.zero_grad()

        # Forward pass
        logits, _ = model(x_wavs, x_mels, labels, train=False)
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()

        # Accumulate squared gradients
        for name, param in model.named_parameters():
            if param.grad is not None and param.requires_grad:
                if name not in fisher:
                    fisher[name] = torch.zeros_like(param.data)
                fisher[name] += param.grad.data ** 2

    # Average Fisher information
    for name in fisher:
        fisher[name] /= num_batches

    # Group by layer
    layer_fisher = {}
    for name, fish in fisher.items():
        layer = name.split('.')[0] + '.' + name.split('.')[1] if '.' in name else name.split('.')[0]
        if layer not in layer_fisher:
            layer_fisher[layer] = 0
        layer_fisher[layer] += fish.sum().item()

    print("\nFisher Information per Layer (higher = more sensitive to loss):")
    print("-" * 80)
    for layer, fish in sorted(layer_fisher.items(), key=lambda x: x[1], reverse=True):
        print(f"  {layer:40s}: {fish:12.6f}")

    return layer_fisher


def main():
    # Load config
    with open('config.yaml', 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    cfg['batch_size'] = 16  # Smaller batch for analysis

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print("\nLoading trained model...")
    checkpoint_path = './check_points/gaborwave_oscl_final_model.pth'
    model = load_model(cfg, checkpoint_path)
    model = model.to(device)

    print(f"\nModel loaded from: {checkpoint_path}")

    # Count parameters per layer
    print("\n" + "="*80)
    print("PARAMETER COUNT PER LAYER")
    print("="*80)

    total_params = 0
    trainable_params = 0
    layer_param_count = {}

    for name, param in model.named_parameters():
        layer = name.split('.')[0] + '.' + name.split('.')[1] if '.' in name else name.split('.')[0]
        if layer not in layer_param_count:
            layer_param_count[layer] = {'total': 0, 'trainable': 0}

        layer_param_count[layer]['total'] += param.numel()
        if param.requires_grad:
            layer_param_count[layer]['trainable'] += param.numel()

        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print(f"\n  {'Layer':<40s} {'Total Params':>15s} {'Trainable':>15s} {'% of Total':>12s}")
    print("-" * 80)

    for layer in sorted(layer_param_count.keys(), key=lambda x: layer_param_count[x]['trainable'], reverse=True):
        total_p = layer_param_count[layer]['total']
        train_p = layer_param_count[layer]['trainable']
        pct = (train_p / trainable_params * 100) if trainable_params > 0 else 0
        print(f"  {layer:<40s} {total_p:>15,d} {train_p:>15,d} {pct:>11.2f}%")

    print("-" * 80)
    print(f"  {'TOTAL':<40s} {total_params:>15,d} {trainable_params:>15,d} {100.0:>11.2f}%")

    # Load dataset
    print("\nLoading dataset...")
    name_list = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
    root_path = './data/dataset'
    dataset = train_dataset(root_path, name_list, cfg)
    train_data, _ = dataset_split(dataset, split_ratio=0.95)
    dataloader = DataLoader(train_data, batch_size=cfg['batch_size'], shuffle=True, num_workers=2)

    # Run analyses
    num_batches = 50

    grad_norms = analyze_gradient_magnitude(model, dataloader, device, num_batches)
    weight_norms, weight_params = analyze_weight_sensitivity(model)
    act_vars = analyze_activation_variance(model, dataloader, device, num_batches)
    fisher_info = analyze_fisher_information(model, dataloader, device, num_batches)

    # Combine results
    print("\n" + "="*80)
    print("COMBINED IMPORTANCE RANKING")
    print("="*80)
    print("\nNormalizing and combining all metrics...")

    # Get common layers across all metrics
    all_layers = set()
    for metrics in [grad_norms, weight_norms, fisher_info]:
        all_layers.update(metrics.keys())

    # Normalize each metric to [0, 1]
    def normalize_dict(d):
        if not d:
            return {}
        max_val = max(d.values()) if d.values() else 1
        min_val = min(d.values()) if d.values() else 0
        range_val = max_val - min_val if max_val != min_val else 1
        return {k: (v - min_val) / range_val for k, v in d.items()}

    norm_grads = normalize_dict(grad_norms)
    norm_weights = normalize_dict(weight_norms)
    norm_fisher = normalize_dict(fisher_info)

    # Combine scores (weighted average)
    combined_scores = {}
    for layer in all_layers:
        # Weight: gradient 40%, fisher 40%, weight 20%
        score = (
            norm_grads.get(layer, 0) * 0.4 +
            norm_fisher.get(layer, 0) * 0.4 +
            norm_weights.get(layer, 0) * 0.2
        )
        combined_scores[layer] = score

    print(f"\n  {'Layer':<40s} {'Combined Score':>15s} {'Trainable Params':>18s}")
    print("-" * 80)

    for layer in sorted(combined_scores.keys(), key=lambda x: combined_scores[x], reverse=True):
        score = combined_scores[layer]
        params = layer_param_count.get(layer, {}).get('trainable', 0)
        print(f"  {layer:<40s} {score:>15.4f} {params:>18,d}")

    # Recommendation
    print("\n" + "="*80)
    print("RECOMMENDATION FOR PARAMETER SCALING")
    print("="*80)

    top_layers = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:5]

    print("\nTop 5 Most Important Layers:")
    for i, (layer, score) in enumerate(top_layers, 1):
        params = layer_param_count.get(layer, {}).get('trainable', 0)
        print(f"\n{i}. {layer}")
        print(f"   Combined Importance Score: {score:.4f}")
        print(f"   Current Trainable Params: {params:,}")
        print(f"   Gradient Contribution: {norm_grads.get(layer, 0):.4f}")
        print(f"   Fisher Information: {norm_fisher.get(layer, 0):.4f}")
        print(f"   Weight Magnitude: {norm_weights.get(layer, 0):.4f}")

    print("\n" + "="*80)
    print(f"✅ RECOMMENDATION: Scale '{top_layers[0][0]}' first")
    print(f"   This layer has the highest combined importance score ({top_layers[0][1]:.4f})")
    print(f"   and will likely benefit most from increased capacity.")
    print("="*80)


if __name__ == '__main__':
    main()
