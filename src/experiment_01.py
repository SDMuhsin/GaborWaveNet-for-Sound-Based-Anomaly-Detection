#!/usr/bin/env python3
"""
OS-SCL Baseline Experiment: Log-Mel(OS-SCL) and TFSTgram(OS-SCL)

This script implements two baseline techniques for anomalous sound detection:
1. Log-Mel(OS-SCL): Log-Mel spectrograms with supervised contrastive learning
2. TFSTgram(OS-SCL): Time-Frequency STgrams with supervised contrastive learning

Usage:
    python experiment_01.py --technique logmel --mode train
    python experiment_01.py --technique tfstgram --mode train
    python experiment_01.py --technique logmel --mode eval --dataset dev
    python experiment_01.py --technique tfstgram --mode eval --dataset eval
"""

import os
import sys
import random
import argparse
import yaml
import torch
import numpy as np
import time
from torch.utils.data import DataLoader
from sklearn import metrics
from tqdm import tqdm

# Add current directory to path to import modules from root
sys.path.append('.')
from dataloader import train_dataset, test_dataset
from model.net import SCLTFSTgramMFN
from losses import ASDLoss
from trainer import Trainer
from utils import dataset_split


def load_config(file_path):
    """Load YAML configuration file"""
    with open(file_path, 'r', encoding='UTF-8') as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def save_config(cfg, file_path):
    """Save configuration to YAML file"""
    with open(file_path, 'w', encoding='UTF-8') as f:
        yaml.dump(cfg, f)


def random_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_model_size(model):
    """Calculate model size in parameters and memory"""
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Calculate model size in MB (assuming float32)
    model_size_mb = param_count * 4 / (1024 * 1024)

    return {
        'total_params': param_count,
        'trainable_params': trainable_params,
        'size_mb': model_size_mb
    }


def measure_inference_time(model, sample_input, device, num_runs=100):
    """Measure average inference time"""
    model.eval()

    # Warm up
    with torch.no_grad():
        for _ in range(10):
            _ = model(*sample_input, train=False)

    # Measure inference time
    torch.cuda.synchronize() if device.type == 'cuda' else None
    start_time = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(*sample_input, train=False)

    torch.cuda.synchronize() if device.type == 'cuda' else None
    end_time = time.time()

    avg_inference_time = (end_time - start_time) / num_runs * 1000  # Convert to milliseconds
    return avg_inference_time


def get_baseline_config(technique, base_cfg):
    """Get configuration for specific baseline technique"""
    cfg = base_cfg.copy()

    if technique == 'logmel':
        # Log-Mel(OS-SCL): Use only Log-Mel spectrograms
        cfg['fussion'] = 2
        cfg['desc'] = 'logmel_oscl'
    elif technique == 'tfstgram':
        # TFSTgram(OS-SCL): Use Log-Mel + T-gram + TF-STgram
        cfg['fussion'] = 1
        cfg['desc'] = 'tfstgram_oscl'
    else:
        raise ValueError(f"Unknown technique: {technique}")

    return cfg


def train_baseline(cfg, technique):
    """Train a baseline model"""
    print(f"\n=== Training {technique.upper()}(OS-SCL) Baseline ===")

    # Set random seed
    random_seed(seed=2024)

    # Equipment types to train on
    name_list = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']
    root_path = './data/dataset'

    # Setup device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{cfg["gpu_num"]}')
    else:
        device = torch.device('cpu')
        print("CUDA not available, using CPU")
    print(f"Using device: {device}")

    # Load training dataset
    print('Loading training dataset...')
    dataset = train_dataset(root_path, name_list, cfg)
    train_ds, valid_ds = dataset_split(dataset)

    # Dataset information
    print(f"Total dataset size: {len(dataset)}")
    print(f"Training set size: {len(train_ds)}")
    print(f"Validation set size: {len(valid_ds)}")

    # Conservative DataLoader settings to avoid shared memory issues
    # Use fewer workers to prevent shared memory exhaustion
    num_workers = 2 if torch.cuda.is_available() else 0  # Conservative worker count
    train_dataloader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True,
                                 num_workers=num_workers, pin_memory=torch.cuda.is_available())
    valid_dataloader = DataLoader(valid_ds, batch_size=cfg['batch_size'], shuffle=False,
                                 num_workers=num_workers, pin_memory=torch.cuda.is_available())

    # Initialize model
    model = SCLTFSTgramMFN(num_classes=41, m=cfg['m'], cfg=cfg).to(device)
    model_ema = SCLTFSTgramMFN(num_classes=41, m=cfg['m'], cfg=cfg).to(device)

    # Disable gradients for EMA model
    for param in model_ema.parameters():
        param.detach_()

    # Initialize trainer
    trainer = Trainer(device=device, net=model, ema_net=model_ema, epochs=cfg['epoch'], cfg=cfg)

    # Train model
    trainer.train(train_dataloader, valid_dataloader)

    # Save final model
    final_model_path = f'./check_points/{cfg["desc"]}_final_model.pth'
    torch.save(trainer.ema_net.state_dict(), final_model_path)
    print(f"\nTraining completed! Final model saved to: {final_model_path}")

    # Automatically run evaluation after training
    print(f"\n" + "="*80)
    print("AUTOMATIC EVALUATION AFTER TRAINING")
    print("="*80)

    # Measure model statistics
    model_stats = get_model_size(trainer.ema_net)
    print(f"\n📊 MODEL STATISTICS:")
    print(f"   Total Parameters: {model_stats['total_params']:,}")
    print(f"   Trainable Parameters: {model_stats['trainable_params']:,}")
    print(f"   Model Size: {model_stats['size_mb']:.2f} MB")

    # Measure inference time with sample data
    sample_batch = next(iter(train_dataloader))
    sample_input = (sample_batch[0][:1].to(device), sample_batch[1][:1].to(device), sample_batch[2][:1].to(device))

    inference_time = measure_inference_time(trainer.ema_net, sample_input, device, num_runs=50)
    print(f"   Average Inference Time: {inference_time:.2f} ms per sample")

    # Run evaluation on development dataset
    print(f"\n🔍 RUNNING EVALUATION ON DEVELOPMENT DATASET:")
    eval_results = evaluate_baseline(cfg, technique, dataset_type='dev', model_stats=model_stats, inference_time=inference_time)

    return model, eval_results


def evaluate_baseline(cfg, technique, dataset_type='dev', model_stats=None, inference_time=None):
    """Evaluate a trained baseline model"""
    print(f"\n=== Evaluating {technique.upper()}(OS-SCL) on {dataset_type.upper()} dataset ===")

    # Setup device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{cfg["gpu_num"]}')
    else:
        device = torch.device('cpu')
        print("CUDA not available, using CPU")

    # Load model
    model_name = f"{cfg['desc']}_final_model.pth"
    model_path = os.path.join('./check_points', model_name)

    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please train the model first!")
        return None

    # Initialize and load model
    net = SCLTFSTgramMFN(m=cfg['m'], cfg=cfg).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    # Setup loss function
    criterion = ASDLoss(reduction=False).to(device)

    # Determine dataset path
    if dataset_type == 'dev':
        root_path = './data/dataset'
        print("Using development dataset for evaluation.")
    elif dataset_type == 'eval':
        root_path = './data/eval_dataset'
        print("Using evaluation dataset for evaluation.")
    else:
        raise ValueError("dataset_type must be 'dev' or 'eval'")

    # Equipment types
    name_list = ['fan', 'pump', 'slider', 'ToyCar', 'ToyConveyor', 'valve']

    # Evaluate each equipment type
    results = {}
    avg_AUC = 0.0
    avg_pAUC = 0.0
    avg_min_AUC = 0.0

    for machine_type in name_list:
        print(f"\nEvaluating {machine_type}...")

        # Load test dataset for this machine type
        test_ds = test_dataset(root_path, machine_type, name_list, cfg)
        # Conservative test DataLoader to avoid memory issues
        test_dataloader = DataLoader(test_ds, batch_size=1, shuffle=False,
                                   pin_memory=torch.cuda.is_available(), num_workers=0)  # No workers for evaluation to avoid issues

        # Evaluate
        auc, pauc, min_auc = evaluate_machine(net, test_dataloader, criterion, device, machine_type, cfg)

        results[machine_type] = {
            'AUC': auc,
            'pAUC': pauc,
            'min_AUC': min_auc
        }

        avg_AUC += auc
        avg_pAUC += pauc
        avg_min_AUC += min_auc

    # Calculate averages
    avg_AUC /= len(name_list)
    avg_pAUC /= len(name_list)
    avg_min_AUC /= len(name_list)

    print(f"\n=== {technique.upper()}(OS-SCL) Results on {dataset_type.upper()} Dataset ===")
    print(f"Average AUC: {avg_AUC:.5f}")
    print(f"Average pAUC: {avg_pAUC:.5f}")
    print(f"Average min AUC: {avg_min_AUC:.5f}")

    # Save results to log file
    result_dir = f'./results/experiment_01'
    os.makedirs(result_dir, exist_ok=True)

    log_file = os.path.join(result_dir, f'{technique}_{dataset_type}_results.txt')
    with open(log_file, 'w') as f:
        f.write(f"{technique.upper()}(OS-SCL) Results on {dataset_type.upper()} Dataset\n")
        f.write("=" * 60 + "\n")
        f.write(f"Configuration: {cfg}\n\n")

        for machine_type, result in results.items():
            f.write(f"{machine_type}: AUC={result['AUC']:.4f}, pAUC={result['pAUC']:.4f}, min_AUC={result['min_AUC']:.4f}\n")

        f.write(f"\nOverall Results:\n")
        f.write(f"Average AUC: {avg_AUC:.5f}\n")
        f.write(f"Average pAUC: {avg_pAUC:.5f}\n")
        f.write(f"Average min AUC: {avg_min_AUC:.5f}\n")

        # Check success criteria (>= 80% for both AUC and pAUC)
        success = avg_AUC >= 0.8 and avg_pAUC >= 0.8
        f.write(f"\nSuccess Criteria (AUC >= 80% and pAUC >= 80%): {'PASSED' if success else 'FAILED'}\n")

        # Add computational metrics if available
        if model_stats and inference_time:
            f.write(f"\nComputational Metrics:\n")
            f.write(f"Total Parameters: {model_stats['total_params']:,}\n")
            f.write(f"Trainable Parameters: {model_stats['trainable_params']:,}\n")
            f.write(f"Model Size: {model_stats['size_mb']:.2f} MB\n")
            f.write(f"Average Inference Time: {inference_time:.2f} ms per sample\n")

    print(f"\nResults saved to: {log_file}")

    return results


def evaluate_machine(net, test_loader, criterion, device, machine, cfg):
    """Evaluate model on a specific machine type"""
    net.eval()

    y_truet = []
    y_predt = []
    id_auc_pauc = {}

    progress_bar = tqdm(test_loader, desc=f'{machine} evaluating', leave=False, dynamic_ncols=True)

    # Use mixed precision for evaluation too
    use_amp = torch.cuda.is_available() and hasattr(torch.cuda, 'amp')

    with torch.no_grad():
        for x_wavs, x_mels, labels, AN_N_labels, id_label in progress_bar:
            x_wavs, x_mels, labels, AN_N_labels = x_wavs.to(device, non_blocking=True), \
                                                  x_mels.to(device, non_blocking=True), \
                                                  labels.to(device, non_blocking=True), \
                                                  AN_N_labels.to(device, non_blocking=True)
            id_label = ''.join(id_label)

            # Mixed precision inference
            if use_amp:
                with torch.cuda.amp.autocast():
                    logits, _ = net(x_wavs, x_mels, labels, train=False)
                    score = criterion(logits, labels)
            else:
                logits, _ = net(x_wavs, x_mels, labels, train=False)
                score = criterion(logits, labels)

            y_predt.extend(score.tolist())
            y_truet.extend(AN_N_labels.tolist())

            if id_label not in id_auc_pauc:
                id_auc_pauc[id_label] = {'y_true': [], 'y_pred': []}
            id_auc_pauc[id_label]['y_true'].extend(AN_N_labels.tolist())
            id_auc_pauc[id_label]['y_pred'].extend(score.tolist())

    # Calculate per-ID results
    id_results = {}
    for id_label, data in id_auc_pauc.items():
        y_true = data['y_true']
        y_pred = data['y_pred']
        auc = metrics.roc_auc_score(y_true, y_pred)
        pauc = metrics.roc_auc_score(y_true, y_pred, max_fpr=0.1)
        id_results[id_label] = (auc, pauc)

    # Find minimum AUC across IDs
    min_id = min(id_results, key=lambda k: id_results[k][0])
    min_auc = id_results[min_id][0]

    # Calculate overall results
    auc = metrics.roc_auc_score(y_truet, y_predt)
    pauc = metrics.roc_auc_score(y_truet, y_predt, max_fpr=0.1)

    print(f"{machine} | AUC: {auc:.4f} | pAUC: {pauc:.4f} | Min AUC: {min_auc:.4f}")

    return auc, pauc, min_auc


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='OS-SCL Baseline Experiments')
    parser.add_argument('--technique', type=str, required=True, choices=['logmel', 'tfstgram'],
                        help='Baseline technique: logmel or tfstgram')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'eval'],
                        help='Mode: train or eval')
    parser.add_argument('--dataset', type=str, choices=['dev', 'eval'], default='dev',
                        help='Dataset for evaluation: dev or eval (only for eval mode)')
    parser.add_argument('--gpu', type=int, default=1, help='GPU number to use')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')

    args = parser.parse_args()

    # Load base configuration
    base_cfg = load_config('./config.yaml')

    # Override with command line arguments
    base_cfg['gpu_num'] = args.gpu
    base_cfg['epoch'] = args.epochs
    base_cfg['batch_size'] = args.batch_size

    # Performance optimizations (conservative settings)
    base_cfg['gradient_accumulation_steps'] = 1  # Disable gradient accumulation to avoid memory issues

    # Get technique-specific configuration
    cfg = get_baseline_config(args.technique, base_cfg)

    print(f"Configuration: {cfg}")

    # Create necessary directories
    os.makedirs('./check_points', exist_ok=True)
    os.makedirs('./results/experiment_01', exist_ok=True)

    # Execute based on mode
    if args.mode == 'train':
        print(f"Training {args.technique}(OS-SCL) baseline...")
        model, eval_results = train_baseline(cfg, args.technique)

        print(f"\n" + "="*80)
        print("🎉 TRAINING AND EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        if eval_results:
            print(f"📈 Key Results Summary:")
            # Find overall averages from the saved results file
            result_file = f'./results/experiment_01/{args.technique}_dev_results.txt'
            if os.path.exists(result_file):
                print(f"📄 Detailed results saved to: {result_file}")

    elif args.mode == 'eval':
        print(f"Evaluating {args.technique}(OS-SCL) baseline on {args.dataset} dataset...")
        evaluate_baseline(cfg, args.technique, args.dataset)


if __name__ == '__main__':
    main()