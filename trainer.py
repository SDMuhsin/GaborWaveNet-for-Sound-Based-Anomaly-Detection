import json
import os

import torch
from torch.cuda.amp import autocast, GradScaler

from tqdm import tqdm
from utils import get_accuracy, mixup_data, os_scl
from losses import ASDLoss, SupConLoss, WeightEMA


class Trainer:
    def __init__(self, device, net, ema_net, epochs=300, lr=0.0001, cfg=None):
        self.device = device
        self.epochs = epochs
        self.net = net
        self.ema_net = ema_net
        self.cfg = cfg

        self.suploss = SupConLoss()

        model_name = type(self.net).__name__

        if cfg["desc"] != 'None':
            model_name += f'_{cfg["desc"]}'
        self.cfg['model_name'] = model_name
        os.makedirs(f'./check_points/{model_name}', exist_ok=True)

        self.model_path = f'./check_points/{model_name}/model.pth'
        with open(
                f'./check_points/{model_name}/config.json',
                'w',
                encoding='utf-8') as json_file:
            json.dump(cfg, json_file, ensure_ascii=False, indent=4)

        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr)

        self.ema_optimizer = WeightEMA(self.net, self.ema_net)

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs,
                                                                    eta_min=0.1 * float(lr))
        self.criterion = ASDLoss().to(self.device)
        self.test_criterion = ASDLoss(reduction=False).to(self.device)

        # Mixed precision training
        self.scaler = GradScaler()
        self.use_amp = torch.cuda.is_available() and hasattr(torch.cuda, 'amp')

        # Gradient accumulation
        self.accumulation_steps = cfg.get('gradient_accumulation_steps', 1)
        print(f"Mixed precision: {self.use_amp}, Gradient accumulation steps: {self.accumulation_steps}")

    def train(self, train_loader, valid_loader):
        num_steps = len(train_loader)
        min_val_loss = 1e10

        print(f"Starting training for {self.epochs} epochs...")

        for epoch in tqdm(range(self.epochs), total=self.epochs, dynamic_ncols=True, desc="Training Progress"):
            sum_loss = 0.
            sum_accuracy = 0.

            # Zero gradients at the start of each epoch
            self.optimizer.zero_grad()

            # Add progress bar for training steps
            train_pbar = tqdm(enumerate(train_loader), total=num_steps, dynamic_ncols=True,
                            desc=f"Epoch {epoch+1}/{self.epochs}", leave=False)

            for step, (x_wavs, x_mels, labels) in train_pbar:
                self.net.train()

                x_wavs, x_mels, labels = x_wavs.to(self.device, non_blocking=True), \
                                        x_mels.to(self.device, non_blocking=True), \
                                        labels.to(self.device, non_blocking=True)

                mixed_x_wavs, mixed_x_mels, y_a, y_b, lam, mixed_y = mixup_data(x_wavs, x_mels, labels,
                                                                                self.device)

                # Mixed precision forward pass
                if self.use_amp:
                    with autocast():
                        logits, feature = self.net(mixed_x_wavs, mixed_x_mels, labels)
                        loss = os_scl(self.criterion, logits, y_a, y_b, lam,
                                      self.suploss,
                                      feature)
                        # Scale loss for gradient accumulation
                        loss = loss / self.accumulation_steps
                else:
                    logits, feature = self.net(mixed_x_wavs, mixed_x_mels, labels)
                    loss = os_scl(self.criterion, logits, y_a, y_b, lam,
                                  self.suploss,
                                  feature)
                    # Scale loss for gradient accumulation
                    loss = loss / self.accumulation_steps

                sum_accuracy += get_accuracy(logits, labels)

                # Backward pass with mixed precision
                if self.use_amp:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Gradient accumulation: only step optimizer every N steps
                if (step + 1) % self.accumulation_steps == 0:
                    if self.use_amp:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.ema_optimizer.step()
                    self.optimizer.zero_grad()

                sum_loss += loss.item() * self.accumulation_steps  # Undo the scaling for logging

                # Update progress bar with current loss
                if step % 10 == 0:  # Update every 10 steps to avoid too much overhead
                    current_avg_loss = sum_loss / (step + 1)
                    current_avg_acc = sum_accuracy / (step + 1)
                    train_pbar.set_postfix({
                        'Loss': f'{current_avg_loss:.4f}',
                        'Acc': f'{current_avg_acc:.3f}',
                        'LR': f'{self.scheduler.get_last_lr()[0]:.2e}'
                    })

            self.scheduler.step()

            avg_loss = sum_loss / num_steps
            avg_accuracy = sum_accuracy / num_steps

            valid_loss, valid_accuracy = self.valid(valid_loader)
            lr = self.scheduler.get_last_lr()[0]

            # Always print progress for each epoch
            print(f'lr: {lr:.7f} | EPOCH: {epoch+1} | Train_loss: {avg_loss:.5f} | Train_accuracy: {avg_accuracy:.5f} | Valid_loss: {valid_loss:.5f} | Valid_accuracy: {valid_accuracy:.5f}')

            # Save model only when validation loss improves
            if min_val_loss > valid_loss:
                min_val_loss = valid_loss
                print(f'*** New best model saved with validation loss: {valid_loss:.5f} ***')
                torch.save(self.ema_net.state_dict(), self.model_path)

    @torch.no_grad()
    def valid(self, valid_loader):

        net = self.ema_net.eval()

        num_steps = len(valid_loader)
        sum_loss = 0.
        sum_accuracy = 0.

        for (x_wavs, x_mels, labels) in valid_loader:
            x_wavs, x_mels, labels = x_wavs.to(self.device, non_blocking=True), \
                                    x_mels.to(self.device, non_blocking=True), \
                                    labels.to(self.device, non_blocking=True)

            # Mixed precision validation
            if self.use_amp:
                with autocast():
                    logits, _ = net(x_wavs, x_mels, labels, train=False)  # Fixed: should be train=False for validation
                    loss = self.criterion(logits, labels)
            else:
                logits, _ = net(x_wavs, x_mels, labels, train=False)  # Fixed: should be train=False for validation
                loss = self.criterion(logits, labels)

            batch_accuracy = get_accuracy(logits, labels)
            sum_accuracy += batch_accuracy
            sum_loss += loss.item()

        avg_loss = sum_loss / num_steps
        avg_accuracy = sum_accuracy / num_steps
        return avg_loss, avg_accuracy
