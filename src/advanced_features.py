#!/usr/bin/env python3
"""
Advanced Signal Processing Features for Anomalous Sound Detection

This module implements advanced signal processing techniques:
1. Constant-Q Transform (CQT) - Logarithmic frequency resolution
2. Wavelet Scattering Transform - Multi-scale temporal analysis
3. Spectral Contrast Features - Enhanced frequency distribution analysis
4. Adaptive Fusion Mechanisms - Learnable multi-modal integration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import librosa
import pywt
from nnAudio import features


class CQTFeatureExtractor(nn.Module):
    """
    Constant-Q Transform Feature Extractor

    Provides logarithmic frequency resolution for better low-frequency
    anomaly detection compared to linear FFT-based methods.
    """

    def __init__(self, sr=16000, hop_length=512, fmin=32.7, n_bins=84,
                 bins_per_octave=12, filter_scale=1, norm=1, window='hann'):
        super(CQTFeatureExtractor, self).__init__()

        self.sr = sr
        self.hop_length = hop_length
        self.fmin = fmin
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.filter_scale = filter_scale
        self.norm = norm
        self.window = window

        # Use nnAudio for GPU-accelerated CQT
        self.cqt = features.CQT(
            sr=sr,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
            filter_scale=filter_scale,
            norm=norm,
            window=window,
            center=True,
            pad_mode='reflect'
        )

    def forward(self, x):
        """
        Apply CQT to input audio

        Args:
            x: Input audio tensor [B, L] where B=batch_size, L=length

        Returns:
            cqt_features: CQT magnitude spectrogram [B, n_bins, T]
        """
        # Apply CQT
        cqt_complex = self.cqt(x)

        # Convert to magnitude and apply log compression
        cqt_mag = torch.abs(cqt_complex)
        cqt_log = torch.log1p(cqt_mag)

        return cqt_log


class WaveletScatteringExtractor(nn.Module):
    """
    Wavelet Scattering Transform Feature Extractor

    Provides translation-invariant multi-scale representations
    excellent for capturing transient and non-periodic anomalies.
    """

    def __init__(self, J=6, Q=8, max_order=2, sr=16000, wavelet='db4'):
        super(WaveletScatteringExtractor, self).__init__()

        self.J = J  # Maximum scale
        self.Q = Q  # Number of wavelets per octave
        self.max_order = max_order
        self.sr = sr
        self.wavelet = wavelet

        # Initialize scattering transform
        try:
            from kymatio.torch import Scattering1D
            self.scattering = Scattering1D(
                J=J, Q=Q, max_order=max_order,
                out_type='array', frontend='torch'
            )
        except ImportError:
            # Fallback to manual implementation
            self.scattering = None

    def _manual_scattering(self, x):
        """
        Simplified manual implementation of wavelet scattering using PyWavelets
        """
        batch_size = x.shape[0]
        output_features = []

        for i in range(batch_size):
            signal = x[i].cpu().numpy()

            # First order scattering (wavelet transform)
            coeffs = pywt.wavedec(signal, self.wavelet, level=self.J)

            # Collect statistics from each level
            sample_features = []
            for coeff in coeffs:
                if len(coeff) > 0:
                    # Compute statistical moments
                    mod_coeff = np.abs(coeff)
                    features = [
                        np.mean(mod_coeff),      # Mean
                        np.std(mod_coeff),       # Standard deviation
                        np.max(mod_coeff),       # Maximum
                        np.sum(mod_coeff**2)     # Energy
                    ]
                    sample_features.extend(features)

            # Ensure consistent output size (128 features)
            if len(sample_features) >= 128:
                final_features = sample_features[:128]
            else:
                # Pad with zeros if not enough features
                final_features = sample_features + [0.0] * (128 - len(sample_features))

            output_features.append(torch.tensor(final_features, dtype=torch.float32))

        return torch.stack(output_features).to(x.device)

    def forward(self, x):
        """
        Apply wavelet scattering transform

        Args:
            x: Input audio tensor [B, L]

        Returns:
            scattering_features: Scattering coefficients [B, F]
        """
        if self.scattering is not None:
            # Use kymatio if available
            scattering_coeffs = self.scattering(x)
            # Flatten to [B, F]
            return scattering_coeffs.view(scattering_coeffs.shape[0], -1)
        else:
            # Use manual implementation
            return self._manual_scattering(x)


class SpectralContrastExtractor(nn.Module):
    """
    Spectral Contrast Features Extractor

    Computes advanced spectral features including centroid, rolloff,
    flatness, and bandwidth for enhanced frequency analysis.
    """

    def __init__(self, sr=16000, hop_length=512, n_fft=2048):
        super(SpectralContrastExtractor, self).__init__()

        self.sr = sr
        self.hop_length = hop_length
        self.n_fft = n_fft

    def _spectral_centroid(self, magnitude_spec):
        """Compute spectral centroid"""
        freqs = torch.linspace(0, self.sr/2, magnitude_spec.shape[1], device=magnitude_spec.device)
        freqs = freqs.unsqueeze(0).unsqueeze(-1)  # [1, F, 1]

        # Weighted average of frequencies
        numerator = torch.sum(magnitude_spec * freqs, dim=1)
        denominator = torch.sum(magnitude_spec, dim=1) + 1e-8

        return numerator / denominator

    def _spectral_rolloff(self, magnitude_spec, rolloff_percent=0.85):
        """Compute spectral rolloff"""
        cumsum_spec = torch.cumsum(magnitude_spec, dim=1)
        total_energy = cumsum_spec[:, -1:, :]

        threshold = rolloff_percent * total_energy
        rolloff_indices = torch.argmax((cumsum_spec >= threshold).float(), dim=1)

        return rolloff_indices.float()

    def _spectral_flatness(self, magnitude_spec):
        """Compute spectral flatness (Wiener entropy)"""
        # Geometric mean / Arithmetic mean
        geo_mean = torch.exp(torch.mean(torch.log(magnitude_spec + 1e-8), dim=1))
        arith_mean = torch.mean(magnitude_spec, dim=1)

        return geo_mean / (arith_mean + 1e-8)

    def _spectral_bandwidth(self, magnitude_spec):
        """Compute spectral bandwidth"""
        freqs = torch.linspace(0, self.sr/2, magnitude_spec.shape[1], device=magnitude_spec.device)
        freqs = freqs.unsqueeze(0).unsqueeze(-1)

        # Compute centroid first
        centroid = self._spectral_centroid(magnitude_spec)
        centroid = centroid.unsqueeze(1)  # [B, 1, T]

        # Compute bandwidth as second moment around centroid
        squared_diff = (freqs - centroid) ** 2
        numerator = torch.sum(magnitude_spec * squared_diff, dim=1)
        denominator = torch.sum(magnitude_spec, dim=1) + 1e-8

        return torch.sqrt(numerator / denominator)

    def forward(self, x):
        """
        Extract spectral contrast features from audio

        Args:
            x: Input audio tensor [B, L]

        Returns:
            features: Concatenated spectral features [B, 4*T]
        """
        # Compute STFT
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=torch.hann_window(self.n_fft, device=x.device),
            return_complex=True
        )

        magnitude_spec = torch.abs(stft)  # [B, F, T]

        # Extract features
        centroid = self._spectral_centroid(magnitude_spec)  # [B, T]
        rolloff = self._spectral_rolloff(magnitude_spec)    # [B, T]
        flatness = self._spectral_flatness(magnitude_spec)  # [B, T]
        bandwidth = self._spectral_bandwidth(magnitude_spec) # [B, T]

        # Concatenate all features
        features = torch.cat([centroid, rolloff, flatness, bandwidth], dim=1)

        return features


class AdaptiveFusionModule(nn.Module):
    """
    Adaptive Fusion Module for Multi-Modal Integration

    Learns optimal combination weights for different feature modalities
    using attention mechanisms and learnable fusion.
    """

    def __init__(self, feature_dims, hidden_dim=128, output_dim=128):
        super(AdaptiveFusionModule, self).__init__()

        self.feature_dims = feature_dims
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Individual feature projections
        self.projections = nn.ModuleList([
            nn.Linear(dim, hidden_dim) for dim in feature_dims
        ])

        # Attention mechanism for feature weighting
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        # Final fusion layers
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, feature_list):
        """
        Fuse multiple feature modalities

        Args:
            feature_list: List of feature tensors [f1, f2, ..., fn]
                         Each fi has shape [B, Fi]

        Returns:
            fused_features: Combined features [B, output_dim]
        """
        # Project all features to same dimension
        projected_features = []
        for i, features in enumerate(feature_list):
            if features.dim() > 2:
                # Flatten if needed: [B, F, T] -> [B, F*T]
                features = features.view(features.shape[0], -1)
            projected = self.projections[i](features)
            projected_features.append(projected)

        # Stack features for attention: [B, N, H] where N=num_features
        stacked_features = torch.stack(projected_features, dim=1)  # [B, N, H]

        # Apply self-attention for adaptive weighting
        attended_features, attention_weights = self.attention(
            stacked_features, stacked_features, stacked_features
        )

        # Global average pooling across features
        pooled_features = torch.mean(attended_features, dim=1)  # [B, H]

        # Final fusion
        fused_output = self.fusion(pooled_features)

        return fused_output


class MultiScaleSpectralFusion(nn.Module):
    """
    Complete Multi-Scale Spectral Fusion (MSSF) Feature Extractor

    Combines CQT, Wavelet Scattering, and Spectral Contrast features
    with adaptive fusion for enhanced anomaly detection.
    """

    def __init__(self, sr=16000, output_dim=128):
        super(MultiScaleSpectralFusion, self).__init__()

        self.sr = sr

        # Feature extractors
        self.cqt_extractor = CQTFeatureExtractor(sr=sr)
        self.wavelet_extractor = WaveletScatteringExtractor(sr=sr)
        self.spectral_extractor = SpectralContrastExtractor(sr=sr)

        # Adaptive fusion
        # Estimate feature dimensions (these will be computed dynamically)
        self.fusion = None
        self.output_dim = output_dim

    def _initialize_fusion(self, cqt_features, wavelet_features, spectral_features):
        """Initialize fusion module based on actual feature dimensions"""
        if self.fusion is None:
            # Flatten features to get dimensions
            cqt_dim = cqt_features.view(cqt_features.shape[0], -1).shape[1]
            wavelet_dim = wavelet_features.view(wavelet_features.shape[0], -1).shape[1]
            spectral_dim = spectral_features.view(spectral_features.shape[0], -1).shape[1]

            feature_dims = [cqt_dim, wavelet_dim, spectral_dim]

            self.fusion = AdaptiveFusionModule(
                feature_dims=feature_dims,
                output_dim=self.output_dim
            ).to(cqt_features.device)

    def forward(self, x):
        """
        Extract and fuse multi-scale spectral features

        Args:
            x: Input audio tensor [B, L]

        Returns:
            fused_features: Multi-scale fused features [B, output_dim]
        """
        # Extract individual features
        cqt_features = self.cqt_extractor(x)        # [B, n_bins, T]
        wavelet_features = self.wavelet_extractor(x) # [B, F]
        spectral_features = self.spectral_extractor(x) # [B, 4*T]

        # Initialize fusion module if needed
        self._initialize_fusion(cqt_features, wavelet_features, spectral_features)

        # Fuse features
        feature_list = [cqt_features, wavelet_features, spectral_features]
        fused_features = self.fusion(feature_list)

        return fused_features