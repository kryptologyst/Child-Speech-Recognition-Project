"""Audio processing utilities for child speech recognition."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import librosa
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Audio processing utilities optimized for child speech.
    
    This class provides audio preprocessing, augmentation, and feature extraction
    specifically designed for child speech characteristics.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        preemphasis: float = 0.97,
        normalize: bool = True,
    ) -> None:
        """Initialize audio processor.
        
        Args:
            sample_rate: Target sample rate
            n_fft: FFT window size
            hop_length: Hop length for STFT
            n_mels: Number of mel filter banks
            preemphasis: Preemphasis coefficient
            normalize: Whether to normalize audio
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.preemphasis = preemphasis
        self.normalize = normalize
        
        # Initialize transforms
        self._setup_transforms()
    
    def _setup_transforms(self) -> None:
        """Setup audio transforms."""
        self.resampler = T.Resample(orig_freq=22050, new_freq=self.sample_rate)
        self.mel_transform = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        self.amplitude_to_db = T.AmplitudeToDB()
    
    def load_audio(
        self,
        path: Union[str, Path],
        target_sr: Optional[int] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Load audio file.
        
        Args:
            path: Path to audio file
            target_sr: Target sample rate (uses self.sample_rate if None)
            
        Returns:
            Tuple of (waveform, sample_rate)
        """
        target_sr = target_sr or self.sample_rate
        
        try:
            waveform, sample_rate = torchaudio.load(str(path))
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample if needed
            if sample_rate != target_sr:
                resampler = T.Resample(sample_rate, target_sr)
                waveform = resampler(waveform)
            
            return waveform.squeeze(0), target_sr
            
        except Exception as e:
            logger.error(f"Error loading audio {path}: {e}")
            raise
    
    def preprocess(
        self,
        waveform: torch.Tensor,
        apply_preemphasis: bool = True,
        apply_normalization: bool = None,
    ) -> torch.Tensor:
        """Preprocess audio waveform.
        
        Args:
            waveform: Input waveform
            apply_preemphasis: Whether to apply preemphasis
            apply_normalization: Whether to normalize (uses self.normalize if None)
            
        Returns:
            Preprocessed waveform
        """
        processed = waveform.clone()
        
        # Apply preemphasis
        if apply_preemphasis and self.preemphasis > 0:
            processed = self._apply_preemphasis(processed)
        
        # Apply normalization
        apply_norm = apply_normalization if apply_normalization is not None else self.normalize
        if apply_norm:
            processed = self._normalize(processed)
        
        return processed
    
    def _apply_preemphasis(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply preemphasis filter."""
        return torch.cat([
            waveform[0:1],
            waveform[1:] - self.preemphasis * waveform[:-1]
        ])
    
    def _normalize(self, waveform: torch.Tensor) -> torch.Tensor:
        """Normalize waveform."""
        return waveform / (torch.max(torch.abs(waveform)) + 1e-8)
    
    def extract_features(
        self,
        waveform: torch.Tensor,
        feature_type: str = "mel",
    ) -> torch.Tensor:
        """Extract audio features.
        
        Args:
            waveform: Input waveform
            feature_type: Type of features to extract ('mel', 'mfcc', 'spectrogram')
            
        Returns:
            Extracted features
        """
        if feature_type == "mel":
            return self._extract_mel_features(waveform)
        elif feature_type == "mfcc":
            return self._extract_mfcc_features(waveform)
        elif feature_type == "spectrogram":
            return self._extract_spectrogram_features(waveform)
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
    
    def _extract_mel_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract mel spectrogram features."""
        mel_spec = self.mel_transform(waveform)
        mel_spec_db = self.amplitude_to_db(mel_spec)
        return mel_spec_db
    
    def _extract_mfcc_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract MFCC features."""
        mel_spec = self.mel_transform(waveform)
        mfcc_transform = T.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=13,
            melkwargs={
                "n_fft": self.n_fft,
                "hop_length": self.hop_length,
                "n_mels": self.n_mels,
            }
        )
        return mfcc_transform(waveform)
    
    def _extract_spectrogram_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract spectrogram features."""
        spectrogram_transform = T.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        spec = spectrogram_transform(waveform)
        spec_db = self.amplitude_to_db(spec)
        return spec_db
    
    def augment_audio(
        self,
        waveform: torch.Tensor,
        augmentations: Optional[list] = None,
    ) -> torch.Tensor:
        """Apply audio augmentations.
        
        Args:
            waveform: Input waveform
            augmentations: List of augmentation names to apply
            
        Returns:
            Augmented waveform
        """
        if augmentations is None:
            augmentations = ["speed", "pitch", "noise"]
        
        augmented = waveform.clone()
        
        for aug in augmentations:
            if aug == "speed":
                augmented = self._speed_perturbation(augmented)
            elif aug == "pitch":
                augmented = self._pitch_perturbation(augmented)
            elif aug == "noise":
                augmented = self._noise_augmentation(augmented)
            elif aug == "reverb":
                augmented = self._reverb_augmentation(augmented)
        
        return augmented
    
    def _speed_perturbation(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply speed perturbation."""
        speed_factor = np.random.uniform(0.9, 1.1)
        
        # Use librosa for speed perturbation
        waveform_np = waveform.numpy()
        augmented_np = librosa.effects.time_stretch(waveform_np, rate=speed_factor)
        
        return torch.from_numpy(augmented_np)
    
    def _pitch_perturbation(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply pitch perturbation."""
        pitch_steps = np.random.uniform(-2, 2)  # Semitones
        
        # Use librosa for pitch shifting
        waveform_np = waveform.numpy()
        augmented_np = librosa.effects.pitch_shift(
            waveform_np,
            sr=self.sample_rate,
            n_steps=pitch_steps
        )
        
        return torch.from_numpy(augmented_np)
    
    def _noise_augmentation(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply noise augmentation."""
        noise_level = np.random.uniform(0.01, 0.1)
        noise = torch.randn_like(waveform) * noise_level
        
        return waveform + noise
    
    def _reverb_augmentation(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply reverb augmentation."""
        # Simple reverb simulation
        delay_samples = int(self.sample_rate * 0.1)  # 100ms delay
        delay = torch.zeros(delay_samples)
        delayed_waveform = torch.cat([delay, waveform[:-delay_samples]])
        
        reverb_strength = np.random.uniform(0.1, 0.3)
        return waveform + reverb_strength * delayed_waveform
    
    def chunk_audio(
        self,
        waveform: torch.Tensor,
        chunk_length: float = 10.0,
        overlap: float = 0.5,
    ) -> list[torch.Tensor]:
        """Chunk long audio into smaller segments.
        
        Args:
            waveform: Input waveform
            chunk_length: Length of each chunk in seconds
            overlap: Overlap between chunks (0.0 to 1.0)
            
        Returns:
            List of audio chunks
        """
        chunk_samples = int(chunk_length * self.sample_rate)
        hop_samples = int(chunk_samples * (1 - overlap))
        
        chunks = []
        start = 0
        
        while start < len(waveform):
            end = min(start + chunk_samples, len(waveform))
            chunk = waveform[start:end]
            
            # Pad if necessary
            if len(chunk) < chunk_samples:
                padding = chunk_samples - len(chunk)
                chunk = torch.cat([chunk, torch.zeros(padding)])
            
            chunks.append(chunk)
            start += hop_samples
        
        return chunks
    
    def compute_cmvn(
        self,
        features: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Compute Cepstral Mean and Variance Normalization.
        
        Args:
            features: Input features
            eps: Small value for numerical stability
            
        Returns:
            CMVN normalized features
        """
        mean = torch.mean(features, dim=-1, keepdim=True)
        std = torch.std(features, dim=-1, keepdim=True)
        
        return (features - mean) / (std + eps)
