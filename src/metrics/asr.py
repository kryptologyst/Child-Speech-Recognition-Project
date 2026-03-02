"""ASR evaluation metrics implementation."""

from __future__ import annotations

import re
from typing import List, Union

import numpy as np
import torch
from jiwer import wer, cer


class WER:
    """Word Error Rate metric for ASR evaluation."""
    
    def __init__(self) -> None:
        """Initialize WER metric."""
        pass
    
    def __call__(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute Word Error Rate.
        
        Args:
            predictions: List of predicted transcriptions
            references: List of reference transcriptions
            
        Returns:
            Word Error Rate (0.0 to 1.0)
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length")
        
        if not predictions:
            return 0.0
        
        # Normalize text
        predictions = [self._normalize_text(pred) for pred in predictions]
        references = [self._normalize_text(ref) for ref in references]
        
        # Compute WER
        error_rate = wer(references, predictions)
        return error_rate
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for WER computation."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove punctuation (optional)
        text = re.sub(r'[^\w\s]', '', text)
        
        return text


class CER:
    """Character Error Rate metric for ASR evaluation."""
    
    def __init__(self) -> None:
        """Initialize CER metric."""
        pass
    
    def __call__(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute Character Error Rate.
        
        Args:
            predictions: List of predicted transcriptions
            references: List of reference transcriptions
            
        Returns:
            Character Error Rate (0.0 to 1.0)
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length")
        
        if not predictions:
            return 0.0
        
        # Normalize text
        predictions = [self._normalize_text(pred) for pred in predictions]
        references = [self._normalize_text(ref) for ref in references]
        
        # Compute CER
        error_rate = cer(references, predictions)
        return error_rate
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for CER computation."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text


class TokenAccuracy:
    """Token-level accuracy metric for ASR evaluation."""
    
    def __init__(self) -> None:
        """Initialize TokenAccuracy metric."""
        pass
    
    def __call__(
        self,
        predictions: List[str],
        references: List[str],
    ) -> float:
        """Compute token-level accuracy.
        
        Args:
            predictions: List of predicted transcriptions
            references: List of reference transcriptions
            
        Returns:
            Token accuracy (0.0 to 1.0)
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length")
        
        if not predictions:
            return 1.0
        
        total_tokens = 0
        correct_tokens = 0
        
        for pred, ref in zip(predictions, references):
            pred_tokens = pred.split()
            ref_tokens = ref.split()
            
            # Pad sequences to same length
            max_len = max(len(pred_tokens), len(ref_tokens))
            pred_tokens.extend(['<pad>'] * (max_len - len(pred_tokens)))
            ref_tokens.extend(['<pad>'] * (max_len - len(ref_tokens)))
            
            # Count correct tokens
            for p_token, r_token in zip(pred_tokens, ref_tokens):
                total_tokens += 1
                if p_token == r_token:
                    correct_tokens += 1
        
        return correct_tokens / total_tokens if total_tokens > 0 else 1.0


class LatencyMetric:
    """Latency and real-time factor metrics."""
    
    def __init__(self) -> None:
        """Initialize LatencyMetric."""
        self.latencies = []
        self.audio_durations = []
    
    def add_sample(
        self,
        latency: float,
        audio_duration: float,
    ) -> None:
        """Add a latency sample.
        
        Args:
            latency: Processing time in seconds
            audio_duration: Audio duration in seconds
        """
        self.latencies.append(latency)
        self.audio_durations.append(audio_duration)
    
    def compute_rtf(self) -> float:
        """Compute Real-Time Factor.
        
        Returns:
            Average Real-Time Factor
        """
        if not self.latencies:
            return 0.0
        
        rtfs = [lat / dur for lat, dur in zip(self.latencies, self.audio_durations)]
        return np.mean(rtfs)
    
    def compute_avg_latency(self) -> float:
        """Compute average latency.
        
        Returns:
            Average latency in seconds
        """
        if not self.latencies:
            return 0.0
        
        return np.mean(self.latencies)
    
    def reset(self) -> None:
        """Reset metrics."""
        self.latencies = []
        self.audio_durations = []


class ConfidenceCalibration:
    """Confidence calibration metrics for ASR."""
    
    def __init__(self, n_bins: int = 10) -> None:
        """Initialize confidence calibration.
        
        Args:
            n_bins: Number of bins for calibration
        """
        self.n_bins = n_bins
        self.reset()
    
    def add_sample(
        self,
        confidence: float,
        is_correct: bool,
    ) -> None:
        """Add a confidence sample.
        
        Args:
            confidence: Model confidence (0.0 to 1.0)
            is_correct: Whether prediction is correct
        """
        self.confidences.append(confidence)
        self.correctness.append(is_correct)
    
    def compute_ece(self) -> float:
        """Compute Expected Calibration Error.
        
        Returns:
            Expected Calibration Error
        """
        if not self.confidences:
            return 0.0
        
        confidences = np.array(self.confidences)
        correctness = np.array(self.correctness)
        
        # Create bins
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = correctness[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def compute_mce(self) -> float:
        """Compute Maximum Calibration Error.
        
        Returns:
            Maximum Calibration Error
        """
        if not self.confidences:
            return 0.0
        
        confidences = np.array(self.confidences)
        correctness = np.array(self.correctness)
        
        # Create bins
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        mce = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            
            if in_bin.sum() > 0:
                accuracy_in_bin = correctness[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
        
        return mce
    
    def reset(self) -> None:
        """Reset metrics."""
        self.confidences = []
        self.correctness = []
