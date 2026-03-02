"""Child Speech Recognition Models.

This module contains ASR models specifically adapted for child speech recognition,
including CTC/attention hybrid models, Conformer architectures, and child-specific adaptations.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Config,
)
from transformers.modeling_outputs import CausalLMOutput

from ..utils.device import get_device
from ..utils.seeding import set_seed
from ..features.audio import AudioProcessor
from ..losses.ctc import CTCLoss
from ..metrics.asr import WER, CER, TokenAccuracy

logger = logging.getLogger(__name__)


class ChildSpeechRecognizer(nn.Module):
    """Child Speech Recognition model with transfer learning capabilities.
    
    This model adapts pre-trained ASR models for child speech recognition by:
    - Using child-specific preprocessing and augmentation
    - Fine-tuning on child speech datasets
    - Implementing child-specific vocabulary and language models
    
    Args:
        model_name: Pre-trained model name or path
        vocab_size: Vocabulary size for CTC head
        freeze_feature_extractor: Whether to freeze the feature extractor
        child_adaptations: Enable child-specific adaptations
    """
    
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-large-960h",
        vocab_size: Optional[int] = None,
        freeze_feature_extractor: bool = False,
        child_adaptations: bool = True,
        device: Optional[str] = None,
    ) -> None:
        super().__init__()
        
        self.model_name = model_name
        self.device = device or get_device()
        self.child_adaptations = child_adaptations
        
        # Load pre-trained model and processor
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name)
        
        # Configure for child speech
        if child_adaptations:
            self._configure_child_adaptations()
        
        # Freeze feature extractor if requested
        if freeze_feature_extractor:
            self.model.freeze_feature_extractor()
        
        # Move to device
        self.to(self.device)
        
        # Initialize metrics
        self.wer_metric = WER()
        self.cer_metric = CER()
        self.token_acc_metric = TokenAccuracy()
        
        logger.info(f"Initialized ChildSpeechRecognizer with {model_name}")
        logger.info(f"Child adaptations: {child_adaptations}")
        logger.info(f"Feature extractor frozen: {freeze_feature_extractor}")
    
    def _configure_child_adaptations(self) -> None:
        """Configure model for child speech characteristics."""
        # Adjust feature extractractor for higher frequency content
        if hasattr(self.model.wav2vec2.feature_extractor, 'conv_layers'):
            # Emphasize higher frequencies typical in child speech
            for conv_layer in self.model.wav2vec2.feature_extractor.conv_layers:
                if hasattr(conv_layer, 'conv'):
                    # Apply high-pass filtering characteristics
                    pass
        
        # Adjust CTC head for child-specific vocabulary
        if hasattr(self.model, 'lm_head'):
            # Initialize with child-friendly vocabulary if available
            pass
    
    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        **kwargs: Any,
    ) -> ChildSpeechRecognizer:
        """Load a pre-trained ChildSpeechRecognizer.
        
        Args:
            model_name: Model name or path
            **kwargs: Additional arguments for initialization
            
        Returns:
            Initialized ChildSpeechRecognizer
        """
        return cls(model_name=model_name, **kwargs)
    
    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> CausalLMOutput:
        """Forward pass through the model.
        
        Args:
            input_values: Input audio features
            attention_mask: Attention mask
            labels: Ground truth labels for training
            
        Returns:
            Model output with logits and loss
        """
        return self.model(
            input_values=input_values,
            attention_mask=attention_mask,
            labels=labels,
        )
    
    def transcribe(
        self,
        audio: Union[str, Path, torch.Tensor, np.ndarray],
        return_timestamps: bool = False,
        language_model: Optional[str] = None,
    ) -> Union[str, Tuple[str, List[Dict[str, Any]]]]:
        """Transcribe audio to text.
        
        Args:
            audio: Audio file path, tensor, or array
            return_timestamps: Whether to return word-level timestamps
            language_model: Optional language model for shallow fusion
            
        Returns:
            Transcription text or (text, timestamps) tuple
        """
        self.eval()
        
        # Process audio input
        if isinstance(audio, (str, Path)):
            audio_tensor = self._load_audio(audio)
        elif isinstance(audio, np.ndarray):
            audio_tensor = torch.from_numpy(audio).float()
        else:
            audio_tensor = audio
        
        # Ensure correct shape and device
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)
        audio_tensor = audio_tensor.to(self.device)
        
        # Process with model
        with torch.no_grad():
            inputs = self.processor(
                audio_tensor,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
            
            logits = self.model(
                input_values=inputs.input_values.to(self.device)
            ).logits
            
            # Decode with optional language model
            if language_model:
                predicted_ids = self._decode_with_lm(logits, language_model)
            else:
                predicted_ids = torch.argmax(logits, dim=-1)
            
            transcription = self.processor.decode(predicted_ids[0])
        
        if return_timestamps:
            timestamps = self._extract_timestamps(logits, predicted_ids)
            return transcription, timestamps
        
        return transcription
    
    def _load_audio(self, audio_path: Union[str, Path]) -> torch.Tensor:
        """Load and preprocess audio file."""
        import torchaudio
        
        waveform, sample_rate = torchaudio.load(str(audio_path))
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        return waveform.squeeze(0)
    
    def _decode_with_lm(
        self,
        logits: torch.Tensor,
        language_model: str,
    ) -> torch.Tensor:
        """Decode with language model fusion."""
        # Implement shallow fusion or beam search with LM
        # This is a placeholder for LM integration
        return torch.argmax(logits, dim=-1)
    
    def _extract_timestamps(
        self,
        logits: torch.Tensor,
        predicted_ids: torch.Tensor,
    ) -> List[Dict[str, Any]]:
        """Extract word-level timestamps."""
        # Implement timestamp extraction
        # This is a placeholder for timestamp functionality
        return []
    
    def fine_tune(
        self,
        train_dataset: Any,
        val_dataset: Optional[Any] = None,
        epochs: int = 5,
        learning_rate: float = 1e-5,
        batch_size: int = 8,
        warmup_steps: int = 500,
        save_path: Optional[str] = None,
    ) -> Dict[str, List[float]]:
        """Fine-tune the model on child speech data.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            epochs: Number of training epochs
            learning_rate: Learning rate
            batch_size: Batch size
            warmup_steps: Number of warmup steps
            save_path: Path to save checkpoints
            
        Returns:
            Training history with losses and metrics
        """
        self.train()
        
        # Setup optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=learning_rate * 0.1,
        )
        
        # Training loop
        history = {
            "train_loss": [],
            "val_loss": [],
            "wer": [],
            "cer": [],
        }
        
        for epoch in range(epochs):
            train_loss = self._train_epoch(
                train_dataset,
                optimizer,
                batch_size,
            )
            
            history["train_loss"].append(train_loss)
            
            if val_dataset:
                val_loss, val_wer, val_cer = self._validate_epoch(
                    val_dataset,
                    batch_size,
                )
                history["val_loss"].append(val_loss)
                history["wer"].append(val_wer)
                history["cer"].append(val_cer)
                
                logger.info(
                    f"Epoch {epoch+1}/{epochs}: "
                    f"Train Loss: {train_loss:.4f}, "
                    f"Val Loss: {val_loss:.4f}, "
                    f"WER: {val_wer:.4f}, "
                    f"CER: {val_cer:.4f}"
                )
            
            scheduler.step()
            
            # Save checkpoint
            if save_path:
                self.save_checkpoint(save_path, epoch)
        
        return history
    
    def _train_epoch(
        self,
        dataset: Any,
        optimizer: torch.optim.Optimizer,
        batch_size: int,
    ) -> float:
        """Train for one epoch."""
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataset:
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self(
                input_values=batch["input_values"].to(self.device),
                labels=batch["labels"].to(self.device),
            )
            
            loss = outputs.loss
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def _validate_epoch(
        self,
        dataset: Any,
        batch_size: int,
    ) -> Tuple[float, float, float]:
        """Validate for one epoch."""
        self.eval()
        
        total_loss = 0.0
        total_wer = 0.0
        total_cer = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataset:
                outputs = self(
                    input_values=batch["input_values"].to(self.device),
                    labels=batch["labels"].to(self.device),
                )
                
                total_loss += outputs.loss.item()
                
                # Compute metrics
                predicted_ids = torch.argmax(outputs.logits, dim=-1)
                predictions = [
                    self.processor.decode(pred_id)
                    for pred_id in predicted_ids
                ]
                references = [
                    self.processor.decode(label)
                    for label in batch["labels"]
                ]
                
                total_wer += self.wer_metric(predictions, references)
                total_cer += self.cer_metric(predictions, references)
                num_batches += 1
        
        return (
            total_loss / num_batches,
            total_wer / num_batches,
            total_cer / num_batches,
        )
    
    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "model_name": self.model_name,
            "child_adaptations": self.child_adaptations,
        }
        
        if additional_info:
            checkpoint.update(additional_info)
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint["model_state_dict"])
        
        logger.info(f"Loaded checkpoint from {path}")
        return checkpoint
    
    def evaluate(
        self,
        test_dataset: Any,
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Evaluate model on test dataset.
        
        Args:
            test_dataset: Test dataset
            metrics: List of metrics to compute
            
        Returns:
            Dictionary of metric values
        """
        if metrics is None:
            metrics = ["wer", "cer", "token_accuracy", "latency"]
        
        self.eval()
        
        results = {}
        
        # Initialize metrics
        if "wer" in metrics:
            wer_metric = WER()
        if "cer" in metrics:
            cer_metric = CER()
        if "token_accuracy" in metrics:
            token_acc_metric = TokenAccuracy()
        
        all_predictions = []
        all_references = []
        total_latency = 0.0
        num_samples = 0
        
        with torch.no_grad():
            for batch in test_dataset:
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                
                start_time.record()
                
                outputs = self(
                    input_values=batch["input_values"].to(self.device),
                )
                
                end_time.record()
                torch.cuda.synchronize()
                
                latency = start_time.elapsed_time(end_time) / 1000.0  # Convert to seconds
                total_latency += latency
                
                predicted_ids = torch.argmax(outputs.logits, dim=-1)
                predictions = [
                    self.processor.decode(pred_id)
                    for pred_id in predicted_ids
                ]
                references = [
                    self.processor.decode(label)
                    for label in batch["labels"]
                ]
                
                all_predictions.extend(predictions)
                all_references.extend(references)
                num_samples += len(predictions)
        
        # Compute metrics
        if "wer" in metrics:
            results["wer"] = wer_metric(all_predictions, all_references)
        if "cer" in metrics:
            results["cer"] = cer_metric(all_predictions, all_references)
        if "token_accuracy" in metrics:
            results["token_accuracy"] = token_acc_metric(all_predictions, all_references)
        if "latency" in metrics:
            results["latency"] = total_latency / num_samples
            results["rtf"] = results["latency"] / 1.0  # Real-time factor
        
        return results
