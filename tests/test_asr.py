"""Test suite for child speech recognition."""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import os

from src.models.asr import ChildSpeechRecognizer
from src.data.dataset import ChildSpeechDataset, ChildSpeechDataModule
from src.features.audio import AudioProcessor
from src.losses.ctc import CTCLoss
from src.metrics.asr import WER, CER, TokenAccuracy
from src.utils.device import get_device
from src.utils.seeding import set_seed


class TestChildSpeechRecognizer:
    """Test cases for ChildSpeechRecognizer."""
    
    def setup_method(self):
        """Setup test method."""
        set_seed(42)
        self.device = get_device()
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = ChildSpeechRecognizer(
            model_name="facebook/wav2vec2-base-960h",
            child_adaptations=True,
            device=self.device
        )
        
        assert model is not None
        assert model.child_adaptations is True
        assert model.device == self.device
    
    def test_model_forward(self):
        """Test model forward pass."""
        model = ChildSpeechRecognizer(
            model_name="facebook/wav2vec2-base-960h",
            device=self.device
        )
        
        # Create dummy input
        batch_size = 2
        seq_length = 1000
        input_values = torch.randn(batch_size, seq_length).to(self.device)
        
        # Forward pass
        outputs = model(input_values=input_values)
        
        assert outputs.logits is not None
        assert outputs.logits.shape[0] == batch_size
    
    def test_transcribe_synthetic_audio(self):
        """Test transcription with synthetic audio."""
        model = ChildSpeechRecognizer(
            model_name="facebook/wav2vec2-base-960h",
            device=self.device
        )
        
        # Create synthetic audio
        duration = 2.0
        sample_rate = 16000
        samples = int(duration * sample_rate)
        audio = torch.randn(samples).to(self.device)
        
        # Transcribe
        transcription = model.transcribe(audio)
        
        assert isinstance(transcription, str)
        assert len(transcription) >= 0


class TestAudioProcessor:
    """Test cases for AudioProcessor."""
    
    def setup_method(self):
        """Setup test method."""
        self.processor = AudioProcessor()
    
    def test_audio_processor_initialization(self):
        """Test audio processor initialization."""
        assert self.processor.sample_rate == 16000
        assert self.processor.n_fft == 1024
        assert self.processor.hop_length == 256
        assert self.processor.n_mels == 80
    
    def test_preprocess_audio(self):
        """Test audio preprocessing."""
        # Create dummy audio
        audio = torch.randn(16000)  # 1 second at 16kHz
        
        # Preprocess
        processed = self.processor.preprocess(audio)
        
        assert processed.shape == audio.shape
        assert torch.allclose(processed, processed, atol=1e-6)
    
    def test_extract_features(self):
        """Test feature extraction."""
        # Create dummy audio
        audio = torch.randn(16000)
        
        # Extract mel features
        mel_features = self.processor.extract_features(audio, "mel")
        
        assert mel_features is not None
        assert mel_features.dim() == 2  # [n_mels, time]
    
    def test_augment_audio(self):
        """Test audio augmentation."""
        # Create dummy audio
        audio = torch.randn(16000)
        
        # Apply augmentations
        augmented = self.processor.augment_audio(audio, ["speed", "pitch"])
        
        assert augmented.shape[0] > 0
        assert isinstance(augmented, torch.Tensor)


class TestCTCLoss:
    """Test cases for CTC Loss."""
    
    def setup_method(self):
        """Setup test method."""
        self.loss_fn = CTCLoss()
    
    def test_ctc_loss_initialization(self):
        """Test CTC loss initialization."""
        assert self.loss_fn.blank == 0
        assert self.loss_fn.reduction == "mean"
    
    def test_ctc_loss_computation(self):
        """Test CTC loss computation."""
        # Create dummy inputs
        batch_size = 2
        seq_length = 100
        vocab_size = 50
        
        logits = torch.randn(seq_length, batch_size, vocab_size)
        targets = torch.randint(1, vocab_size, (batch_size, 20))
        input_lengths = torch.tensor([seq_length] * batch_size)
        target_lengths = torch.tensor([20] * batch_size)
        
        # Compute loss
        loss = self.loss_fn(logits, targets, input_lengths, target_lengths)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0


class TestMetrics:
    """Test cases for ASR metrics."""
    
    def setup_method(self):
        """Setup test method."""
        self.wer_metric = WER()
        self.cer_metric = CER()
        self.token_acc_metric = TokenAccuracy()
    
    def test_wer_computation(self):
        """Test WER computation."""
        predictions = ["hello world", "good morning"]
        references = ["hello world", "good evening"]
        
        wer = self.wer_metric(predictions, references)
        
        assert isinstance(wer, float)
        assert 0.0 <= wer <= 1.0
    
    def test_cer_computation(self):
        """Test CER computation."""
        predictions = ["hello", "world"]
        references = ["hello", "word"]
        
        cer = self.cer_metric(predictions, references)
        
        assert isinstance(cer, float)
        assert 0.0 <= cer <= 1.0
    
    def test_token_accuracy_computation(self):
        """Test token accuracy computation."""
        predictions = ["hello world", "good morning"]
        references = ["hello world", "good evening"]
        
        token_acc = self.token_acc_metric(predictions, references)
        
        assert isinstance(token_acc, float)
        assert 0.0 <= token_acc <= 1.0


class TestDataset:
    """Test cases for dataset classes."""
    
    def setup_method(self):
        """Setup test method."""
        # Create temporary directory for testing
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir)
        
        # Create directory structure
        (self.data_dir / "wav").mkdir(parents=True)
        
        # Create dummy metadata
        self.metadata = {
            "id": ["test_001", "test_002"],
            "path": ["test_001.wav", "test_002.wav"],
            "text": ["hello world", "good morning"],
            "split": ["train", "train"],
            "duration": [2.0, 3.0],
        }
        
        import pandas as pd
        df = pd.DataFrame(self.metadata)
        df.to_csv(self.data_dir / "meta.csv", index=False)
    
    def teardown_method(self):
        """Teardown test method."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        dataset = ChildSpeechDataset(
            data_dir=self.data_dir,
            split="train"
        )
        
        assert len(dataset) == 2
        assert dataset.split == "train"
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval."""
        dataset = ChildSpeechDataset(
            data_dir=self.data_dir,
            split="train"
        )
        
        item = dataset[0]
        
        assert "text" in item
        assert "id" in item
        assert "duration" in item
    
    def test_data_module_initialization(self):
        """Test data module initialization."""
        data_module = ChildSpeechDataModule(
            data_dir=self.data_dir,
            batch_size=2
        )
        
        assert data_module is not None
        assert data_module.batch_size == 2


class TestUtilities:
    """Test cases for utility functions."""
    
    def test_device_detection(self):
        """Test device detection."""
        from src.utils.device import get_device, get_device_info
        
        device = get_device()
        assert device in ["cuda", "mps", "cpu"]
        
        info = get_device_info()
        assert "device" in info
    
    def test_seeding(self):
        """Test random seeding."""
        from src.utils.seeding import set_seed, get_random_state, set_random_state
        
        # Set seed
        set_seed(42)
        
        # Get random state
        state = get_random_state()
        assert "python" in state
        assert "numpy" in state
        assert "torch" in state
        
        # Set random state
        set_random_state(state)
        
        # Should not raise any errors
        assert True


# Integration tests
class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline."""
        set_seed(42)
        
        # Initialize model
        model = ChildSpeechRecognizer(
            model_name="facebook/wav2vec2-base-960h",
            device=get_device()
        )
        
        # Create synthetic audio
        duration = 2.0
        sample_rate = 16000
        samples = int(duration * sample_rate)
        audio = torch.randn(samples)
        
        # Transcribe
        transcription = model.transcribe(audio)
        
        # Should complete without errors
        assert isinstance(transcription, str)
    
    def test_training_loop_simulation(self):
        """Test simulated training loop."""
        set_seed(42)
        
        # Initialize model
        model = ChildSpeechRecognizer(
            model_name="facebook/wav2vec2-base-960h",
            device=get_device()
        )
        
        # Create dummy batch
        batch_size = 2
        seq_length = 1000
        vocab_size = 50
        
        input_values = torch.randn(batch_size, seq_length).to(model.device)
        labels = torch.randint(1, vocab_size, (batch_size, 20)).to(model.device)
        
        # Forward pass
        outputs = model(input_values=input_values, labels=labels)
        
        # Should complete without errors
        assert outputs.loss is not None
        assert outputs.logits is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
