"""Dataset classes for child speech recognition."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Processor

from ..features.audio import AudioProcessor
from ..utils.seeding import set_seed

logger = logging.getLogger(__name__)


class ChildSpeechDataset(Dataset):
    """Dataset class for child speech recognition.
    
    This dataset handles loading and preprocessing of child speech data,
    including audio files, transcriptions, and metadata.
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        split: str = "train",
        processor: Optional[Wav2Vec2Processor] = None,
        audio_processor: Optional[AudioProcessor] = None,
        max_duration: float = 20.0,
        min_duration: float = 1.0,
        augment: bool = False,
        augmentations: Optional[List[str]] = None,
    ) -> None:
        """Initialize child speech dataset.
        
        Args:
            data_dir: Directory containing data
            split: Dataset split ('train', 'val', 'test')
            processor: Wav2Vec2 processor for tokenization
            audio_processor: Audio processor for preprocessing
            max_duration: Maximum audio duration in seconds
            min_duration: Minimum audio duration in seconds
            augment: Whether to apply augmentations
            augmentations: List of augmentations to apply
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.processor = processor
        self.audio_processor = audio_processor or AudioProcessor()
        self.max_duration = max_duration
        self.min_duration = min_duration
        self.augment = augment
        self.augmentations = augmentations or ["speed", "pitch", "noise"]
        
        # Load metadata
        self.metadata = self._load_metadata()
        
        # Filter by split and duration
        self.metadata = self._filter_metadata()
        
        logger.info(f"Loaded {len(self.metadata)} samples for {split} split")
    
    def _load_metadata(self) -> pd.DataFrame:
        """Load metadata from CSV file."""
        meta_path = self.data_dir / "meta.csv"
        
        if not meta_path.exists():
            # Create synthetic metadata if file doesn't exist
            logger.warning(f"Metadata file not found at {meta_path}, creating synthetic data")
            return self._create_synthetic_metadata()
        
        metadata = pd.read_csv(meta_path)
        
        # Validate required columns
        required_columns = ["id", "path", "text", "split"]
        missing_columns = [col for col in required_columns if col not in metadata.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        return metadata
    
    def _create_synthetic_metadata(self) -> pd.DataFrame:
        """Create synthetic metadata for testing."""
        import numpy as np
        
        # Create synthetic data
        n_samples = 100
        data = {
            "id": [f"synthetic_{i:04d}" for i in range(n_samples)],
            "path": [f"synthetic_{i:04d}.wav" for i in range(n_samples)],
            "text": [f"This is synthetic child speech sample {i}" for i in range(n_samples)],
            "split": ["train"] * 70 + ["val"] * 20 + ["test"] * 10,
            "duration": np.random.uniform(2.0, 15.0, n_samples),
            "speaker_id": [f"speaker_{i % 10}" for i in range(n_samples)],
            "age_group": np.random.choice(["3-5", "6-8", "9-12"], n_samples),
            "language": ["en"] * n_samples,
        }
        
        return pd.DataFrame(data)
    
    def _filter_metadata(self) -> pd.DataFrame:
        """Filter metadata by split and duration."""
        # Filter by split
        filtered = self.metadata[self.metadata["split"] == self.split].copy()
        
        # Filter by duration if duration column exists
        if "duration" in filtered.columns:
            filtered = filtered[
                (filtered["duration"] >= self.min_duration) &
                (filtered["duration"] <= self.max_duration)
            ]
        
        return filtered.reset_index(drop=True)
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get dataset item.
        
        Args:
            idx: Item index
            
        Returns:
            Dictionary containing audio features and labels
        """
        row = self.metadata.iloc[idx]
        
        # Load audio
        audio_path = self.data_dir / "wav" / row["path"]
        
        if audio_path.exists():
            waveform, sample_rate = self.audio_processor.load_audio(audio_path)
        else:
            # Generate synthetic audio if file doesn't exist
            waveform = self._generate_synthetic_audio(row["duration"])
            sample_rate = 16000
        
        # Apply augmentations for training
        if self.augment and self.split == "train":
            waveform = self.audio_processor.augment_audio(
                waveform,
                self.augmentations
            )
        
        # Preprocess audio
        waveform = self.audio_processor.preprocess(waveform)
        
        # Process with Wav2Vec2 processor if available
        if self.processor:
            inputs = self.processor(
                waveform,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
            
            # Tokenize text
            labels = self.processor.tokenizer(
                row["text"],
                return_tensors="pt",
                padding=True,
            ).input_ids
            
            return {
                "input_values": inputs.input_values.squeeze(0),
                "attention_mask": inputs.attention_mask.squeeze(0),
                "labels": labels.squeeze(0),
                "text": row["text"],
                "id": row["id"],
                "duration": row.get("duration", len(waveform) / sample_rate),
            }
        else:
            return {
                "waveform": waveform,
                "text": row["text"],
                "id": row["id"],
                "duration": row.get("duration", len(waveform) / sample_rate),
            }
    
    def _generate_synthetic_audio(self, duration: float) -> torch.Tensor:
        """Generate synthetic audio for testing."""
        import numpy as np
        
        # Generate synthetic speech-like audio
        sample_rate = 16000
        samples = int(duration * sample_rate)
        
        # Create a simple sine wave with some variation
        t = np.linspace(0, duration, samples)
        frequency = np.random.uniform(200, 400)  # Child-like pitch
        waveform = np.sin(2 * np.pi * frequency * t)
        
        # Add some noise
        noise = np.random.normal(0, 0.1, samples)
        waveform = waveform + noise
        
        # Normalize
        waveform = waveform / np.max(np.abs(waveform))
        
        return torch.from_numpy(waveform).float()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.
        
        Returns:
            Dictionary containing dataset statistics
        """
        stats = {
            "total_samples": len(self.metadata),
            "split": self.split,
        }
        
        if "duration" in self.metadata.columns:
            stats.update({
                "avg_duration": self.metadata["duration"].mean(),
                "min_duration": self.metadata["duration"].min(),
                "max_duration": self.metadata["duration"].max(),
            })
        
        if "speaker_id" in self.metadata.columns:
            stats["unique_speakers"] = self.metadata["speaker_id"].nunique()
        
        if "age_group" in self.metadata.columns:
            stats["age_groups"] = self.metadata["age_group"].value_counts().to_dict()
        
        return stats


class ChildSpeechDataModule:
    """Data module for child speech recognition.
    
    This class handles dataset creation, data loading, and preprocessing
    for training, validation, and testing.
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        processor: Optional[Wav2Vec2Processor] = None,
        audio_processor: Optional[AudioProcessor] = None,
        batch_size: int = 8,
        num_workers: int = 4,
        max_duration: float = 20.0,
        min_duration: float = 1.0,
        augment_train: bool = True,
        augmentations: Optional[List[str]] = None,
    ) -> None:
        """Initialize data module.
        
        Args:
            data_dir: Directory containing data
            processor: Wav2Vec2 processor
            audio_processor: Audio processor
            batch_size: Batch size for data loaders
            num_workers: Number of worker processes
            max_duration: Maximum audio duration
            min_duration: Minimum audio duration
            augment_train: Whether to augment training data
            augmentations: List of augmentations
        """
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.audio_processor = audio_processor
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_duration = max_duration
        self.min_duration = min_duration
        self.augment_train = augment_train
        self.augmentations = augmentations
        
        # Initialize datasets
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self) -> None:
        """Setup datasets."""
        self.train_dataset = ChildSpeechDataset(
            data_dir=self.data_dir,
            split="train",
            processor=self.processor,
            audio_processor=self.audio_processor,
            max_duration=self.max_duration,
            min_duration=self.min_duration,
            augment=self.augment_train,
            augmentations=self.augmentations,
        )
        
        self.val_dataset = ChildSpeechDataset(
            data_dir=self.data_dir,
            split="val",
            processor=self.processor,
            audio_processor=self.audio_processor,
            max_duration=self.max_duration,
            min_duration=self.min_duration,
            augment=False,
        )
        
        self.test_dataset = ChildSpeechDataset(
            data_dir=self.data_dir,
            split="test",
            processor=self.processor,
            audio_processor=self.audio_processor,
            max_duration=self.max_duration,
            min_duration=self.min_duration,
            augment=False,
        )
    
    def train_dataloader(self) -> DataLoader:
        """Get training data loader."""
        if self.train_dataset is None:
            self.setup()
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True,
        )
    
    def val_dataloader(self) -> DataLoader:
        """Get validation data loader."""
        if self.val_dataset is None:
            self.setup()
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True,
        )
    
    def test_dataloader(self) -> DataLoader:
        """Get test data loader."""
        if self.test_dataset is None:
            self.setup()
        
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True,
        )
    
    def _collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate function for batching."""
        # Pad sequences to same length
        input_values = torch.nn.utils.rnn.pad_sequence(
            [item["input_values"] for item in batch],
            batch_first=True,
            padding_value=0,
        )
        
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [item["attention_mask"] for item in batch],
            batch_first=True,
            padding_value=0,
        )
        
        labels = torch.nn.utils.rnn.pad_sequence(
            [item["labels"] for item in batch],
            batch_first=True,
            padding_value=-100,
        )
        
        return {
            "input_values": input_values,
            "attention_mask": attention_mask,
            "labels": labels,
            "texts": [item["text"] for item in batch],
            "ids": [item["id"] for item in batch],
            "durations": [item["duration"] for item in batch],
        }
    
    def get_dataset_stats(self) -> Dict[str, Any]:
        """Get statistics for all datasets.
        
        Returns:
            Dictionary containing statistics for all splits
        """
        if self.train_dataset is None:
            self.setup()
        
        return {
            "train": self.train_dataset.get_statistics(),
            "val": self.val_dataset.get_statistics(),
            "test": self.test_dataset.get_statistics(),
        }
