"""Training script for child speech recognition."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from transformers import Wav2Vec2Processor

from src.models.asr import ChildSpeechRecognizer
from src.data.dataset import ChildSpeechDataModule
from src.features.audio import AudioProcessor
from src.losses.ctc import CTCLoss
from src.metrics.asr import WER, CER, TokenAccuracy
from src.utils.device import get_device, get_device_info
from src.utils.seeding import set_seed

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """Trainer class for child speech recognition."""
    
    def __init__(
        self,
        config: Dict[str, Any],
        resume_from: Optional[str] = None,
    ) -> None:
        """Initialize trainer.
        
        Args:
            config: Training configuration
            resume_from: Path to checkpoint to resume from
        """
        self.config = config
        
        # Set random seed
        set_seed(config.get("seed", 42))
        
        # Setup device
        self.device = get_device()
        logger.info(f"Using device: {self.device}")
        logger.info(f"Device info: {get_device_info()}")
        
        # Initialize components
        self._setup_components()
        
        # Load checkpoint if resuming
        if resume_from:
            self._load_checkpoint(resume_from)
    
    def _setup_components(self) -> None:
        """Setup training components."""
        # Initialize processor
        self.processor = Wav2Vec2Processor.from_pretrained(
            self.config["model"]["name"]
        )
        
        # Initialize model
        self.model = ChildSpeechRecognizer(
            model_name=self.config["model"]["name"],
            freeze_feature_extractor=self.config["model"]["freeze_feature_extractor"],
            child_adaptations=self.config["model"]["child_adaptations"],
            device=self.device,
        )
        
        # Initialize audio processor
        self.audio_processor = AudioProcessor(
            sample_rate=self.config["data"]["sample_rate"],
            n_fft=self.config["audio"]["n_fft"],
            hop_length=self.config["audio"]["hop_length"],
            n_mels=self.config["audio"]["n_mels"],
            preemphasis=self.config["audio"]["preemphasis"],
            normalize=self.config["audio"]["normalize"],
        )
        
        # Initialize data module
        self.data_module = ChildSpeechDataModule(
            data_dir=self.config["data"]["data_dir"],
            processor=self.processor,
            audio_processor=self.audio_processor,
            batch_size=self.config["training"]["batch_size"],
            num_workers=self.config["data"]["num_workers"],
            max_duration=self.config["data"]["max_duration"],
            min_duration=self.config["data"]["min_duration"],
            augment_train=self.config["augmentation"]["enabled"],
            augmentations=self._get_augmentations(),
        )
        
        # Initialize loss function
        self.criterion = CTCLoss()
        
        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"]["weight_decay"],
        )
        
        # Initialize scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config["training"]["epochs"],
            eta_min=self.config["training"]["learning_rate"] * 0.1,
        )
        
        # Initialize metrics
        self.wer_metric = WER()
        self.cer_metric = CER()
        self.token_acc_metric = TokenAccuracy()
        
        logger.info("Training components initialized")
    
    def _get_augmentations(self) -> list[str]:
        """Get list of augmentations to apply."""
        augments = []
        aug_config = self.config["augmentation"]
        
        if aug_config.get("speed_perturb", False):
            augments.append("speed")
        if aug_config.get("pitch_perturb", False):
            augments.append("pitch")
        if aug_config.get("noise_augment", False):
            augments.append("noise")
        if aug_config.get("reverb_augment", False):
            augments.append("reverb")
        
        return augments
    
    def train(self) -> Dict[str, Any]:
        """Train the model.
        
        Returns:
            Training history
        """
        logger.info("Starting training")
        
        # Setup data loaders
        train_loader = self.data_module.train_dataloader()
        val_loader = self.data_module.val_dataloader()
        
        # Training history
        history = {
            "train_loss": [],
            "val_loss": [],
            "wer": [],
            "cer": [],
            "token_accuracy": [],
            "learning_rate": [],
        }
        
        best_val_wer = float('inf')
        
        for epoch in range(self.config["training"]["epochs"]):
            # Training epoch
            train_loss = self._train_epoch(train_loader, epoch)
            
            # Validation epoch
            val_metrics = self._validate_epoch(val_loader, epoch)
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])
            history["wer"].append(val_metrics["wer"])
            history["cer"].append(val_metrics["cer"])
            history["token_accuracy"].append(val_metrics["token_accuracy"])
            history["learning_rate"].append(current_lr)
            
            # Log metrics
            logger.info(
                f"Epoch {epoch+1}/{self.config['training']['epochs']}: "
                f"Train Loss: {train_loss:.4f}, "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"WER: {val_metrics['wer']:.4f}, "
                f"CER: {val_metrics['cer']:.4f}, "
                f"Token Acc: {val_metrics['token_accuracy']:.4f}, "
                f"LR: {current_lr:.2e}"
            )
            
            # Save checkpoint if best
            if val_metrics["wer"] < best_val_wer:
                best_val_wer = val_metrics["wer"]
                self._save_checkpoint(
                    f"checkpoints/best_epoch_{epoch+1}.ckpt",
                    epoch,
                    val_metrics,
                )
            
            # Save last checkpoint
            self._save_checkpoint(
                f"checkpoints/last_epoch_{epoch+1}.ckpt",
                epoch,
                val_metrics,
            )
        
        logger.info("Training completed")
        return history
    
    def _train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        epoch: int,
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            outputs = self.model(
                input_values=batch["input_values"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config["training"]["gradient_clip_val"]
            )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Log progress
            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}, Batch {batch_idx}/{len(train_loader)}, "
                    f"Loss: {loss.item():.4f}"
                )
        
        return total_loss / num_batches
    
    def _validate_epoch(
        self,
        val_loader: torch.utils.data.DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_references = []
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                outputs = self.model(
                    input_values=batch["input_values"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                
                total_loss += outputs.loss.item()
                
                # Get predictions
                predicted_ids = torch.argmax(outputs.logits, dim=-1)
                predictions = [
                    self.processor.decode(pred_id)
                    for pred_id in predicted_ids
                ]
                references = batch["texts"]
                
                all_predictions.extend(predictions)
                all_references.extend(references)
                num_batches += 1
        
        # Compute metrics
        avg_loss = total_loss / num_batches
        wer = self.wer_metric(all_predictions, all_references)
        cer = self.cer_metric(all_predictions, all_references)
        token_acc = self.token_acc_metric(all_predictions, all_references)
        
        return {
            "loss": avg_loss,
            "wer": wer,
            "cer": cer,
            "token_accuracy": token_acc,
        }
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device."""
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
    
    def _save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config,
            "metrics": metrics,
        }
        
        # Create directory if it doesn't exist
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
    
    def _load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        logger.info(f"Loaded checkpoint from {path}")
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on test set."""
        logger.info("Starting evaluation")
        
        test_loader = self.data_module.test_dataloader()
        
        # Use model's evaluate method
        results = self.model.evaluate(test_loader)
        
        logger.info(f"Evaluation results: {results}")
        return results


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train child speech recognition model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = OmegaConf.load(args.config)
    
    # Initialize trainer
    trainer = Trainer(config, resume_from=args.resume)
    
    # Train model
    history = trainer.train()
    
    # Evaluate model
    test_results = trainer.evaluate()
    
    logger.info("Training and evaluation completed")


if __name__ == "__main__":
    main()
