"""Evaluation script for child speech recognition."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import torch
from omegaconf import OmegaConf

from src.models.asr import ChildSpeechRecognizer
from src.data.dataset import ChildSpeechDataModule
from src.features.audio import AudioProcessor
from src.utils.device import get_device
from src.utils.seeding import set_seed

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def evaluate_model(
    checkpoint_path: str,
    config_path: str = "configs/train.yaml",
    output_dir: str = "evaluation_results",
) -> Dict[str, Any]:
    """Evaluate a trained model.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to config file
        output_dir: Directory to save results
        
    Returns:
        Evaluation results
    """
    # Load configuration
    config = OmegaConf.load(config_path)
    
    # Set random seed
    set_seed(config.get("seed", 42))
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model
    model = ChildSpeechRecognizer(
        model_name=checkpoint["config"]["model"]["name"],
        freeze_feature_extractor=checkpoint["config"]["model"]["freeze_feature_extractor"],
        child_adaptations=checkpoint["config"]["model"]["child_adaptations"],
        device=device,
    )
    
    # Load model weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    
    # Initialize data module
    data_module = ChildSpeechDataModule(
        data_dir=config["data"]["data_dir"],
        batch_size=config["training"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        max_duration=config["data"]["max_duration"],
        min_duration=config["data"]["min_duration"],
        augment_train=False,
    )
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_results = model.evaluate(
        data_module.test_dataloader(),
        metrics=config["evaluation"]["metrics"]
    )
    
    # Evaluate on validation set
    logger.info("Evaluating on validation set...")
    val_results = model.evaluate(
        data_module.val_dataloader(),
        metrics=config["evaluation"]["metrics"]
    )
    
    # Compile results
    results = {
        "checkpoint_path": checkpoint_path,
        "epoch": checkpoint["epoch"],
        "test_results": test_results,
        "val_results": val_results,
        "config": checkpoint["config"],
    }
    
    # Save results
    output_path = Path(output_dir) / "evaluation_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Results saved to {output_path}")
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {checkpoint['epoch']}")
    print("\nTest Set Results:")
    for metric, value in test_results.items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print("\nValidation Set Results:")
    for metric, value in val_results.items():
        print(f"  {metric.upper()}: {value:.4f}")
    print("="*50)
    
    return results


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate child speech recognition model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results",
        help="Directory to save results"
    )
    
    args = parser.parse_args()
    
    # Evaluate model
    results = evaluate_model(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    
    logger.info("Evaluation completed")


if __name__ == "__main__":
    main()
