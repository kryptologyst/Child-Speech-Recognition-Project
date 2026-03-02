"""Child Speech Recognition package."""

__version__ = "1.0.0"
__author__ = "AI Research Team"
__email__ = "research@example.com"

from .models.asr import ChildSpeechRecognizer
from .data.dataset import ChildSpeechDataset, ChildSpeechDataModule
from .features.audio import AudioProcessor
from .losses.ctc import CTCLoss
from .metrics.asr import WER, CER, TokenAccuracy, LatencyMetric, ConfidenceCalibration
from .utils.device import get_device, get_device_info
from .utils.seeding import set_seed, get_random_state, set_random_state

__all__ = [
    "ChildSpeechRecognizer",
    "ChildSpeechDataset",
    "ChildSpeechDataModule",
    "AudioProcessor",
    "CTCLoss",
    "WER",
    "CER",
    "TokenAccuracy",
    "LatencyMetric",
    "ConfidenceCalibration",
    "get_device",
    "get_device_info",
    "set_seed",
    "get_random_state",
    "set_random_state",
]
