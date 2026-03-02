# Child Speech Recognition Project

## PRIVACY DISCLAIMER

**IMPORTANT: This is a research and educational demonstration project. This software is NOT intended for production use in biometric identification, voice cloning, or any form of personal identification systems.**

### Prohibited Uses:
- **Voice Cloning**: Do not use this software to clone or impersonate voices
- **Biometric Identification**: Do not use for identifying individuals in production systems
- **Surveillance**: Do not use for monitoring or tracking individuals
- **Deepfake Generation**: Do not use to create misleading or deceptive audio content

### Ethical Guidelines:
- This project is designed for research, education, and improving accessibility
- Always obtain proper consent when collecting or processing speech data
- Respect privacy rights and data protection regulations
- Use responsibly and in accordance with applicable laws and ethical standards

### Data Privacy:
- No raw personally identifiable information (PII) is logged or stored
- Optional de-identification of filenames and metadata
- All processing is done locally unless explicitly configured otherwise

**By using this software, you agree to use it responsibly and in accordance with these guidelines.**

---

## Overview

This project implements a modern child speech recognition system using transfer learning and state-of-the-art ASR techniques. It's specifically designed to handle the unique characteristics of children's speech, including higher pitch, different pronunciation patterns, and varying speech rates.

## Features

- **Modern ASR Models**: CTC/attention hybrid, Conformer, and Transformer-based architectures
- **Child Speech Adaptations**: Specialized preprocessing and augmentation for children's voices
- **Transfer Learning**: Fine-tuning pre-trained models on child speech data
- **Comprehensive Evaluation**: WER, CER, token accuracy, and latency metrics
- **Interactive Demo**: Streamlit/Gradio interface for real-time testing
- **Privacy-First**: No PII logging, optional de-identification
- **Reproducible**: Deterministic seeding, proper configuration management

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Child-Speech-Recognition-Project.git
cd Child-Speech-Recognition-Project

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Basic Usage

```python
from src.models.asr import ChildSpeechRecognizer
from src.data.dataset import ChildSpeechDataset

# Initialize the recognizer
recognizer = ChildSpeechRecognizer.from_pretrained("facebook/wav2vec2-large-960h")

# Load child speech data
dataset = ChildSpeechDataset("data/")

# Fine-tune on child speech
recognizer.fine_tune(dataset, epochs=5)

# Transcribe new audio
transcription = recognizer.transcribe("path/to/child_audio.wav")
print(f"Transcription: {transcription}")
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py

# Or launch Gradio demo
python demo/gradio_app.py
```

## Dataset Schema

The project expects data in the following structure:

```
data/
├── wav/                    # Audio files (WAV format, 16kHz recommended)
│   ├── train/
│   ├── val/
│   └── test/
└── meta.csv               # Metadata file with columns:
    ├── id                  # Unique identifier
    ├── path                # Relative path to audio file
    ├── sr                  # Sample rate
    ├── duration            # Duration in seconds
    ├── text                # Transcription text
    ├── speaker_id          # Speaker identifier
    ├── age_group           # Child age group (3-5, 6-8, 9-12, etc.)
    ├── split               # train/val/test
    └── language            # Language code (en, es, etc.)
```

## Training

### Configuration

Edit `configs/train.yaml` to customize training parameters:

```yaml
model:
  name: "wav2vec2-large-960h"
  freeze_feature_extractor: false
  
training:
  batch_size: 8
  learning_rate: 1e-5
  epochs: 10
  warmup_steps: 500
  
data:
  sample_rate: 16000
  max_duration: 20.0
  min_duration: 1.0
  
augmentation:
  speed_perturb: true
  pitch_perturb: true
  noise_augment: true
  spec_augment: true
```

### Training Commands

```bash
# Train with default config
python scripts/train.py

# Train with custom config
python scripts/train.py --config configs/custom_train.yaml

# Resume from checkpoint
python scripts/train.py --resume checkpoints/latest.ckpt
```

## Evaluation

### Run Evaluation

```bash
# Evaluate on test set
python scripts/evaluate.py --checkpoint checkpoints/best.ckpt

# Evaluate with specific metrics
python scripts/evaluate.py --metrics wer cer token_accuracy latency
```

### Metrics

- **WER (Word Error Rate)**: Percentage of word-level errors
- **CER (Character Error Rate)**: Percentage of character-level errors  
- **Token Accuracy**: Percentage of correctly predicted tokens
- **Latency**: Real-time factor and processing time
- **Confidence Calibration**: Reliability of model confidence scores

## Model Architecture

The project supports multiple ASR architectures optimized for child speech:

1. **Wav2Vec2-based**: Pre-trained transformer with CTC head
2. **Conformer**: Convolution-augmented transformer
3. **CTC/Attention Hybrid**: Combined CTC and attention mechanisms
4. **Child-Specific Adaptations**: 
   - Higher frequency emphasis
   - Pitch normalization
   - Speed perturbation
   - Child-specific vocabulary

## Advanced Features

### Language Model Fusion

```python
# Shallow fusion with n-gram LM
recognizer.set_language_model("path/to/child_lm.arpa")

# Transformer LM fusion
recognizer.set_transformer_lm("path/to/transformer_lm")
```

### Streaming Recognition

```python
# Real-time streaming
stream = recognizer.create_stream()
for audio_chunk in audio_stream:
    partial_result = stream.process_chunk(audio_chunk)
    print(f"Partial: {partial_result}")
```

### Multi-language Support

```python
# Multi-language child speech recognition
recognizer = ChildSpeechRecognizer.from_multilingual("facebook/wav2vec2-large-960h-lv60")
recognizer.set_language("en")  # or "es", "fr", etc.
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest`
6. Format code: `black src tests`
7. Lint code: `ruff check src tests`
8. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{child_speech_recognition,
  title={Child Speech Recognition},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Child-Speech-Recognition-Project}
}
```

## Acknowledgments

- Hugging Face Transformers for pre-trained models
- Mozilla Common Voice for open speech datasets
- The speech recognition research community
- Child speech research initiatives

## Support

For questions and support:
- Open an issue on GitHub
- Check the documentation
- Review the examples in `notebooks/`

---

**Remember: Use this software responsibly and in accordance with the privacy guidelines outlined above.**
# Child-Speech-Recognition-Project
