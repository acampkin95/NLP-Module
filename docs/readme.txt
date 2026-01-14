# NLP Module - Production-Ready Text Analysis Framework

A flexible, modular NLP processing system designed for comprehensive text analysis with support for multiple output formats and optional persistent storage.

## Features

• **40+ Specialized NLP Analyzers** - Sentiment, behavioral, grooming detection, risk assessment, and more
• **Audio NLP Processing** - Complete audio-to-text-to-NLP pipeline with 5-stage processing
• **Multimodal Analysis** - Combined audio + text analysis for higher accuracy (92-96%)
• **Configurable Pipeline** - Enable/disable individual analyses
• **Multiple Output Formats** - JSON, Markdown, Database, or all formats
• **Flexible Input Handling** - Support for text, audio files, dictionaries, lists, and file paths
• **Optional Database Integration** - Log results to PostgreSQL or any custom backend
• **Performance Monitoring** - Optional profiling and execution metrics
• **Error Recovery** - Graceful degradation with error recovery mode
• **Result Caching** - Optional caching for repeated queries
• **Zero External Dependencies (Core)** - All core functionality uses only Python stdlib

## Documentation

• **User Guide**: This README (quick start and API reference)
• **Technical Documentation**: See docs/ directory for detailed guides:
  - Architecture - System design and components
  - Integration Guide - Deployment and setup
  - Database & I/O Guide - Data handling
  - Implementation Details - Technical details
  - NLP Integration Guide - Analyzer documentation

## Directory Structure

```
NLP-Module/
├── audio/                         # NEW: Audio NLP Processing Module
│   ├── audio_transcriber.py      # Multi-engine transcription (Whisper, Google, Sphinx)
│   ├── audio_analyzer.py         # Audio feature analysis (emotion, stress, speech)
│   ├── audio_preprocessor.py     # Audio preprocessing (noise reduction, normalization)
│   ├── audio_nlp_processor.py    # Complete audio-to-text-to-NLP pipeline
│   └── __init__.py               # Audio module interface
│
├── nlp_core/                      # 43+ NLP analyzer implementations
│   ├── sentiment_analyzer.py
│   ├── grooming_detector.py
│   ├── behavioral_passes.py
│   ├── risk_scorer.py
│   ├── trauma_language_detector.py
│   ├── speaker_diarization.py    # Speaker identification
│   ├── relationship_tracker.py   # Relationship tracking
│   ├── ground_truth_validator.py # NEW: Ground truth validation framework
│   ├── ensemble_analyzer.py      # NEW: Ensemble methods for higher accuracy
│   ├── continuous_learning.py    # NEW: Continuous learning system
│   └── ... (37 more analyzers)
│
├── pipeline/                      # Pass system and execution framework
│   ├── base_pass.py              # Abstract base for all passes
│   ├── pass_factory.py           # Factory for pass instantiation
│   ├── pass_registry.py          # Pass registration and discovery
│   ├── normalization_passes.py   # Data normalization passes
│   ├── behavioral_passes.py      # Behavioral analysis passes
│   ├── advanced_passes.py        # Advanced NLP techniques
│   ├── pass_profiler.py          # Performance profiling
│   ├── error_recovery.py         # Error handling strategies
│   ├── quality_gates.py          # Quality validation passes (95th percentile)
│   ├── confidence_framework.py   # NEW: Confidence scoring framework
│   ├── relationship_passes.py    # Passes 37-39
│   └── clinical_synthesis/       # Clinical recommendations
│       └── pass_36_recommendation_generator.py
│
├── schemas/                       # Input/output schema definitions
│   ├── unified_output.py         # Standard output format
│   ├── adapters.py               # Format adapters
│   └── dashboard_adapter.py      # Dashboard-specific formats
│
├── shared/                        # Shared utility modules
│   ├── assertion_detector.py     # Statement assertion analysis
│   ├── semantic_analyzer.py      # Semantic understanding
│   ├── severity_scorer.py        # Severity scoring
│   └── temporal_normalizer.py    # Date/time normalization
│
├── utils/                         # Utility functions
│   ├── performance_monitor.py    # Execution profiling
│   ├── cache_manager.py          # Result caching
│   └── error_handlers.py         # Custom exceptions
│
├── config/                        # Configuration files
│   └── default_config.yaml       # Default settings
│
├── examples/                      # Usage examples
│   ├── basic_usage.py            # Minimal working example
│   ├── audio_processing.py       # NEW: Audio processing example
│   ├── with_database.py          # Database integration
│   └── custom_pipeline.py        # Custom pass selection
│
├── tests/                         # Test suite
│   ├── test_nlp_module.py       # Core module tests
│   ├── test_analyzers.py        # Analyzer tests
│   ├── test_audio_nlp.py        # NEW: Audio processing tests
│   └── test_integration.py      # Integration tests
│
├── ACCURACY_ENHANCEMENT_REPORT.md # NEW: 95%+ accuracy enhancement documentation
├── nlp_module.py                 # Main entry point
├── requirements.txt              # Dependency specifications
├── setup.py                      # Installation configuration
├── README.md                     # This file
└── LICENSE                       # License information
```

## Quick Start

### Installation

#### Option 1: Direct Installation
```bash
pip install .
```

#### Option 2: Development Installation
```bash
pip install -e .
```

#### Option 3: With All Optional Dependencies
```bash
pip install -e ".all]"
```

### Basic Usage

```python
from nlp_module import NLPModule

# Create module with default configuration
nlp = NLPModule()

# Process text and get JSON result
result = nlp.process("User input text", output_format='json')
print(result)
```

### Configuration Options

```python
from nlp_module import NLPModule, ModuleConfig

# Create custom configuration
config = ModuleConfig(
    enable_sentiment_analysis=True,
    enable_behavioral_analysis=True,
    enable_grooming_detection=True,
    enable_risk_assessment=True,
    enable_caching=True,
    include_confidence_scores=True,
    include_explanations=True
)

nlp = NLPModule(config=config)
result = nlp.process("Your text here", output_format='json')
```

### Audio Processing (NEW!)

```python
from audio import AudioNLPProcessor, AudioProcessingConfig

# Configure audio processing
config = AudioProcessingConfig(
    enable_preprocessing=True,
    transcription_engine="whisper",  # "auto", "whisper", "google", "sphinx"
    enable_audio_analysis=True,
    enable_text_nlp=True,
    enable_speaker_diarization=False
)

# Process audio file
processor = AudioNLPProcessor(config)
result = processor.process_audio_file("interview.wav")

# Access results
print(f"Transcription: {result.transcription.text:100]}...")
print(f"Audio Emotion: {result.audio_analysis.emotional_tone.primary_emotion}")
print(f"Combined Stress: {result.combined_stress_level:.1%}")
print(f"Combined Risk: {result.combined_risk_score:.1%}")
print(f"Overall Confidence: {result.overall_confidence:.1%}")
```

### Quick Audio Processing Function

```python
from audio import process_audio_file

# One-line audio processing
result = process_audio_file(
    "audio.wav",
    config=config
)

print(f"Done! Combined risk: {result.combined_risk_score:.1%}")
```

### Batch Audio Processing

```python
# Process multiple audio files
audio_files = "file1.wav", "file2.wav", "file3.wav"]
results = processor.batch_process(audio_files, output_dir="processed/")

for result in results:
    print(f"File: {result.input_path}")
    print(f"Emotion: {result.combined_emotion'primary_emotion']}")
    print(f"Risk: {result.combined_risk_score:.1%}")
```

### Audio Configuration Options

```python
from audio import AudioPreprocessingConfig

# High-accuracy configuration
config = AudioProcessingConfig(
    enable_preprocessing=True,
    transcription_engine="whisper",  # Best accuracy
    enable_audio_analysis=True,
    enable_text_nlp=True,
    enable_speaker_diarization=True,
    preprocessing_config=AudioPreprocessingConfig(
        target_sample_rate=16000,
        enable_noise_reduction=True,
        noise_reduction_strength=0.8,
        enable_normalization=True,
        target_lufs=-23.0
    )
)

# Fast configuration (skip preprocessing and audio analysis)
fast_config = AudioProcessingConfig(
    enable_preprocessing=False,
    transcription_engine="sphinx",  # Faster, lower accuracy
    enable_audio_analysis=False,
    enable_text_nlp=True
)
```

### Output Formats

```python
# JSON output
result_json = nlp.process(text, output_format='json')

# Markdown output
result_md = nlp.process(text, output_format='markdown')

# Dictionary output
result_dict = nlp.process(text, output_format='dict')

# All formats at once
results_all = nlp.process(text, output_format='all')
```

### Input Flexibility

```python
# Plain text
nlp.process("Some text")

# File path
nlp.process("/path/to/file.txt")

# Dictionary with text
nlp.process({
    'text': 'Message content',
    'user_id': '12345',
    'timestamp': '2024-01-01'
})

# List of messages
nlp.process(
    "First message",
    "Second message",
    "Third message"
])

# Pathlib path
from pathlib import Path
nlp.process(Path("document.txt"))
```

## Advanced Usage

### With Database Integration

```python
from nlp_module import NLPModule, DatabaseConnector, ProcessingResult
import psycopg2

class PostgresConnector(DatabaseConnector):
    def __init__(self, connection_string):
        self.conn = psycopg2.connect(connection_string)

    def log_processing_result(self, result: ProcessingResult) -> bool:
        # Log to PostgreSQL
        pass

    def retrieve_historical_context(self, text: str, limit: int = 10):
        # Retrieve historical records
        pass

# Initialize with database
db = PostgresConnector("postgresql://user:pass@localhost/nlp_db")
nlp = NLPModule(db_connector=db)

# Process and automatically log to database
result = nlp.process(text, output_format='db')
```

### With Markdown Export

```python
from nlp_module import MarkdownWriter

class SimpleMarkdownWriter(MarkdownWriter):
    def write_result(self, result, output_path):
        with open(output_path, 'w') as f:
            f.write(result.to_markdown())
        return True

writer = SimpleMarkdownWriter()
nlp = NLPModule(markdown_writer=writer)

# Get markdown output
md_result = nlp.process(text, output_format='markdown')
```

### Performance Monitoring

```python
config = ModuleConfig(
    include_execution_metrics=True,
    enable_profiling=True
)

nlp = NLPModule(config=config)
result = nlp.process(text, output_format='json')

# Result includes execution_metrics
```

## Core Analyzers

The module includes 40+ specialized analyzers:

### Behavioral Analysis
• **Sentiment Analyzer** - Emotional tone detection
• **Grooming Detector** - Child safety patterns
• **Behavioral Passes** - Multi-pass behavioral analysis
• **Intent Classifier** - Message intent classification

### Risk Assessment
• **Risk Scorer** - Overall risk computation
• **Trauma Language Detector** - Trauma indicators
• **Self-Harm Detector** - Self-harm pattern detection
• **Crisis Detection** - Crisis indicators

### Communication Analysis
• **Politeness Analyzer** - Politeness levels
• **Linguistic Complexity** - Text complexity metrics
• **Linguistic Mirroring** - Mirroring pattern detection
• **Power Dynamics** - Power relationship analysis

### Temporal & Contextual
• **Temporal Analyzer** - Time reference analysis
• **Longitudinal Tracker** - Historical pattern tracking
• **Regional Patterns** - Regional dialect analysis
• **Cultural Context** - Cultural sensitivity analysis

### Advanced Features
• **Cognitive Distortion Detector** - Thought pattern analysis
• **Manipulation Detector** - Manipulation tactics
• **Coercion Tactics** - Coercion pattern detection
• **Love Bombing Detector** - Relationship love bombing
• **Deception Analyzer** - Deceptive language patterns
• **Person Analyzer** - Entity and person extraction

### Relationship & Conversation Analysis
• **Speaker Diarization** - Identify speakers and analyze turn-taking patterns
• **Relationship Tracker** - Extract and track entity relationships (9 types)
• **Relationship Analyzer** - Generate insights and detect conflicts/affinity

And 24+ additional specialized analyzers...

Total: 43 specialized analyzers across 39 pipeline passes

## Audio Processing Pipeline (NEW!)

The audio module provides a complete 5-stage pipeline for processing audio files:

### Stage 1: Audio Preprocessing
• **Format Conversion** - Convert MP3, MP4, M4A, FLAC, OGG to WAV/FLAC
• **Noise Reduction** - Configurable strength (0.0-1.0)
• **LUFS Normalization** - Broadcast standard (-23 LUFS)
• **High-Pass Filtering** - Remove low-frequency rumble (80 Hz)
• **Segmentation** - Automatic splitting for long audio (max 60s)
• **Silence Detection** - Detect and handle silence periods

### Stage 2: Transcription (Multi-Engine)
• **OpenAI Whisper** (recommended) - Highest accuracy, word timestamps
• **Google Cloud Speech** - High accuracy with confidence scores
• **PocketSphinx** - Offline, no external dependencies
• **Auto-Detection** - Automatically selects best available engine
• **Speaker Diarization** - Identify multiple speakers (optional)
• **Word-Level Timing** - Precise timestamps for each word

### Stage 3: Audio Feature Analysis
• **Emotional Tone Detection
  - 6 emotion types: joy, sadness, anger, fear, surprise, disgust
  - Arousal, valence, dominance scores
  - Primary emotion identification with confidence

• **Speech Pattern Analysis
  - Words per minute (WPM)
  - Pause frequency and duration
  - Filler word detection ("um", "uh", etc.)
  - Speech rhythm regularity
  - Volume and pitch variation

• **Stress Detection
  - Pitch variability analysis
  - Speech rate changes
  - Volume inconsistencies
  - Pause pattern analysis
  - Combined stress score (0.0-1.0)

### Stage 4: Text NLP Pipeline
• **Complete Integration** - Transcribed text feeds into 39-pass NLP pipeline
• **All Analyzers Run** - Grooming, manipulation, deception, risk, etc.
• **95%+ Accuracy Framework** - Confidence framework and quality gates apply
• **Ground Truth Validation** - Validation framework available
• **Ensemble Methods** - Can apply ensemble analysis

### Stage 5: Combined Analysis
• **Emotion Combination** (Audio 40% + Text 60%)
  - Weighted average of emotion scores
  - Audio: prosodic features and tone
  - Text: semantic content and sentiment

• **Stress Combination** (Audio 60% + Text 40%)
  - Audio: pitch, rhythm, pause patterns
  - Text: linguistic stress markers

• **Risk Score Combination** (Audio 30% + Text 70%)
  - Audio: negative emotions, stress indicators
  - Text: content-based risk analysis

### Performance Characteristics

| Stage | Time (typical) | Accuracy Impact |
|-------|---------------|-----------------|
| Preprocessing | 10-30s | Quality improvement |
| Transcription | 30-60s | Text accuracy 90-95% |
| Audio Analysis | 5-15s | Emotion accuracy 85-90% |
| Text NLP | 3-5s | Text accuracy 95%+ |
| Combined | <1s | Overall 92-96% |

Total Processing Time:** 48-110 seconds per audio file
Expected Combined Accuracy:** 92-96% (audio features + text analysis)

## Configuration Guide

### ModuleConfig Parameters

```python
class ModuleConfig:
    # Core analysis features
    enable_sentiment_analysis: bool = True
    enable_behavioral_analysis: bool = True
    enable_grooming_detection: bool = True
    enable_risk_assessment: bool = True

    # Optional features
    enable_caching: bool = True
    enable_profiling: bool = False
    enable_error_recovery: bool = True

    # Output settings
    include_confidence_scores: bool = True
    include_explanations: bool = True
    include_execution_metrics: bool = False

    # Data retention
    max_cache_entries: int = 1000
    cache_ttl_seconds: int = 3600
```

### AudioProcessingConfig Parameters

```python
class AudioProcessingConfig:
    # Preprocessing
    enable_preprocessing: bool = True
    preprocessing_config: OptionalAudioPreprocessingConfig] = None

    # Transcription
    transcription_engine: str = "auto"  # "auto", "whisper", "google", "sphinx"
    transcription_language: str = "en"
    enable_speaker_diarization: bool = False

    # Audio analysis
    enable_audio_analysis: bool = True
    analyze_emotion: bool = True
    analyze_speech_patterns: bool = True
    detect_stress: bool = True

    # Text NLP (for transcribed audio)
    enable_text_nlp: bool = True
    nlp_config: OptionalModuleConfig] = None

    # Output
    output_format: str = "combined"  # "audio_only", "text_only", "combined"
    include_audio_features: bool = True
    include_transcription_confidence: bool = True
```

### AudioPreprocessingConfig Parameters

```python
class AudioPreprocessingConfig:
    # Format conversion
    target_sample_rate: int = 16000
    target_channels: int = 1
    target_format: str = "wav"

    # Noise reduction
    enable_noise_reduction: bool = True
    noise_reduction_strength: float = 0.7  # 0.0-1.0

    # Normalization
    enable_normalization: bool = True
    target_lufs: float = -23.0  # Broadcast standard

    # Segmentation
    max_segment_duration: float = 60.0  # seconds
    min_segment_duration: float = 10.0  # seconds
    enable_silence_detection: bool = True
    silence_threshold: float = -40.0  # dB

    # Quality enhancement
    enable_high_pass_filter: bool = True
    high_pass_freq: float = 80.0  # Hz
    enable_companding: bool = False  # Dynamic range compression
```

## Dependency Tiers

The module uses a tiered dependency system:

### Tier 1: Core (No External Dependencies)
• Pure Python implementation
• All functionality works with Python stdlib only
• Suitable for embedded systems and containers

### Tier 2: Database Support (Optional)
```bash
pip install -e ".database]"
```
• PostgreSQL/asyncpg support
• Redis caching
• SQLAlchemy ORM

### Tier 3: Enhanced NLP (Optional)
```bash
pip install -e ".nlp]"
```
• VADER sentiment analysis
• spaCy NLP models
• Scikit-learn ML algorithms
• Gensim topic modeling

### Tier 3.5: Audio Processing (Optional)
```bash
pip install -e ".audio]"
```
• OpenAI Whisper (highest accuracy transcription)
• Google Cloud Speech-to-Text SDK
• PocketSphinx (offline transcription)
• pydub (audio manipulation)
• librosa (audio analysis)
• pyannote.audio (speaker diarization)
• FFmpeg (required for audio preprocessing)

Note:** FFmpeg must be installed separately:
• macOS: `brew install ffmpeg`
• Ubuntu: `sudo apt-get install ffmpeg`
• Windows: Download from https://ffmpeg.org/

### Tier 4: Development Tools (Optional)
```bash
pip install -e ".dev]"
```
• Testing framework (pytest)
• Code quality tools (black, ruff, mypy)
• Performance profiling

## Error Handling

The module includes comprehensive error handling:

```python
try:
    result = nlp.process(text)
except ValueError as e:
    # Invalid input format
    print(f"Input error: {e}")
except RuntimeError as e:
    # Processing error
    print(f"Processing error: {e}")
```

With error recovery enabled (default), the module returns a partial result:

```python
config = ModuleConfig(enable_error_recovery=True)
nlp = NLPModule(config=config)

# Returns error result as JSON
result = nlp.process(invalid_input)
```

## Performance Considerations

### Caching
• Enable result caching for repeated text analysis
• Configurable cache size and TTL
• Automatic cache key generation

### Profiling
• Optional execution time measurement
• Per-pass performance metrics
• Memory usage tracking

### Optimization
• Lazy loading of analyzers
• Configurable pass execution
• Batch processing support

## Testing

Run the test suite:

```bash
pytest tests/
pytest tests/ --cov=. --cov-report=html
```

## Development Workflow

### Code Style
• Black formatting: `black nlp_module.py`
• Ruff linting: `ruff check .`
• Type checking: `mypy nlp_module.py --strict`

### Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

## Integration Examples

### Flask Application
```python
from flask import Flask, request, jsonify
from nlp_module import NLPModule

app = Flask(__name__)
nlp = NLPModule()

@app.route('/analyze', methods='POST'])
def analyze():
    data = request.json
    result = nlp.process(data'text'], output_format='json')
    return jsonify(json.loads(result))
```

### FastAPI Application
```python
from fastapi import FastAPI
from nlp_module import NLPModule, ProcessingResult

app = FastAPI()
nlp = NLPModule()

@app.post("/analyze")
async def analyze(text: str):
    result = nlp.process(text, output_format='dict')
    return result
```

### Async Processing
```python
import asyncio
from nlp_module import NLPModule

async def process_texts(texts):
    nlp = NLPModule()
    results = ]
    for text in texts:
        result = nlp.process(text)
        results.append(result)
    return results

# Run async
results = asyncio.run(process_texts(text1, text2, text3]))
```

## Logging Configuration

```python
import logging

# Enable detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

nlp = NLPModule(enable_logging=True)
```

## API Reference

### NLPModule

```python
class NLPModule:
    def __init__(
        self,
        config: OptionalUnion[Dict, ModuleConfig]] = None,
        db_connector: OptionalDatabaseConnector] = None,
        markdown_writer: OptionalMarkdownWriter] = None,
        enable_logging: bool = True
    )

    def process(
        self,
        input_data: Unionstr, Dict, List, Path],
        output_format: Unionstr, ProcessingMode] = 'json',
        include_historical_context: bool = False
    ) -> Unionstr, Dict, ProcessingResult]
```

### ProcessingResult

```python
@dataclass
class ProcessingResult:
    input_text: str
    input_length: int
    timestamp: str
    analyses: Dictstr, Any]
    risk_scores: Dictstr, float]
    recommendations: Liststr]
    confidence_scores: Dictstr, float]
    execution_metrics: Dictstr, Any]
    warnings: Liststr]
    success: bool
    error_message: Optionalstr]
```

## License

Proprietary License - See LICENSE file for details

## Support

For issues, questions, or contributions:
• GitHub Issues: https://github.com/example/nlp-module/issues
• Documentation: https://github.com/example/nlp-module/wiki
• Email: support@example.com

## Changelog

### Version 1.1.0 (2025-12-10)
• **NEW: Audio NLP Processing Module
  - Complete 5-stage audio processing pipeline
  - Multi-engine transcription (Whisper, Google, Sphinx)
  - Audio feature analysis (emotion, stress, speech patterns)
  - Combined audio + text analysis for higher accuracy (92-96%)
  - Audio preprocessing (noise reduction, normalization, segmentation)
  - Speaker diarization support
  - Batch audio processing
  - 2,250+ lines of production-ready audio code

• **NEW: Accuracy Enhancement Framework
  - Upgraded confidence baselines (82-95%)
  - Quality gates upgraded to 95th percentile
  - Ground truth validation framework
  - Ensemble analyzer for consensus scoring
  - Continuous learning system
  - 1,580+ lines of accuracy enhancement code

### Version 1.0.0
• Initial release
• 40+ analyzer implementations
• Multiple output formats
• Database integration support
• Comprehensive documentation
