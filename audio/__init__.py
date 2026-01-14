#!/usr/bin/env python3
"""
Enhanced Audio Processing Module v2.0

Comprehensive audio NLP processing with:
- Advanced preprocessing with multi-stage noise reduction
- Multi-engine transcription with confidence calibration
- Speaker diarization and identification
- Speaker-aware emotional and behavioral analysis
- Conversation flow and turn-taking analysis
- Speaker-specific NLP processing

Integrates seamlessly with text-based NLP pipeline.

Author: NLP Module - Enhanced Audio Processing System v2.0
"""

from .audio_transcriber import (
    AudioTranscriber,
    TranscriptionResult,
    TranscriptionConfig,
    WordResult,
    SegmentResult,
    transcribe_audio_file
)
from .audio_analyzer import (
    AudioAnalyzer,
    AudioAnalysisResult,
    SpeakerAnalysis,
    SpeakerComparison,
    EmotionalTone,
    SpeechPatterns,
    AudioFeature
)
from .audio_preprocessor import (
    AudioPreprocessor,
    AudioPreprocessingConfig,
    AudioQualityMetrics,
    ProcessingStage,
    preprocess_audio_file
)
from .speaker_diarization import (
    SpeakerDiarizer,
    DiarizationResult,
    SpeakerSegment,
    SpeakerProfile,
    diarize_audio_file
)
from .conversation_analyzer import (
    ConversationAnalyzer,
    ConversationAnalysisResult,
    Turn,
    Interaction,
    ConversationDynamics,
    analyze_conversation
)
from .audio_nlp_processor import (
    AudioNLPProcessor,
    AudioProcessingConfig,
    AudioNLPResult,
    process_audio_file
)

__all__ = [
    # Transcription
    "AudioTranscriber",
    "TranscriptionResult",
    "TranscriptionConfig",
    "WordResult",
    "SegmentResult",
    "transcribe_audio_file",
    # Analysis
    "AudioAnalyzer",
    "AudioAnalysisResult",
    "SpeakerAnalysis",
    "SpeakerComparison",
    "EmotionalTone",
    "SpeechPatterns",
    "AudioFeature",
    # Preprocessing
    "AudioPreprocessor",
    "AudioPreprocessingConfig",
    "AudioQualityMetrics",
    "ProcessingStage",
    "preprocess_audio_file",
    # Speaker Diarization
    "SpeakerDiarizer",
    "DiarizationResult",
    "SpeakerSegment",
    "SpeakerProfile",
    "diarize_audio_file",
    # Conversation Analysis
    "ConversationAnalyzer",
    "ConversationAnalysisResult",
    "Turn",
    "Interaction",
    "ConversationDynamics",
    "analyze_conversation",
    # Main processor
    "AudioNLPProcessor",
    "AudioProcessingConfig",
    "AudioNLPResult",
    "process_audio_file",
]

__version__ = "2.0.0"
