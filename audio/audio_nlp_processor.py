#!/usr/bin/env python3
"""
Audio NLP Processor

Main interface for processing audio through transcription and text-based NLP.
Combines audio analysis with text analysis for comprehensive understanding.

Flow: Audio → Preprocessing → Transcription → Audio Analysis → Text NLP → Combined Results

Author: NLP Module - Audio Processing System
"""

import logging
from typing import Dict, List, Any, Optional, Union, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json

# Import audio modules
from .audio_transcriber import AudioTranscriber, TranscriptionResult
from .audio_analyzer import AudioAnalyzer, AudioAnalysisResult
from .audio_preprocessor import AudioPreprocessor, AudioPreprocessingConfig

# Import main NLP module
try:
    from ..nlp_module import NLPModule, ProcessingResult, ModuleConfig
    NLP_MODULE_AVAILABLE = True
except ImportError:
    NLP_MODULE_AVAILABLE = False
    logging.warning("NLP module not available - text analysis disabled")

logger = logging.getLogger(__name__)


@dataclass
class AudioProcessingConfig:
    """Configuration for audio NLP processing"""
    # Preprocessing
    enable_preprocessing: bool = True
    preprocessing_config: Optional[AudioPreprocessingConfig] = None

    # Transcription
    transcription_engine: str = "auto"  # "auto", "whisper", "google", "sphinx"
    transcription_language: str = "en"
    enable_speaker_diarization: bool = False

    # Audio analysis
    enable_audio_analysis: bool = True
    analyze_emotion: bool = True
    analyze_speech_patterns: bool = True
    detect_stress: bool = True

    # Text NLP
    enable_text_nlp: bool = True
    nlp_config: Optional[ModuleConfig] = None

    # Output
    output_format: str = "combined"  # "audio_only", "text_only", "combined"
    include_audio_features: bool = True
    include_transcription_confidence: bool = True


@dataclass
class AudioNLPResult:
    """Complete result from audio NLP processing"""
    # Audio metadata
    input_path: str
    duration_seconds: float
    file_size_bytes: int

    # Transcription results
    transcription: Optional[TranscriptionResult] = None

    # Audio analysis results
    audio_analysis: Optional[AudioAnalysisResult] = None

    # Text NLP results
    text_nlp_result: Optional[ProcessingResult] = None

    # Combined analysis
    combined_emotion: Optional[Dict[str, Any]] = None
    combined_stress_level: Optional[float] = None
    combined_risk_score: Optional[float] = None

    # Processing metadata
    processing_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    processing_time_ms: float = 0.0
    stages_completed: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # Quality metrics
    audio_quality_score: float = 0.0
    transcription_confidence: float = 0.0
    overall_confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary"""
        result = {
            "input_path": self.input_path,
            "duration_seconds": self.duration_seconds,
            "file_size_bytes": self.file_size_bytes,
            "processing_timestamp": self.processing_timestamp,
            "processing_time_ms": self.processing_time_ms,
            "stages_completed": self.stages_completed,
            "warnings": self.warnings,
            "audio_quality_score": self.audio_quality_score,
            "transcription_confidence": self.transcription_confidence,
            "overall_confidence": self.overall_confidence,
        }

        # Add transcription
        if self.transcription:
            result["transcription"] = {
                "text": self.transcription.text,
                "confidence": self.transcription.confidence,
                "language": self.transcription.language,
                "word_count": self.transcription.word_count,
                "duration_seconds": self.transcription.duration_seconds,
                "engine_used": self.transcription.engine_used
            }

        # Add audio analysis
        if self.audio_analysis:
            result["audio_analysis"] = {
                "emotional_tone": {
                    "primary_emotion": self.audio_analysis.emotional_tone.primary_emotion,
                    "emotion_scores": self.audio_analysis.emotional_tone.emotion_scores,
                    "arousal_level": self.audio_analysis.emotional_tone.arousal_level,
                    "valence": self.audio_analysis.emotional_tone.valence,
                    "dominance": self.audio_analysis.emotional_tone.dominance,
                    "confidence": self.audio_analysis.emotional_tone.confidence
                },
                "speech_patterns": {
                    "words_per_minute": self.audio_analysis.speech_patterns.words_per_minute,
                    "pause_frequency": self.audio_analysis.speech_patterns.pause_frequency,
                    "filler_word_count": self.audio_analysis.speech_patterns.filler_word_count,
                    "filler_word_percentage": self.audio_analysis.speech_patterns.filler_word_percentage,
                    "speech_rhythm_regularity": self.audio_analysis.speech_patterns.speech_rhythm_regularity,
                    "volume_variation": self.audio_analysis.speech_patterns.volume_variation,
                    "pitch_variation": self.audio_analysis.speech_patterns.pitch_variation
                },
                "stress_indicators": self.audio_analysis.stress_indicators,
                "stress_score": self.audio_analysis.stress_score,
                "speaker_gender": self.audio_analysis.speaker_gender,
                "audio_quality_score": self.audio_analysis.audio_quality_score,
                "background_noise_level": self.audio_analysis.background_noise_level,
                "clarity_score": self.audio_analysis.clarity_score
            }

        # Add text NLP results
        if self.text_nlp_result and NLP_MODULE_AVAILABLE:
            result["text_nlp"] = {
                "analyses": self.text_nlp_result.analyses,
                "risk_scores": self.text_nlp_result.risk_scores,
                "recommendations": self.text_nlp_result.recommendations,
                "confidence_scores": self.text_nlp_result.confidence_scores,
                "success": self.text_nlp_result.success
            }

        # Add combined analysis
        if self.combined_emotion:
            result["combined_emotion"] = self.combined_emotion

        if self.combined_stress_level is not None:
            result["combined_stress_level"] = self.combined_stress_level

        if self.combined_risk_score is not None:
            result["combined_risk_score"] = self.combined_risk_score

        return result

    def to_json(self) -> str:
        """Convert result to JSON string"""
        return json.dumps(self.to_dict(), indent=2, default=str)


class AudioNLPProcessor:
    """
    Main processor for audio NLP tasks.

    Processes audio through:
    1. Preprocessing (format conversion, noise reduction)
    2. Transcription (speech-to-text)
    3. Audio analysis (emotion, stress, speech patterns)
    4. Text NLP (full text analysis pipeline)
    5. Combined analysis (integrate audio + text insights)
    """

    def __init__(self, config: Optional[AudioProcessingConfig] = None):
        """
        Initialize processor.

        Args:
            config: Processing configuration
        """
        self.config = config or AudioProcessingConfig()

        # Initialize components
        self.preprocessor = AudioPreprocessor(self.config.preprocessing_config)
        self.transcriber = AudioTranscriber(
            engine=self.config.transcription_engine,
            language=self.config.transcription_language
        )
        self.audio_analyzer = AudioAnalyzer()

        # Initialize text NLP if enabled
        if self.config.enable_text_nlp and NLP_MODULE_AVAILABLE:
            self.nlp_module = NLPModule(config=self.config.nlp_config)
        else:
            self.nlp_module = None
            if self.config.enable_text_nlp:
                logger.warning("Text NLP enabled but NLP module not available")

        logger.info("AudioNLPProcessor initialized")

    def process_audio_file(
        self,
        audio_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None
    ) -> AudioNLPResult:
        """
        Process audio file through complete pipeline.

        Args:
            audio_path: Path to audio file
            output_path: Optional output path for processed audio

        Returns:
            AudioNLPResult with complete analysis
        """
        import time

        audio_path = Path(audio_path)
        start_time = time.time()

        # Initialize result
        result = AudioNLPResult(
            input_path=str(audio_path),
            duration_seconds=0.0,
            file_size_bytes=audio_path.stat().st_size if audio_path.exists() else 0
        )

        try:
            # Stage 1: Preprocessing
            if self.config.enable_preprocessing:
                logger.info("Stage 1: Preprocessing audio")
                preprocess_result = self.preprocessor.preprocess_audio(audio_path, output_path)
                processed_path = preprocess_result["output_path"]
                result.stages_completed.append("preprocessing")
                result.audio_quality_score = preprocess_result.get("quality_score", 0.0)
                logger.info(f"Preprocessing complete: {preprocess_result['duration']:.1f}s")
            else:
                processed_path = str(audio_path)

            # Stage 2: Transcription
            if self.config.transcription_engine != "none":
                logger.info("Stage 2: Transcribing audio to text")
                transcription = self.transcriber.transcribe_file(processed_path)

                # Add speaker diarization if enabled
                if self.config.enable_speaker_diarization:
                    transcription = self.transcriber.transcribe_with_speaker_diarization(processed_path)

                result.transcription = transcription
                result.transcription_confidence = transcription.confidence
                result.duration_seconds = transcription.duration_seconds
                result.stages_completed.append("transcription")
                logger.info(f"Transcription complete: {transcription.word_count} words")
            else:
                logger.info("Transcription skipped")
                result.warnings.append("Transcription disabled")

            # Stage 3: Audio Analysis
            if self.config.enable_audio_analysis:
                logger.info("Stage 3: Analyzing audio features")
                transcription_dict = None
                if result.transcription:
                    transcription_dict = {
                        "text": result.transcription.text,
                        "confidence": result.transcription.confidence
                    }

                audio_analysis = self.audio_analyzer.analyze_audio(
                    processed_path,
                    transcription_dict
                )

                result.audio_analysis = audio_analysis
                result.stages_completed.append("audio_analysis")
                logger.info(f"Audio analysis complete: {audio_analysis.emotional_tone.primary_emotion}")
            else:
                logger.info("Audio analysis skipped")

            # Stage 4: Text NLP
            if self.config.enable_text_nlp and self.nlp_module and result.transcription and result.transcription.text:
                logger.info("Stage 4: Running text NLP analysis")
                try:
                    text_result = self.nlp_module.process(
                        result.transcription.text,
                        output_format='dict'
                    )

                    if isinstance(text_result, str):
                        import json
                        text_result = json.loads(text_result)

                    result.text_nlp_result = ProcessingResult(
                        input_text=result.transcription.text,
                        input_length=len(result.transcription.text),
                        analyses=text_result.get("analyses", {}),
                        risk_scores=text_result.get("risk_scores", {}),
                        recommendations=text_result.get("recommendations", []),
                        confidence_scores=text_result.get("confidence_scores", {}),
                        success=text_result.get("success", True)
                    )

                    result.stages_completed.append("text_nlp")
                    logger.info(f"Text NLP complete: {len(result.text_nlp_result.analyses)} analyses")
                except Exception as e:
                    logger.error(f"Text NLP failed: {str(e)}")
                    result.warnings.append(f"Text NLP error: {str(e)}")
            else:
                if self.config.enable_text_nlp:
                    logger.info("Text NLP skipped (no transcription or module unavailable)")

            # Stage 5: Combined Analysis
            logger.info("Stage 5: Combining audio and text insights")
            self._combine_analyses(result)
            result.stages_completed.append("combined_analysis")
            logger.info("Combined analysis complete")

            # Calculate overall confidence
            result.overall_confidence = self._calculate_overall_confidence(result)

            # Set processing time
            result.processing_time_ms = (time.time() - start_time) * 1000

            logger.info(
                f"Audio NLP processing complete: {result.processing_time_ms:.0f}ms, "
                f"confidence={result.overall_confidence:.1%}"
            )

            return result

        except Exception as e:
            logger.error(f"Audio NLP processing failed: {str(e)}")
            result.warnings.append(f"Processing error: {str(e)}")
            result.processing_time_ms = (time.time() - start_time) * 1000
            return result

    def _combine_analyses(self, result: AudioNLPResult):
        """Combine audio and text analyses"""
        # Combine emotion analysis
        audio_emotion = None
        text_emotion = None

        if result.audio_analysis:
            audio_emotion = {
                "source": "audio",
                "primary": result.audio_analysis.emotional_tone.primary_emotion,
                "confidence": result.audio_analysis.emotional_tone.confidence,
                "emotion_scores": result.audio_analysis.emotional_tone.emotion_scores,
                "arousal": result.audio_analysis.emotional_tone.arousal_level,
                "valence": result.audio_analysis.emotional_tone.valence
            }

        if result.text_nlp_result and "sentiment" in result.text_nlp_result.analyses:
            text_sentiment = result.text_nlp_result.analyses["sentiment"]
            text_emotion = {
                "source": "text",
                "primary": text_sentiment.get("label", "neutral"),
                "confidence": text_sentiment.get("confidence", 0.0),
                "emotion_scores": {
                    "positive": text_sentiment.get("score", 0.5) if text_sentiment.get("label") == "positive" else 0.0,
                    "negative": 1.0 - text_sentiment.get("score", 0.5) if text_sentiment.get("label") == "negative" else 0.0,
                    "neutral": 0.5 if text_sentiment.get("label") == "neutral" else 0.0
                }
            }

        # Create combined emotion
        if audio_emotion and text_emotion:
            # Weighted combination (audio gets 40%, text gets 60% for emotion)
            combined_scores = {}
            for emotion in set(list(audio_emotion["emotion_scores"].keys()) + list(text_emotion["emotion_scores"].keys())):
                audio_score = audio_emotion["emotion_scores"].get(emotion, 0.0)
                text_score = text_emotion["emotion_scores"].get(emotion, 0.0)
                combined_scores[emotion] = (audio_score * 0.4 + text_score * 0.6)

            primary_emotion = max(combined_scores.items(), key=lambda x: x[1])[0]
            combined_confidence = (audio_emotion["confidence"] * 0.4 + text_emotion["confidence"] * 0.6)

            result.combined_emotion = {
                "primary_emotion": primary_emotion,
                "confidence": combined_confidence,
                "emotion_scores": combined_scores,
                "audio_contribution": audio_emotion,
                "text_contribution": text_emotion,
                "method": "weighted_average"
            }
        elif audio_emotion:
            result.combined_emotion = audio_emotion
        elif text_emotion:
            result.combined_emotion = text_emotion

        # Combine stress levels
        audio_stress = result.audio_analysis.stress_score if result.audio_analysis else 0.0
        text_stress = 0.0

        if result.text_nlp_result:
            # Extract stress from text analyses
            if "stress" in result.text_nlp_result.analyses:
                text_stress = result.text_nlp_result.analyses["stress"].get("score", 0.0)

        # Weighted combination (audio gets 60%, text gets 40% for stress)
        result.combined_stress_level = (audio_stress * 0.6 + text_stress * 0.4)

        # Combine risk scores
        audio_risk = 0.0
        text_risk = 0.0

        if result.audio_analysis:
            # Audio-based risk from stress and negative emotions
            negative_emotions = sum([
                result.audio_analysis.emotional_tone.emotion_scores.get("sadness", 0.0),
                result.audio_analysis.emotional_tone.emotion_scores.get("anger", 0.0),
                result.audio_analysis.emotional_tone.emotion_scores.get("fear", 0.0)
            ])
            audio_risk = (negative_emotions / 3.0 + result.audio_analysis.stress_score) / 2.0

        if result.text_nlp_result and result.text_nlp_result.risk_scores:
            text_risk = max(result.text_nlp_result.risk_scores.values()) if result.text_nlp_result.risk_scores else 0.0

        # Weighted combination (audio gets 30%, text gets 70% for risk)
        result.combined_risk_score = (audio_risk * 0.3 + text_risk * 0.7)

    def _calculate_overall_confidence(self, result: AudioNLPResult) -> float:
        """Calculate overall confidence score"""
        confidences = []

        # Audio quality
        if result.audio_quality_score > 0:
            confidences.append(result.audio_quality_score)

        # Transcription confidence
        if result.transcription_confidence > 0:
            confidences.append(result.transcription_confidence)

        # Audio analysis confidence
        if result.audio_analysis and result.audio_analysis.emotional_tone.confidence > 0:
            confidences.append(result.audio_analysis.emotional_tone.confidence)

        # Text NLP confidence
        if result.text_nlp_result and result.text_nlp_result.confidence_scores:
            avg_text_confidence = sum(result.text_nlp_result.confidence_scores.values()) / len(result.text_nlp_result.confidence_scores)
            confidences.append(avg_text_confidence)

        if not confidences:
            return 0.0

        # Weight by stage completion
        weights = {
            "preprocessing": 0.1,
            "transcription": 0.3,
            "audio_analysis": 0.2,
            "text_nlp": 0.3,
            "combined_analysis": 0.1
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for stage in result.stages_completed:
            weight = weights.get(stage, 0.1)
            total_weight += weight

            # Use appropriate confidence for this stage
            if stage == "transcription" and result.transcription_confidence > 0:
                weighted_sum += result.transcription_confidence * weight
            elif stage == "audio_analysis" and result.audio_analysis:
                weighted_sum += result.audio_analysis.emotional_tone.confidence * weight
            elif stage == "text_nlp" and result.text_nlp_result:
                avg_conf = sum(result.text_nlp_result.confidence_scores.values()) / len(result.text_nlp_result.confidence_scores)
                weighted_sum += avg_conf * weight
            else:
                weighted_sum += 0.5 * weight  # Default for other stages

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def batch_process(
        self,
        audio_paths: List[Union[str, Path]],
        output_dir: Optional[Union[str, Path]] = None
    ) -> List[AudioNLPResult]:
        """
        Process multiple audio files.

        Args:
            audio_paths: List of audio file paths
            output_dir: Optional directory for output files

        Returns:
            List of AudioNLPResult objects
        """
        results = []

        for i, audio_path in enumerate(audio_paths):
            logger.info(f"Processing audio {i+1}/{len(audio_paths)}: {Path(audio_path).name}")

            # Determine output path
            output_path = None
            if output_dir:
                output_dir = Path(output_dir)
                output_dir.mkdir(exist_ok=True)
                audio_name = Path(audio_path).stem
                output_path = output_dir / f"{audio_name}_processed.wav"

            try:
                result = self.process_audio_file(audio_path, output_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {audio_path}: {str(e)}")
                # Create error result
                error_result = AudioNLPResult(
                    input_path=str(audio_path),
                    duration_seconds=0.0,
                    file_size_bytes=0
                )
                error_result.warnings.append(f"Processing failed: {str(e)}")
                results.append(error_result)

        logger.info(f"Batch processing complete: {len(results)} files")

        return results


# Convenience functions
def process_audio_file(
    audio_path: Union[str, Path],
    config: Optional[AudioProcessingConfig] = None,
    output_path: Optional[Union[str, Path]] = None
) -> AudioNLPResult:
    """
    Convenience function to process audio file.

    Args:
        audio_path: Path to audio file
        config: Processing configuration
        output_path: Optional output path

    Returns:
        AudioNLPResult
    """
    processor = AudioNLPProcessor(config)
    return processor.process_audio_file(audio_path, output_path)


# Example usage
if __name__ == "__main__":
    # Configure processing
    config = AudioProcessingConfig(
        enable_preprocessing=True,
        transcription_engine="whisper",
        enable_audio_analysis=True,
        enable_text_nlp=True,
        enable_speaker_diarization=False
    )

    # Process audio file
    processor = AudioNLPProcessor(config)
    result = processor.process_audio_file("audio.wav")

    # Print results
    print(f"Transcription: {result.transcription.text[:100]}...")
    print(f"Audio Emotion: {result.combined_emotion['primary_emotion'] if result.combined_emotion else 'N/A'}")
    print(f"Stress Level: {result.combined_stress_level:.1%}")
    print(f"Risk Score: {result.combined_risk_score:.1%}")
    print(f"Overall Confidence: {result.overall_confidence:.1%}")
