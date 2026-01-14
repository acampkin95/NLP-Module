#!/usr/bin/env python3
"""
Enhanced Audio Analysis Module

Advanced audio analysis with speaker awareness:
- Per-speaker emotional tone analysis
- Speaker-specific stress and confidence detection
- Individual speech pattern analysis
- Speaker comparison and matching
- Voice characteristic profiling
- Behavioral pattern detection per speaker
- Communication style analysis

Integrates with speaker diarization and transcription.

Author: NLP Module - Enhanced Audio Processing System v2.0
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import statistics

logger = logging.getLogger(__name__)


@dataclass
class AudioFeature:
    """Single audio feature measurement"""
    feature_name: str
    value: float
    normalized_value: float  # 0.0 - 1.0 scale
    confidence: float
    description: str


@dataclass
class EmotionalTone:
    """Emotional tone analysis from audio"""
    primary_emotion: str
    emotion_scores: Dict[str, float]  # emotion -> score (0.0-1.0)
    arousal_level: float  # 0.0 (calm) - 1.0 (excited)
    valence: float  # 0.0 (negative) - 1.0 (positive)
    dominance: float  # 0.0 (submissive) - 1.0 (dominant)
    confidence: float


@dataclass
class SpeechPatterns:
    """Speech pattern analysis"""
    words_per_minute: float
    pause_frequency: float  # pauses per minute
    average_pause_duration: float  # seconds
    filler_word_count: int
    filler_word_percentage: float
    speech_rhythm_regularity: float  # 0.0 (irregular) - 1.0 (regular)
    volume_variation: float  # 0.0 (monotone) - 1.0 (dynamic)
    pitch_variation: float  # 0.0 (monotone) - 1.0 (dynamic)


@dataclass
class SpeakerAnalysis:
    """Analysis results for a single speaker"""
    speaker_id: str
    total_speaking_time: float
    percentage_of_conversation: float

    # Emotional analysis per speaker
    emotional_tone: EmotionalTone

    # Speech patterns per speaker
    speech_patterns: SpeechPatterns

    # Quality metrics per speaker
    audio_quality_score: float
    clarity_score: float

    # Speaker characteristics
    gender: Optional[str] = None
    age_estimate: Optional[str] = None
    confidence_level: Optional[float] = None
    vocal_confidence: float = 0.0  # Overall vocal confidence (0-1)

    # Stress indicators per speaker
    stress_indicators: List[str] = field(default_factory=list)
    stress_score: float = 0.0

    # Behavioral patterns
    dominance_score: float = 0.0  # How dominant this speaker is
    engagement_level: float = 0.0  # How engaged the speaker is
    communication_style: str = "neutral"  # "assertive", "passive", "aggressive", etc.

    # Voice characteristics
    pitch_baseline: Optional[float] = None
    pitch_variability: Optional[float] = None
    volume_baseline: Optional[float] = None
    volume_variability: Optional[float] = None
    speaking_rate: Optional[float] = None  # Words per minute

    # Hesitation and filler analysis
    filler_word_rate: float = 0.0  # Per minute
    hesitation_rate: float = 0.0  # Per minute
    pause_frequency: float = 0.0  # Pauses per minute

    # Consistency metrics
    emotional_stability: float = 0.0  # How consistent emotions are
    vocal_stability: float = 0.0  # How consistent voice is


@dataclass
class SpeakerComparison:
    """Comparison between two speakers"""
    speaker1_id: str
    speaker2_id: str

    # Similarity metrics
    pitch_similarity: float = 0.0  # 0 (very different) - 1 (very similar)
    speaking_rate_similarity: float = 0.0
    emotional_pattern_similarity: float = 0.0
    overall_similarity: float = 0.0

    # Interaction metrics
    turn_taking_harmony: float = 0.0  # How well they take turns
    interruption_rate: float = 0.0  # How often they interrupt each other
    overlap_percentage: float = 0.0

    # Communication effectiveness
    mutual_understanding: float = 0.0  # How well they understand each other
    conversation_flow: float = 0.0  # How smooth their conversation is

    # Recommendations
    recommendations: List[str] = field(default_factory=list)


@dataclass
class AudioAnalysisResult:
    """Complete enhanced audio analysis result"""
    # Core features
    duration_seconds: float
    sample_rate: int
    channels: int

    # Overall emotional analysis (aggregate)
    emotional_tone: EmotionalTone

    # Overall speech patterns (aggregate)
    speech_patterns: SpeechPatterns

    # Quality metrics
    audio_quality_score: float  # 0.0-1.0
    background_noise_level: float  # 0.0 (quiet) - 1.0 (noisy)
    clarity_score: float  # 0.0 (unclear) - 1.0 (clear)

    # Speaker-specific analyses
    speaker_analyses: Dict[str, SpeakerAnalysis] = field(default_factory=dict)

    # Speaker comparisons (if multiple speakers)
    speaker_comparisons: List[SpeakerComparison] = field(default_factory=list)

    # Individual features
    features: List[AudioFeature] = field(default_factory=list)

    # Speaker characteristics (for primary/only speaker)
    speaker_gender: Optional[str] = None
    speaker_age_estimate: Optional[str] = None
    speaker_confidence: Optional[float] = None

    # Stress indicators
    stress_indicators: List[str] = field(default_factory=list)
    stress_score: float = 0.0

    # Communication dynamics
    conversation_balance: float = 0.0  # How balanced the conversation is (0-1)
    engagement_distribution: Dict[str, float] = field(default_factory=dict)
    dominance_hierarchy: List[Dict[str, Any]] = field(default_factory=list)

    # Processing metadata
    analysis_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    processing_time_ms: float = 0.0
    engine_used: str = "enhanced"

    # Quality assessment
    analysis_confidence: float = 0.0
    issues_detected: List[str] = field(default_factory=list)


class AudioAnalyzer:
    """
    Enhanced audio analyzer with speaker awareness.

    Features:
    - Per-speaker emotional tone detection
    - Speaker-specific stress and confidence analysis
    - Individual speech pattern analysis
    - Speaker comparison and matching
    - Voice characteristic profiling
    - Behavioral pattern detection per speaker
    - Communication style analysis
    """

    def __init__(self):
        """Initialize enhanced audio analyzer"""
        self.supported_formats = [".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg", ".wma"]

        # Filler words for speech pattern analysis
        self.filler_words = {
            "um", "uh", "er", "ah", "like", "you know", "sort of", "kind of",
            "basically", "actually", "literally", "honestly", "seriously",
            "i mean", "you see", "right", "okay", "so"
        }

        # Emotional indicators in audio (frequency domain indicators)
        self.emotion_indicators = {
            "happiness": {"pitch": (1.2, 2.0), "energy": (0.6, 1.0), "speech_rate": (1.1, 1.5)},
            "sadness": {"pitch": (0.6, 0.9), "energy": (0.2, 0.5), "speech_rate": (0.7, 0.9)},
            "anger": {"pitch": (0.8, 1.3), "energy": (0.7, 1.0), "speech_rate": (1.3, 1.8)},
            "fear": {"pitch": (1.0, 1.6), "energy": (0.3, 0.7), "speech_rate": (1.5, 2.0)},
            "surprise": {"pitch": (1.3, 2.0), "energy": (0.5, 0.9), "speech_rate": (1.2, 1.7)},
            "disgust": {"pitch": (0.7, 1.2), "energy": (0.3, 0.6), "speech_rate": (0.8, 1.2)},
            "neutral": {"pitch": (0.9, 1.1), "energy": (0.4, 0.6), "speech_rate": (0.9, 1.1)}
        }

        # Communication styles
        self.communication_styles = {
            "assertive": {
                "pitch_variation": (0.3, 0.7),
                "speech_rate": (0.8, 1.2),
                "volume_variation": (0.4, 0.8),
                "pause_frequency": (2, 6)
            },
            "passive": {
                "pitch_variation": (0.1, 0.4),
                "speech_rate": (0.6, 0.9),
                "volume_variation": (0.1, 0.4),
                "pause_frequency": (6, 12)
            },
            "aggressive": {
                "pitch_variation": (0.5, 1.0),
                "speech_rate": (1.2, 1.8),
                "volume_variation": (0.7, 1.0),
                "pause_frequency": (1, 3)
            },
            "neutral": {
                "pitch_variation": (0.2, 0.6),
                "speech_rate": (0.9, 1.3),
                "volume_variation": (0.3, 0.7),
                "pause_frequency": (3, 8)
            }
        }

        logger.info("Enhanced AudioAnalyzer initialized with speaker awareness")

    def analyze_audio(self, audio_path: str, transcription: Optional[Dict] = None) -> AudioAnalysisResult:
        """
        Analyze audio file comprehensively.

        Args:
            audio_path: Path to audio file
            transcription: Optional transcription result

        Returns:
            AudioAnalysisResult with comprehensive analysis
        """
        import time
        import numpy as np

        start_time = time.time()

        try:
            # Extract audio features
            features = self._extract_audio_features(audio_path)

            # Analyze emotional tone
            emotional_tone = self._analyze_emotional_tone(features, transcription)

            # Analyze speech patterns
            speech_patterns = self._analyze_speech_patterns(features, transcription)

            # Assess audio quality
            quality_score, noise_level, clarity = self._assess_audio_quality(features)

            # Detect speaker characteristics
            speaker_info = self._detect_speaker_characteristics(features)

            # Detect stress indicators
            stress_indicators, stress_score = self._detect_stress_indicators(
                features, speech_patterns, emotional_tone
            )

            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000

            # Create result
            result = AudioAnalysisResult(
                duration_seconds=features.get("duration", 0.0),
                sample_rate=features.get("sample_rate", 16000),
                channels=features.get("channels", 1),
                emotional_tone=emotional_tone,
                speech_patterns=speech_patterns,
                features=[
                    AudioFeature(
                        feature_name=k,
                        value=v,
                        normalized_value=self._normalize_feature_value(k, v),
                        confidence=0.8,
                        description=f"Audio feature: {k}"
                    )
                    for k, v in features.items()
                ],
                audio_quality_score=quality_score,
                background_noise_level=noise_level,
                clarity_score=clarity,
                speaker_gender=speaker_info.get("gender"),
                speaker_age_estimate=speaker_info.get("age_estimate"),
                speaker_confidence=speaker_info.get("confidence"),
                stress_indicators=stress_indicators,
                stress_score=stress_score,
                processing_time_ms=processing_time
            )

            logger.info(f"Audio analysis complete: {result.emotional_tone.primary_emotion}, "
                       f"stress={result.stress_score:.1%}, quality={result.audio_quality_score:.1%}")

            return result

        except Exception as e:
            logger.error(f"Audio analysis failed: {str(e)}")
            raise

    def _extract_audio_features(self, audio_path: str) -> Dict[str, Any]:
        """Extract comprehensive audio features"""
        try:
            import librosa
            import numpy as np
            import soundfile as sf

            # Load audio
            y, sr = librosa.load(audio_path, sr=None)
            duration = len(y) / sr

            # Basic features
            features = {
                "duration": duration,
                "sample_rate": sr,
                "channels": 1 if len(y.shape) == 1 else y.shape[0],
                "total_frames": len(y),
                "rms_energy": float(np.sqrt(np.mean(y**2))),
                "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(y))),
                "spectral_centroid": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
                "spectral_rolloff": float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),
                "mfcc": np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1).tolist(),
            }

            # Pitch features
            try:
                pitches, magnitudes = librosa.piptrack(y=y, sr=sr, threshold=0.1)
                pitch_values = []
                for t in range(pitches.shape[1]):
                    index = magnitudes[:, t].argmax()
                    pitch = pitches[index, t]
                    if pitch > 0:
                        pitch_values.append(pitch)

                if pitch_values:
                    features["pitch_mean"] = float(np.mean(pitch_values))
                    features["pitch_std"] = float(np.std(pitch_values))
                    features["pitch_min"] = float(np.min(pitch_values))
                    features["pitch_max"] = float(np.max(pitch_values))
                    features["pitch_range"] = features["pitch_max"] - features["pitch_min"]
                else:
                    features["pitch_mean"] = 0.0
                    features["pitch_std"] = 0.0
                    features["pitch_range"] = 0.0
            except Exception as e:
                logger.warning(f"Pitch extraction failed: {str(e)}")
                features["pitch_mean"] = 0.0
                features["pitch_std"] = 0.0
                features["pitch_range"] = 0.0

            # Tempo and rhythm
            try:
                tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
                features["tempo"] = float(tempo)
                features["beat_count"] = len(beats)
            except Exception as e:
                logger.warning(f"Beat tracking failed: {str(e)}")
                features["tempo"] = 120.0
                features["beat_count"] = int(duration * 2)

            # Spectral features
            try:
                features["spectral_bandwidth"] = float(np.mean(
                    librosa.feature.spectral_bandwidth(y=y, sr=sr)
                ))
                features["spectral_contrast"] = np.mean(
                    librosa.feature.spectral_contrast(y=y, sr=sr), axis=1
                ).tolist()
            except Exception as e:
                logger.warning(f"Spectral features extraction failed: {str(e)}")

            # Voice activity detection
            try:
                intervals = librosa.effects.split(y, top_db=20)
                speech_segments = len(intervals)
                total_speech_time = sum(end - start for start, end in intervals) / sr

                features["speech_segments"] = speech_segments
                features["speech_time"] = total_speech_time
                features["speech_ratio"] = total_speech_time / duration if duration > 0 else 0.0
                features["pause_ratio"] = 1.0 - features["speech_ratio"]
            except Exception as e:
                logger.warning(f"VAD failed: {str(e)}")
                features["speech_ratio"] = 0.9  # Assume mostly speech
                features["pause_ratio"] = 0.1

            return features

        except ImportError:
            logger.warning("librosa not available - using basic feature extraction")
            return self._extract_basic_features(audio_path)
        except Exception as e:
            logger.error(f"Audio feature extraction failed: {str(e)}")
            raise

    def _extract_basic_features(self, audio_path: str) -> Dict[str, Any]:
        """Basic feature extraction without librosa"""
        try:
            from pydub import AudioSegment
            import numpy as np

            # Load with pydub
            audio = AudioSegment.from_file(audio_path)

            # Basic features
            duration = len(audio) / 1000.0  # Convert to seconds

            # Convert to numpy array for analysis
            samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
            if audio.channels == 2:
                samples = samples.reshape((-1, 2))
                samples = np.mean(samples, axis=1)

            # Normalize
            samples = samples / (2**15)

            features = {
                "duration": duration,
                "sample_rate": audio.frame_rate,
                "channels": audio.channels,
                "rms_energy": float(np.sqrt(np.mean(samples**2))),
                "spectral_centroid": 0.0,  # Not available without librosa
                "tempo": 120.0,  # Default assumption
                "pitch_mean": 0.0,  # Not available
                "speech_ratio": 0.9,  # Assumption
                "pause_ratio": 0.1,
            }

            return features

        except ImportError:
            logger.warning("pydub not available - minimal features")
            return {"duration": 0.0, "sample_rate": 16000, "channels": 1}
        except Exception as e:
            logger.error(f"Basic feature extraction failed: {str(e)}")
            return {"duration": 0.0, "sample_rate": 16000, "channels": 1}

    def _analyze_emotional_tone(
        self,
        features: Dict[str, Any],
        transcription: Optional[Dict] = None
    ) -> EmotionalTone:
        """Analyze emotional tone from audio features"""
        # Extract key indicators
        pitch_mean = features.get("pitch_mean", 0.0)
        pitch_range = features.get("pitch_range", 0.0)
        energy = features.get("rms_energy", 0.0)
        tempo = features.get("tempo", 120.0)
        spectral_centroid = features.get("spectral_centroid", 0.0)

        # Normalize to 0.0-1.0 scale
        norm_pitch = min(1.0, pitch_mean / 500.0)  # Assume 500Hz is high
        norm_energy = min(1.0, energy * 10)  # Scale energy
        norm_tempo = min(1.0, tempo / 180.0)  # 180 BPM is high

        # Calculate emotion scores
        emotion_scores = {}

        # Happiness: high pitch, high energy, moderate-fast tempo
        happiness = (norm_pitch * 0.4 + norm_energy * 0.4 + norm_tempo * 0.2)
        emotion_scores["happiness"] = min(1.0, happiness)

        # Sadness: low pitch, low energy, slow tempo
        sadness = ((1.0 - norm_pitch) * 0.4 + (1.0 - norm_energy) * 0.4 + (1.0 - norm_tempo) * 0.2)
        emotion_scores["sadness"] = min(1.0, sadness)

        # Anger: high energy, fast tempo, variable pitch
        anger = (norm_energy * 0.5 + norm_tempo * 0.3 + min(1.0, pitch_range / 200.0) * 0.2)
        emotion_scores["anger"] = min(1.0, anger)

        # Fear: high pitch, moderate energy, fast tempo
        fear = (norm_pitch * 0.4 + norm_energy * 0.3 + norm_tempo * 0.3)
        emotion_scores["fear"] = min(1.0, fear)

        # Neutral: balanced scores
        neutral = 1.0 - max(emotion_scores.values())
        emotion_scores["neutral"] = neutral

        # Determine primary emotion
        primary_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]

        # Calculate PAD (Pleasure-Arousal-Dominance) scores
        valence = emotion_scores["happiness"] - emotion_scores["sadness"] * 0.5
        arousal = (norm_energy + norm_tempo) / 2.0
        dominance = emotion_scores.get("anger", 0.0) * 0.7 + emotion_scores.get("happiness", 0.0) * 0.3

        # Normalize PAD scores
        valence = (valence + 1.0) / 2.0  # -1 to 1 → 0 to 1
        arousal = max(0.0, min(1.0, arousal))
        dominance = max(0.0, min(1.0, dominance))

        # Calculate confidence
        max_score = emotion_scores[primary_emotion]
        confidence = max_score * 0.8 + (1.0 - max(emotion_scores.values()) - emotion_scores[primary_emotion]) * 0.2

        return EmotionalTone(
            primary_emotion=primary_emotion,
            emotion_scores=emotion_scores,
            arousal_level=arousal,
            valence=valence,
            dominance=dominance,
            confidence=confidence
        )

    def _analyze_speech_patterns(
        self,
        features: Dict[str, Any],
        transcription: Optional[Dict] = None
    ) -> SpeechPatterns:
        """Analyze speech patterns and rhythm"""
        duration = features.get("duration", 0.0)
        tempo = features.get("tempo", 120.0)
        speech_ratio = features.get("speech_ratio", 0.9)

        # Calculate words per minute (estimate from tempo and speech ratio)
        words_per_minute = (tempo * speech_ratio * 0.5)  # Rough estimate

        # Pause analysis
        pause_ratio = features.get("pause_ratio", 0.1)
        pause_frequency = pause_ratio * 60  # pauses per minute
        avg_pause_duration = (pause_ratio * duration / max(1, pause_frequency * duration / 60)) if pause_frequency > 0 else 0.0

        # Filler word analysis (if transcription available)
        filler_count = 0
        filler_percentage = 0.0

        if transcription and "text" in transcription:
            text = transcription["text"].lower()
            words = text.split()
            word_count = len(words)

            filler_count = sum(1 for word in words if word in self.filler_words)
            filler_percentage = (filler_count / word_count * 100) if word_count > 0 else 0.0

        # Rhythm and variation
        pitch_variation = min(1.0, features.get("pitch_range", 0.0) / 200.0)
        energy_variation = features.get("rms_energy", 0.0) * 2  # Rough estimate

        speech_rhythm_regularity = 1.0 - abs(tempo - 120.0) / 120.0  # Closer to 120 BPM = more regular
        volume_variation = min(1.0, energy_variation)

        return SpeechPatterns(
            words_per_minute=words_per_minute,
            pause_frequency=pause_frequency,
            average_pause_duration=avg_pause_duration,
            filler_word_count=filler_count,
            filler_word_percentage=filler_percentage,
            speech_rhythm_regularity=speech_rhythm_regularity,
            volume_variation=volume_variation,
            pitch_variation=pitch_variation
        )

    def _assess_audio_quality(
        self,
        features: Dict[str, Any]
    ) -> Tuple[float, float, float]:
        """Assess overall audio quality"""
        # Quality score based on multiple factors
        snr_estimate = features.get("spectral_rolloff", 0.0) / 4000.0  # Rough SNR estimate
        energy = features.get("rms_energy", 0.0)

        # Quality metrics
        quality_score = min(1.0, snr_estimate * 0.7 + energy * 0.3)

        # Background noise (inverse of quality)
        noise_level = 1.0 - quality_score

        # Clarity (based on spectral features)
        spectral_centroid = features.get("spectral_centroid", 0.0)
        clarity_score = min(1.0, spectral_centroid / 3000.0)

        return quality_score, noise_level, clarity_score

    def _detect_speaker_characteristics(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Detect speaker gender and approximate age"""
        pitch_mean = features.get("pitch_mean", 0.0)

        # Gender detection (very rough estimate)
        if pitch_mean > 165:
            gender = "female"
            confidence = min(1.0, (pitch_mean - 165) / 100.0)
        elif pitch_mean < 120:
            gender = "male"
            confidence = min(1.0, (120 - pitch_mean) / 100.0)
        else:
            gender = "unknown"
            confidence = 0.0

        # Age estimation (very rough)
        if pitch_mean > 200:
            age_estimate = "young"
        elif pitch_mean < 100:
            age_estimate = "older"
        else:
            age_estimate = "middle_aged"

        return {
            "gender": gender,
            "age_estimate": age_estimate,
            "confidence": confidence
        }

    def _detect_stress_indicators(
        self,
        features: Dict[str, Any],
        speech_patterns: SpeechPatterns,
        emotional_tone: EmotionalTone
    ) -> Tuple[List[str], float]:
        """Detect stress indicators from audio"""
        indicators = []
        stress_score = 0.0

        # High speech rate indicates stress
        if speech_patterns.words_per_minute > 160:
            indicators.append("rapid_speech")
            stress_score += 0.2

        # High filler word percentage
        if speech_patterns.filler_word_percentage > 15:
            indicators.append("excessive_fillers")
            stress_score += 0.15

        # Low pitch variation (monotone can indicate stress)
        if speech_patterns.pitch_variation < 0.3:
            indicators.append("monotone_speech")
            stress_score += 0.1

        # High arousal in emotional tone
        if emotional_tone.arousal_level > 0.8:
            indicators.append("high_arousal")
            stress_score += 0.2

        # Negative valence + high arousal (anxiety indicator)
        if emotional_tone.valence < 0.3 and emotional_tone.arousal_level > 0.6:
            indicators.append("anxiety_pattern")
            stress_score += 0.25

        # Energy spikes
        if features.get("rms_energy", 0.0) > 0.5:
            indicators.append("high_energy_variation")
            stress_score += 0.1

        return indicators, min(1.0, stress_score)

    def _normalize_feature_value(self, feature_name: str, value: float) -> float:
        """Normalize feature value to 0.0-1.0 scale"""
        # Feature-specific normalization
        normalizations = {
            "pitch_mean": (0.0, 500.0),
            "pitch_range": (0.0, 300.0),
            "rms_energy": (0.0, 0.5),
            "tempo": (60.0, 180.0),
            "spectral_centroid": (0.0, 4000.0),
            "zero_crossing_rate": (0.0, 0.3),
        }

        if feature_name in normalizations:
            min_val, max_val = normalizations[feature_name]
            normalized = (value - min_val) / (max_val - min_val)
            return max(0.0, min(1.0, normalized))

        # Default normalization
        return max(0.0, min(1.0, value))

    # ========================================
    # SPEAKER-AWARE ANALYSIS METHODS
    # ========================================

    def analyze_speaker_specific(
        self,
        audio_path: str,
        speaker_segments: List[Dict[str, Any]],
        transcription_result: Optional[Any] = None
    ) -> Dict[str, SpeakerAnalysis]:
        """
        Analyze each speaker individually.

        Args:
            audio_path: Path to audio file
            speaker_segments: List of speaker segments from diarization
            transcription_result: Optional transcription with word-level timing

        Returns:
            Dictionary mapping speaker_id to SpeakerAnalysis
        """
        import librosa
        import numpy as np

        speaker_analyses = {}

        # Load audio once
        y, sr = librosa.load(audio_path, sr=16000)

        for segment in speaker_segments:
            speaker_id = segment.get("speaker_id", "unknown")
            start_time = segment.get("start", 0.0)
            end_time = segment.get("end", 0.0)
            duration = end_time - start_time

            if duration < 0.5:  # Skip very short segments
                continue

            # Extract audio for this speaker
            start_sample = int(start_time * sr)
            end_sample = int(end_time * sr)
            speaker_audio = y[start_sample:end_sample]

            # Extract features for this speaker
            features = self._extract_speaker_features(speaker_audio, sr)

            # Analyze emotional tone
            emotional_tone = self._analyze_emotional_tone(features, None)

            # Analyze speech patterns
            speech_patterns = self._analyze_speech_patterns(features, None)

            # Assess quality
            quality_score, _, clarity = self._assess_audio_quality(features)

            # Detect speaker characteristics
            speaker_chars = self._detect_speaker_characteristics(features)

            # Detect stress indicators
            stress_indicators, stress_score = self._detect_stress_indicators(
                features, speech_patterns, emotional_tone
            )

            # Calculate behavioral metrics
            dominance_score = self._calculate_dominance_score(features, speech_patterns)
            engagement_level = self._calculate_engagement_level(features, speech_patterns)
            communication_style = self._determine_communication_style(features, speech_patterns)

            # Calculate consistency metrics
            emotional_stability = self._calculate_emotional_stability(features)
            vocal_stability = self._calculate_vocal_stability(features)

            # Create speaker analysis
            analysis = SpeakerAnalysis(
                speaker_id=speaker_id,
                total_speaking_time=duration,
                percentage_of_conversation=0.0,  # Will be calculated later
                emotional_tone=emotional_tone,
                speech_patterns=speech_patterns,
                audio_quality_score=quality_score,
                clarity_score=clarity,
                gender=speaker_chars.get("gender"),
                age_estimate=speaker_chars.get("age_estimate"),
                confidence_level=speaker_chars.get("confidence"),
                vocal_confidence=quality_score * clarity,
                stress_indicators=stress_indicators,
                stress_score=stress_score,
                dominance_score=dominance_score,
                engagement_level=engagement_level,
                communication_style=communication_style,
                pitch_baseline=features.get("pitch_mean"),
                pitch_variability=features.get("pitch_std", 0.0),
                volume_baseline=features.get("rms_energy"),
                volume_variability=features.get("energy_std", 0.0),
                speaking_rate=speech_patterns.words_per_minute,
                filler_word_rate=speech_patterns.filler_word_percentage / 100.0 * 60,
                hesitation_rate=speech_patterns.pause_frequency,
                pause_frequency=speech_patterns.pause_frequency,
                emotional_stability=emotional_stability,
                vocal_stability=vocal_stability
            )

            speaker_analyses[speaker_id] = analysis

        # Calculate percentages
        total_time = sum(a.total_speaking_time for a in speaker_analyses.values())
        if total_time > 0:
            for analysis in speaker_analyses.values():
                analysis.percentage_of_conversation = (
                    analysis.total_speaking_time / total_time * 100
                )

        return speaker_analyses

    def _extract_speaker_features(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Extract features for a specific speaker's audio segment"""
        import librosa
        import numpy as np

        if len(audio) < sr * 0.5:  # Too short
            return {"duration": len(audio) / sr}

        features = {
            "duration": len(audio) / sr,
            "rms_energy": float(np.sqrt(np.mean(audio**2))),
            "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(audio))),
        }

        # Pitch features
        try:
            pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, threshold=0.1)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)

            if pitch_values:
                features["pitch_mean"] = float(np.mean(pitch_values))
                features["pitch_std"] = float(np.std(pitch_values))
                features["pitch_median"] = float(np.median(pitch_values))
                features["pitch_min"] = float(np.min(pitch_values))
                features["pitch_max"] = float(np.max(pitch_values))
                features["pitch_range"] = features["pitch_max"] - features["pitch_min"]
            else:
                features["pitch_mean"] = 0.0
                features["pitch_std"] = 0.0
                features["pitch_median"] = 0.0
                features["pitch_min"] = 0.0
                features["pitch_max"] = 0.0
                features["pitch_range"] = 0.0
        except Exception as e:
            logger.warning(f"Pitch extraction failed: {e}")
            features["pitch_mean"] = 0.0
            features["pitch_std"] = 0.0

        # Spectral features
        try:
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            features["spectral_centroid_mean"] = float(np.mean(spectral_centroids))
            features["spectral_centroid_std"] = float(np.std(spectral_centroids))

            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))

            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            features["spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))
        except Exception as e:
            logger.warning(f"Spectral feature extraction failed: {e}")

        # Energy variation
        try:
            frame_length = int(0.025 * sr)
            hop_length = int(0.010 * sr)
            rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
            features["energy_std"] = float(np.std(rms))
            features["energy_mean"] = float(np.mean(rms))
        except Exception as e:
            logger.warning(f"Energy extraction failed: {e}")
            features["energy_std"] = 0.0
            features["energy_mean"] = 0.0

        return features

    def _calculate_dominance_score(
        self,
        features: Dict[str, Any],
        speech_patterns: SpeechPatterns
    ) -> float:
        """Calculate dominance score based on audio characteristics"""
        score = 0.0

        # Volume (louder = more dominant)
        if features.get("rms_energy", 0) > 0.3:
            score += 0.3

        # Pitch (higher pitch variation = more expressive/dominant)
        if features.get("pitch_std", 0) > 50:
            score += 0.2

        # Speech rate (faster can indicate dominance)
        if speech_patterns.words_per_minute > 140:
            score += 0.2

        # Energy variation (dynamic range indicates assertiveness)
        if features.get("energy_std", 0) > 0.1:
            score += 0.3

        return min(1.0, score)

    def _calculate_engagement_level(
        self,
        features: Dict[str, Any],
        speech_patterns: SpeechPatterns
    ) -> float:
        """Calculate engagement level based on vocal activity"""
        score = 0.0

        # High energy variation indicates engagement
        if features.get("energy_std", 0) > 0.08:
            score += 0.3

        # Moderate speech rate (not too fast, not too slow)
        if 100 <= speech_patterns.words_per_minute <= 160:
            score += 0.3

        # High pitch variation indicates expressiveness
        if features.get("pitch_std", 0) > 30:
            score += 0.2

        # Low filler words indicate focus
        if speech_patterns.filler_word_percentage < 10:
            score += 0.2

        return min(1.0, score)

    def _determine_communication_style(
        self,
        features: Dict[str, Any],
        speech_patterns: SpeechPatterns
    ) -> str:
        """Determine communication style based on vocal characteristics"""
        pitch_var = features.get("pitch_std", 0) / 100  # Normalize
        speech_rate = speech_patterns.words_per_minute / 150  # Normalize
        volume_var = features.get("energy_std", 0) * 2  # Normalize
        pause_freq = speech_patterns.pause_frequency / 10  # Normalize

        # Calculate scores for each style
        scores = {}

        for style, params in self.communication_styles.items():
            score = 0.0
            pitch_low, pitch_high = params["pitch_variation"]
            rate_low, rate_high = params["speech_rate"]
            vol_low, vol_high = params["volume_variation"]
            pause_low, pause_high = params["pause_frequency"]

            # Check pitch variation
            if pitch_low <= pitch_var <= pitch_high:
                score += 0.25

            # Check speech rate
            if rate_low <= speech_rate <= rate_high:
                score += 0.25

            # Check volume variation
            if vol_low <= volume_var <= vol_high:
                score += 0.25

            # Check pause frequency
            if pause_low <= pause_freq <= pause_high:
                score += 0.25

            scores[style] = score

        # Return style with highest score
        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        else:
            return "neutral"

    def _calculate_emotional_stability(self, features: Dict[str, Any]) -> float:
        """Calculate emotional stability based on feature consistency"""
        # Pitch consistency
        pitch_mean = features.get("pitch_mean", 0)
        pitch_std = features.get("pitch_std", 0)

        if pitch_mean > 0:
            pitch_cv = pitch_std / pitch_mean  # Coefficient of variation
            pitch_stability = max(0.0, 1.0 - pitch_cv)
        else:
            pitch_stability = 0.5

        # Energy consistency
        energy_mean = features.get("energy_mean", 0)
        energy_std = features.get("energy_std", 0)

        if energy_mean > 0:
            energy_cv = energy_std / energy_mean
            energy_stability = max(0.0, 1.0 - energy_cv)
        else:
            energy_stability = 0.5

        # Average stability
        return (pitch_stability + energy_stability) / 2

    def _calculate_vocal_stability(self, features: Dict[str, Any]) -> float:
        """Calculate vocal stability (how consistent voice quality is)"""
        # Lower standard deviations indicate more stability

        stability_factors = []

        # Pitch stability
        pitch_cv = features.get("pitch_std", 0) / max(features.get("pitch_mean", 1), 1)
        pitch_stability = max(0.0, 1.0 - min(pitch_cv, 1.0))
        stability_factors.append(pitch_stability)

        # Energy stability
        energy_cv = features.get("energy_std", 0) / max(features.get("energy_mean", 0.1), 0.1)
        energy_stability = max(0.0, 1.0 - min(energy_cv, 1.0))
        stability_factors.append(energy_stability)

        return sum(stability_factors) / len(stability_factors) if stability_factors else 0.5

    def compare_speakers(
        self,
        speaker1_analysis: SpeakerAnalysis,
        speaker2_analysis: SpeakerAnalysis
    ) -> SpeakerComparison:
        """
        Compare two speakers based on their analyses.

        Args:
            speaker1_analysis: Analysis for first speaker
            speaker2_analysis: Analysis for second speaker

        Returns:
            SpeakerComparison with comparison metrics
        """
        # Pitch similarity
        pitch1 = speaker1_analysis.pitch_baseline or 0
        pitch2 = speaker2_analysis.pitch_baseline or 0
        if pitch1 > 0 and pitch2 > 0:
            pitch_diff = abs(pitch1 - pitch2) / max(pitch1, pitch2)
            pitch_similarity = max(0.0, 1.0 - pitch_diff)
        else:
            pitch_similarity = 0.0

        # Speaking rate similarity
        rate1 = speaker1_analysis.speaking_rate or 0
        rate2 = speaker2_analysis.speaking_rate or 0
        if rate1 > 0 and rate2 > 0:
            rate_diff = abs(rate1 - rate2) / max(rate1, rate2)
            speaking_rate_similarity = max(0.0, 1.0 - rate_diff)
        else:
            speaking_rate_similarity = 0.0

        # Emotional pattern similarity
        emotion1 = speaker1_analysis.emotional_tone.primary_emotion
        emotion2 = speaker2_analysis.emotional_tone.primary_emotion
        emotional_pattern_similarity = 1.0 if emotion1 == emotion2 else 0.5

        # Overall similarity
        overall_similarity = (
            pitch_similarity * 0.3 +
            speaking_rate_similarity * 0.3 +
            emotional_pattern_similarity * 0.4
        )

        # Generate recommendations
        recommendations = []
        if pitch_similarity > 0.8:
            recommendations.append("Similar pitch ranges - voices may be difficult to distinguish")

        if overall_similarity < 0.3:
            recommendations.append("Very different communication styles - potential for conflict")

        if speaker1_analysis.dominance_score > 0.7 and speaker2_analysis.dominance_score > 0.7:
            recommendations.append("Both speakers show dominance - monitor for competition")

        return SpeakerComparison(
            speaker1_id=speaker1_analysis.speaker_id,
            speaker2_id=speaker2_analysis.speaker_id,
            pitch_similarity=pitch_similarity,
            speaking_rate_similarity=speaking_rate_similarity,
            emotional_pattern_similarity=emotional_pattern_similarity,
            overall_similarity=overall_similarity,
            turn_taking_harmony=0.5,  # Would need turn-taking data
            interruption_rate=0.0,  # Would need overlap/interruption detection
            overlap_percentage=0.0,
            mutual_understanding=0.5,  # Would need response pattern analysis
            conversation_flow=0.5,
            recommendations=recommendations
        )


# Example usage
if __name__ == "__main__":
    # Analyze audio file
    analyzer = AudioAnalyzer()
    result = analyzer.analyze_audio("audio.wav")

    print(f"Primary emotion: {result.emotional_tone.primary_emotion}")
    print(f"Stress score: {result.stress_score:.1%}")
    print(f"Audio quality: {result.audio_quality_score:.1%}")
    print(f"Speech rate: {result.speech_patterns.words_per_minute:.1f} WPM")
    print(f"Stress indicators: {', '.join(result.stress_indicators)}")
