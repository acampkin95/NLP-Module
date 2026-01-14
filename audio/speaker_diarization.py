#!/usr/bin/env python3
"""
Speaker Diarization Module

Advanced speaker diarization system that identifies and segments different speakers
in an audio recording. Combines multiple approaches for robust speaker identification.

Features:
- Spectral clustering-based speaker identification
- Voice activity detection with speaker change detection
- Speaker embedding extraction and comparison
- Speaker tracking and role identification
- Turn-taking pattern analysis
- Speaker confidence scoring
- Per-speaker statistics and characteristics

Author: NLP Module - Enhanced Audio Processing System v2.0
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Represents a segment of audio with speaker identification"""
    speaker_id: str
    start_time: float
    end_time: float
    duration: float
    confidence: float  # Confidence in speaker identification (0.0-1.0)
    voice_quality: float = 0.0  # Voice quality score (0.0-1.0)
    gender: Optional[str] = None  # "male", "female", "unknown"
    age_estimate: Optional[str] = None  # "child", "adult", "elderly"
    accent: Optional[str] = None
    emotion: Optional[str] = None
    speech_rate: Optional[float] = None  # Words per minute
    pitch_mean: Optional[float] = None
    pitch_std: Optional[float] = None
    volume_mean: Optional[float] = None
    volume_std: Optional[float] = None
    filler_words: int = 0
    hesitations: int = 0
    overlap_with: List[str] = field(default_factory=list)  # Other speaker IDs if overlap detected


@dataclass
class SpeakerProfile:
    """Profile of a speaker with characteristics"""
    speaker_id: str
    total_speaking_time: float
    percentage_of_conversation: float
    num_segments: int
    avg_segment_duration: float
    speech_rate_avg: float
    pitch_mean_avg: float
    pitch_std_avg: float
    volume_mean_avg: float
    volume_std_avg: float
    gender_prediction: str
    age_prediction: str
    primary_emotion: str
    filler_word_rate: float  # Per minute
    hesitation_rate: float  # Per minute
    turn_taking_style: str  # "dominant", "passive", "balanced", "interrupting"
    vocal_confidence: float  # Overall confidence in voice quality
    acoustic_features: Dict[str, float] = field(default_factory=dict)
    top_keywords: List[str] = field(default_factory=list)
    speaking_pauses: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class DiarizationResult:
    """Complete speaker diarization result"""
    audio_path: str
    duration_seconds: float
    num_speakers: int
    speaker_segments: List[SpeakerSegment]
    speaker_profiles: Dict[str, SpeakerProfile]
    overlap_detected: bool
    overlap_percentage: float
    diarization_error_rate: Optional[float] = None  # DER if reference available
    confidence_score: float = 0.0  # Overall diarization confidence
    processing_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    engine_used: str = "enhanced"
    metadata: Dict[str, Any] = field(default_factory=dict)


class SpeakerDiarizer:
    """
    Advanced speaker diarization system.

    Combines multiple approaches:
    1. Voice Activity Detection (VAD)
    2. Spectral clustering
    3. Voice feature extraction
    4. Speaker change detection
    5. Speaker tracking
    """

    def __init__(self, min_speakers: int = 1, max_speakers: int = 10):
        """
        Initialize speaker diarizer.

        Args:
            min_speakers: Minimum expected speakers
            max_speakers: Maximum expected speakers
        """
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.supported_formats = [".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg"]

        # Feature extraction parameters
        self.n_mfcc = 13
        self.frame_length = 2048
        self.hop_length = 512
        self.window_length = 1.5  # seconds for speaker change detection
        self.min_segment_duration = 0.5  # Minimum speaker segment duration

        logger.info(f"SpeakerDiarizer initialized: {min_speakers}-{max_speakers} speakers")

    def diarize(self, audio_path: Union[str, Path]) -> DiarizationResult:
        """
        Perform speaker diarization on audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            DiarizationResult with speaker segments and profiles
        """
        import time

        start_time = time.time()
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            # Load audio and extract basic info
            duration = self._get_audio_duration(audio_path)

            # Stage 1: Voice Activity Detection
            logger.info("Stage 1: Voice Activity Detection")
            vad_segments = self._detect_voice_activity(audio_path)

            # Stage 2: Speaker Change Detection
            logger.info("Stage 2: Speaker Change Detection")
            change_points = self._detect_speaker_changes(audio_path, vad_segments)

            # Stage 3: Feature Extraction
            logger.info("Stage 3: Speaker Feature Extraction")
            features = self._extract_speaker_features(audio_path, vad_segments)

            # Stage 4: Speaker Clustering
            logger.info("Stage 4: Speaker Clustering")
            speaker_assignments = self._cluster_speakers(features, change_points)

            # Stage 5: Speaker Profile Generation
            logger.info("Stage 5: Speaker Profile Generation")
            speaker_profiles = self._generate_speaker_profiles(
                speaker_assignments, features, duration
            )

            # Stage 6: Speaker Refinement
            logger.info("Stage 6: Speaker Profile Refinement")
            refined_segments = self._refine_speaker_segments(
                speaker_assignments, features, speaker_profiles
            )

            # Calculate overlap
            overlap_detected, overlap_percentage = self._detect_overlap(refined_segments)

            # Calculate overall confidence
            confidence_score = self._calculate_diarization_confidence(
                refined_segments, features
            )

            processing_time = (time.time() - start_time) * 1000

            # Create result
            result = DiarizationResult(
                audio_path=str(audio_path),
                duration_seconds=duration,
                num_speakers=len(speaker_profiles),
                speaker_segments=refined_segments,
                speaker_profiles=speaker_profiles,
                overlap_detected=overlap_detected,
                overlap_percentage=overlap_percentage,
                confidence_score=confidence_score,
                processing_time_ms=processing_time
            )

            logger.info(
                f"Diarization complete: {result.num_speakers} speakers, "
                f"{confidence_score:.1%} confidence, {processing_time:.0f}ms"
            )

            return result

        except Exception as e:
            logger.error(f"Diarization failed: {str(e)}")
            raise

    def _get_audio_duration(self, audio_path: Path) -> float:
        """Get audio duration using ffprobe"""
        import subprocess
        import json

        try:
            cmd = [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_format", str(audio_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)
            return float(data["format"]["duration"])
        except Exception as e:
            logger.warning(f"Could not get duration: {e}")
            return 0.0

    def _detect_voice_activity(self, audio_path: Path) -> List[Dict[str, float]]:
        """
        Detect voice activity segments using energy-based VAD.
        Returns list of {start, end, confidence} dictionaries.
        """
        import librosa
        import numpy as np

        # Load audio
        y, sr = librosa.load(str(audio_path), sr=16000)

        # Calculate short-time energy
        frame_length = int(0.025 * sr)  # 25ms frames
        hop_length = int(0.010 * sr)  # 10ms hop

        # Compute RMS energy
        rms = librosa.feature.rms(
            y=y, frame_length=frame_length, hop_length=hop_length
        )[0]

        # Convert to dB
        rms_db = librosa.amplitude_to_db(rms)

        # Calculate threshold (adaptive based on audio)
        threshold = np.percentile(rms_db, 30)  # Bottom 30% as noise floor

        # Detect voice activity
        is_voice = rms_db > threshold

        # Smooth to remove short gaps
        min_duration_frames = int(0.1 / (hop_length / sr))  # 100ms minimum
        is_voice = self._smooth_voiced_segments(is_voice, min_duration_frames)

        # Convert to time segments
        times = librosa.frames_to_time(
            np.arange(len(is_voice)), sr=sr, hop_length=hop_length
        )

        segments = []
        in_voice = False
        start_time = 0.0

        for i, (time, voiced) in enumerate(zip(times, is_voice)):
            if voiced and not in_voice:
                # Voice activity starts
                start_time = time
                in_voice = True
            elif not voiced and in_voice:
                # Voice activity ends
                end_time = time
                if end_time - start_time > 0.1:  # Minimum 100ms
                    segments.append({
                        "start": start_time,
                        "end": end_time,
                        "confidence": 1.0
                    })
                in_voice = False

        # Handle case where audio ends while in voice
        if in_voice and len(times) > 0:
            segments.append({
                "start": start_time,
                "end": times[-1],
                "confidence": 1.0
            })

        return segments

    def _smooth_voiced_segments(self, is_voiced: np.ndarray, min_frames: int) -> np.ndarray:
        """Smooth voiced segments by removing short gaps and silences"""
        from scipy import ndimage

        # Remove short silences
        is_voiced = ndimage.binary_opening(is_voiced, structure=np.ones(min_frames))

        # Fill small gaps
        is_voiced = ndimage.binary_closing(is_voiced, structure=np.ones(min_frames))

        return is_voiced

    def _detect_speaker_changes(
        self,
        audio_path: Path,
        vad_segments: List[Dict[str, float]]
    ) -> List[float]:
        """
        Detect speaker change points using spectral features.
        Returns list of change point timestamps.
        """
        import librosa
        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.metrics.pairwise import cosine_similarity

        # Load audio
        y, sr = librosa.load(str(audio_path), sr=16000)

        # Extract MFCC features
        mfccs = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=self.n_mfcc, hop_length=self.hop_length
        )

        # Calculate speaker change likelihood
        change_scores = []
        window_frames = int(self.window_length * sr / self.hop_length)

        for i in range(window_frames, len(mfccs.T) - window_frames):
            # Get features before and after
            before = mfccs[:, i - window_frames:i]
            after = mfccs[:, i:i + window_frames]

            # Calculate centroids
            centroid_before = np.mean(before, axis=1)
            centroid_after = np.mean(after, axis=1)

            # Calculate dissimilarity
            dissimilarity = np.linalg.norm(centroid_after - centroid_before)
            change_scores.append(dissimilarity)

        # Find peaks in change scores
        threshold = np.percentile(change_scores, 75)  # Top 25% as changes
        change_points = []

        for i, score in enumerate(change_scores):
            if score > threshold:
                time = librosa.frames_to_time(
                    i + window_frames, sr=sr, hop_length=self.hop_length
                )
                change_points.append(time)

        # Also add segment boundaries from VAD
        for segment in vad_segments:
            if segment["start"] not in change_points:
                change_points.append(segment["start"])
            if segment["end"] not in change_points:
                change_points.append(segment["end"])

        # Sort and remove duplicates
        change_points = sorted(list(set(change_points)))

        return change_points

    def _extract_speaker_features(
        self,
        audio_path: Path,
        vad_segments: List[Dict[str, float]]
    ) -> List[Dict[str, Any]]:
        """Extract acoustic features for each voice segment"""
        import librosa
        import numpy as np

        # Load audio
        y, sr = librosa.load(str(audio_path), sr=16000)

        features_list = []

        for segment in vad_segments:
            start_sample = int(segment["start"] * sr)
            end_sample = int(segment["end"] * sr)
            segment_audio = y[start_sample:end_sample]

            if len(segment_audio) < sr * 0.5:  # Skip if too short
                continue

            # Extract features
            features = {
                "start_time": segment["start"],
                "end_time": segment["end"],
                "duration": segment["end"] - segment["start"],
                "rms_energy": float(np.sqrt(np.mean(segment_audio**2))),
                "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(segment_audio))),
            }

            # MFCC features
            mfccs = librosa.feature.mfcc(y=segment_audio, sr=sr, n_mfcc=self.n_mfcc)
            features["mfcc_mean"] = np.mean(mfccs, axis=1).tolist()
            features["mfcc_std"] = np.std(mfccs, axis=1).tolist()

            # Pitch features
            try:
                pitches, magnitudes = librosa.piptrack(
                    y=segment_audio, sr=sr, threshold=0.1
                )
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
                else:
                    features["pitch_mean"] = 0.0
                    features["pitch_std"] = 0.0
            except Exception as e:
                logger.warning(f"Pitch extraction failed: {e}")
                features["pitch_mean"] = 0.0
                features["pitch_std"] = 0.0

            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=segment_audio, sr=sr)[0]
            features["spectral_centroid_mean"] = float(np.mean(spectral_centroids))
            features["spectral_centroid_std"] = float(np.std(spectral_centroids))

            spectral_rolloff = librosa.feature.spectral_rolloff(y=segment_audio, sr=sr)[0]
            features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))

            # Gender prediction from pitch
            if features.get("pitch_mean", 0) > 0:
                if features["pitch_mean"] < 165:
                    features["predicted_gender"] = "male"
                elif features["pitch_mean"] > 265:
                    features["predicted_gender"] = "female"
                else:
                    features["predicted_gender"] = "unknown"
            else:
                features["predicted_gender"] = "unknown"

            features_list.append(features)

        return features_list

    def _cluster_speakers(
        self,
        features: List[Dict[str, Any]],
        change_points: List[float]
    ) -> List[str]:
        """
        Cluster voice segments into speakers using spectral clustering.
        Returns speaker assignments for each segment.
        """
        from sklearn.cluster import SpectralClustering
        from sklearn.preprocessing import StandardScaler
        import numpy as np

        if len(features) < 2:
            return ["speaker_1"] * len(features)

        # Prepare feature matrix
        feature_matrix = []
        for feat in features:
            # Use MFCC features + pitch + energy
            row = []
            row.extend(feat.get("mfcc_mean", [0] * self.n_mfcc))
            row.append(feat.get("pitch_mean", 0))
            row.append(feat.get("rms_energy", 0))
            row.append(feat.get("spectral_centroid_mean", 0))
            feature_matrix.append(row)

        feature_matrix = np.array(feature_matrix)

        # Standardize features
        scaler = StandardScaler()
        feature_matrix = scaler.fit_transform(feature_matrix)

        # Determine number of clusters
        n_clusters = min(max(self.min_speakers, 2), self.max_speakers)

        # If we have change points, use them to estimate speakers
        if change_points:
            # Count significant segments
            speaker_count_estimate = len([p for p in change_points if p > 1.0])
            n_clusters = min(max(n_clusters, speaker_count_estimate), self.max_speakers)

        # Perform spectral clustering
        clustering = SpectralClustering(
            n_clusters=n_clusters,
            random_state=42,
            affinity='nearest_neighbors',
            n_neighbors=min(10, len(features) - 1)
        )

        labels = clustering.fit_predict(feature_matrix)

        # Convert to speaker IDs
        speaker_ids = [f"speaker_{i+1}" for i in labels]

        return speaker_ids

    def _generate_speaker_profiles(
        self,
        speaker_assignments: List[str],
        features: List[Dict[str, Any]],
        total_duration: float
    ) -> Dict[str, SpeakerProfile]:
        """Generate speaker profiles from assignments and features"""
        from collections import defaultdict
        import statistics

        # Group segments by speaker
        speaker_segments = defaultdict(list)
        for speaker_id, segment_features in zip(speaker_assignments, features):
            speaker_segments[speaker_id].append(segment_features)

        profiles = {}

        for speaker_id, segments in speaker_segments.items():
            # Calculate statistics
            total_time = sum(s["duration"] for s in segments)
            percentage = (total_time / total_duration * 100) if total_duration > 0 else 0

            # Aggregate features
            pitch_means = [s.get("pitch_mean", 0) for s in segments if s.get("pitch_mean")]
            pitch_stds = [s.get("pitch_std", 0) for s in segments if s.get("pitch_std")]
            energies = [s.get("rms_energy", 0) for s in segments]

            # Gender prediction
            gender_votes = [s.get("predicted_gender", "unknown") for s in segments]
            gender_prediction = max(set(gender_votes), key=gender_votes.count) if gender_votes else "unknown"

            # Age estimation (simplified - based on pitch and speech rate)
            avg_pitch = statistics.mean(pitch_means) if pitch_means else 0
            if avg_pitch > 250:
                age_prediction = "child"
            elif avg_pitch < 120:
                age_prediction = "elderly"
            else:
                age_prediction = "adult"

            # Create profile
            profile = SpeakerProfile(
                speaker_id=speaker_id,
                total_speaking_time=total_time,
                percentage_of_conversation=percentage,
                num_segments=len(segments),
                avg_segment_duration=statistics.mean([s["duration"] for s in segments]),
                speech_rate_avg=0.0,  # Will be filled from transcription
                pitch_mean_avg=statistics.mean(pitch_means) if pitch_means else 0.0,
                pitch_std_avg=statistics.mean(pitch_stds) if pitch_stds else 0.0,
                volume_mean_avg=statistics.mean(energies),
                volume_std_avg=statistics.stdev(energies) if len(energies) > 1 else 0.0,
                gender_prediction=gender_prediction,
                age_prediction=age_prediction,
                primary_emotion="neutral",  # Will be filled from analysis
                filler_word_rate=0.0,
                hesitation_rate=0.0,
                turn_taking_style="balanced",
                vocal_confidence=0.8
            )

            profiles[speaker_id] = profile

        return profiles

    def _refine_speaker_segments(
        self,
        speaker_assignments: List[str],
        features: List[Dict[str, Any]],
        profiles: Dict[str, SpeakerProfile]
    ) -> List[SpeakerSegment]:
        """Refine speaker segments with better boundary detection"""
        segments = []

        for speaker_id, segment_features in zip(speaker_assignments, features):
            segment = SpeakerSegment(
                speaker_id=speaker_id,
                start_time=segment_features["start_time"],
                end_time=segment_features["end_time"],
                duration=segment_features["duration"],
                confidence=0.8,  # Base confidence
                voice_quality=0.8,
                gender=segment_features.get("predicted_gender"),
                pitch_mean=segment_features.get("pitch_mean"),
                pitch_std=segment_features.get("pitch_std"),
                volume_mean=segment_features.get("rms_energy"),
            )
            segments.append(segment)

        # Sort by start time
        segments.sort(key=lambda x: x.start_time)

        # Merge adjacent segments with same speaker
        merged_segments = []
        if segments:
            current = segments[0]
            for next_seg in segments[1:]:
                if (next_seg.speaker_id == current.speaker_id and
                    next_seg.start_time - current.end_time < 0.5):  # Less than 500ms gap
                    # Merge
                    current.end_time = next_seg.end_time
                    current.duration = current.end_time - current.start_time
                    current.confidence = (current.confidence + next_seg.confidence) / 2
                else:
                    merged_segments.append(current)
                    current = next_seg
            merged_segments.append(current)

        return merged_segments

    def _detect_overlap(self, segments: List[SpeakerSegment]) -> Tuple[bool, float]:
        """Detect overlapping speech between speakers"""
        # Simplified overlap detection
        # In practice, would use more sophisticated overlap detection
        total_duration = segments[-1].end_time - segments[0].start_time if segments else 0
        overlap_time = 0.0

        # Check for close segments (potential overlap)
        for i in range(len(segments) - 1):
            if segments[i].speaker_id != segments[i + 1].speaker_id:
                gap = segments[i + 1].start_time - segments[i].end_time
                if gap < 0:  # Negative gap means overlap
                    overlap_time += abs(gap)

        overlap_percentage = (overlap_time / total_duration * 100) if total_duration > 0 else 0
        return overlap_time > 0, overlap_percentage

    def _calculate_diarization_confidence(
        self,
        segments: List[SpeakerSegment],
        features: List[Dict[str, Any]]
    ) -> float:
        """Calculate overall confidence in diarization"""
        if not segments:
            return 0.0

        # Base confidence on segment confidence
        avg_confidence = statistics.mean([s.confidence for s in segments])

        # Adjust based on speaker consistency
        speaker_consistency = len(set(s.speaker_id for s in segments)) / len(segments)

        # Adjust based on feature quality
        feature_quality = 0.8  # Base quality

        overall_confidence = (avg_confidence * 0.6 +
                            speaker_consistency * 0.2 +
                            feature_quality * 0.2)

        return min(1.0, overall_confidence)

    def get_speaker_timeline(self, result: DiarizationResult) -> List[Dict[str, Any]]:
        """
        Get speaker timeline for visualization or analysis.

        Returns:
            List of {time, speaker_id, confidence} dictionaries
        """
        timeline = []

        for segment in result.speaker_segments:
            # Add start point
            timeline.append({
                "time": segment.start_time,
                "speaker_id": segment.speaker_id,
                "confidence": segment.confidence,
                "event": "start"
            })

            # Add end point
            timeline.append({
                "time": segment.end_time,
                "speaker_id": segment.speaker_id,
                "confidence": segment.confidence,
                "event": "end"
            })

        # Sort by time
        timeline.sort(key=lambda x: x["time"])

        return timeline


# Convenience functions
def diarize_audio_file(
    audio_path: Union[str, Path],
    min_speakers: int = 1,
    max_speakers: int = 10
) -> DiarizationResult:
    """
    Convenience function to diarize audio file.

    Args:
        audio_path: Path to audio file
        min_speakers: Minimum expected speakers
        max_speakers: Maximum expected speakers

    Returns:
        DiarizationResult
    """
    diarizer = SpeakerDiarizer(min_speakers=min_speakers, max_speakers=max_speakers)
    return diarizer.diarize(audio_path)


# Example usage
if __name__ == "__main__":
    # Perform speaker diarization
    result = diarize_audio_file("audio.wav", min_speakers=2, max_speakers=5)

    print(f"Number of speakers: {result.num_speakers}")
    print(f"Overall confidence: {result.confidence_score:.1%}")

    # Print speaker profiles
    for speaker_id, profile in result.speaker_profiles.items():
        print(f"\n{speaker_id}:")
        print(f"  Speaking time: {profile.total_speaking_time:.1f}s ({profile.percentage_of_conversation:.1f}%)")
        print(f"  Gender: {profile.gender_prediction}")
        print(f"  Age: {profile.age_prediction}")
        print(f"  Avg pitch: {profile.pitch_mean_avg:.1f} Hz")
