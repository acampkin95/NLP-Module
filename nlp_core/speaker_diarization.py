#!/usr/bin/env python3
"""
Speaker Diarization Analyzer

Identifies and segments speech by speaker in multi-speaker audio/text scenarios.
Provides speaker attribution, turn-taking analysis, and conversation structure.

Features:
- Speaker identification and clustering
- Turn-taking pattern analysis
- Overlap detection
- Speaker role classification
- Conversation dynamics metrics
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class SpeakerTurn:
    """Represents a single speaker turn in conversation"""
    speaker_id: str
    start_time: Optional[float]
    end_time: Optional[float]
    text: str
    word_count: int
    sentiment: Optional[Dict[str, float]]
    role: Optional[str]  # e.g., "questioner", "responder", "interrupter"


@dataclass
class DiarizationResult:
    """Complete diarization analysis result"""
    total_speakers: int
    speaker_turns: List[SpeakerTurn]
    speaker_roles: Dict[str, str]
    conversation_dynamics: Dict[str, Any]
    overlap_periods: List[Tuple[float, float]]
    speaking_time_by_speaker: Dict[str, float]
    turn_taking_patterns: Dict[str, Any]
    confidence: float


class SpeakerDiarizationAnalyzer:
    """
    Analyzes conversations to identify speakers and their speaking patterns.

    Supports both:
    1. Audio-based diarization (with timestamps)
    2. Text-based diarization (speaker attribution patterns)
    """

    def __init__(self):
        self.min_turn_duration = 0.5  # seconds
        self.silence_threshold = 1.0  # seconds
        self.overlap_threshold = 0.3  # seconds

        # Speaker role patterns
        self.role_patterns = {
            'questioner': [
                r'\?$',
                r'^(what|how|why|when|where|who|which|can|could|would|will)',
                r'do you think',
                r'what if',
                r'how about'
            ],
            'responder': [
                r'^(yes|no|yeah|ok|okay|absolutely)',
                r'i think',
                r'in my opinion',
                r'believe that'
            ],
            'interrupter': [
                r'^(but|however|actually|wait)',
                r'that\'s not right',
                r'let me clarify'
            ],
            'leader': [
                r'^(let\'s|we should|we need to)',
                r'follow up',
                r'moving on',
                r'next item'
            ]
        }

    def analyze(
        self,
        text: str,
        audio_metadata: Optional[Dict[str, Any]] = None,
        speaker_hints: Optional[List[str]] = None
    ) -> DiarizationResult:
        """
        Perform speaker diarization on conversation text.

        Args:
            text: Conversation transcript or text
            audio_metadata: Optional audio timing info
            speaker_hints: Optional list of expected speakers

        Returns:
            DiarizationResult with speaker analysis
        """
        # Parse text for speaker indicators
        turns = self._parse_speaker_turns(text, audio_metadata)

        # Identify unique speakers
        speakers = self._identify_speakers(turns, speaker_hints)

        # Classify speaker roles
        speaker_roles = self._classify_speaker_roles(turns)

        # Calculate conversation dynamics
        dynamics = self._analyze_conversation_dynamics(turns)

        # Detect overlaps
        overlaps = self._detect_overlaps(turns)

        # Calculate speaking time
        speaking_time = self._calculate_speaking_time(turns)

        # Analyze turn-taking patterns
        patterns = self._analyze_turn_taking(turns)

        # Calculate confidence score
        confidence = self._calculate_confidence(turns, speakers)

        return DiarizationResult(
            total_speakers=len(speakers),
            speaker_turns=turns,
            speaker_roles=speaker_roles,
            conversation_dynamics=dynamics,
            overlap_periods=overlaps,
            speaking_time_by_speaker=speaking_time,
            turn_taking_patterns=patterns,
            confidence=confidence
        )

    def _parse_speaker_turns(
        self,
        text: str,
        audio_metadata: Optional[Dict[str, Any]]
    ) -> List[SpeakerTurn]:
        """Parse text into speaker turns"""
        turns = []

        # Check for explicit speaker markers
        speaker_patterns = [
            r'\[([^\]]+)\]:\s*(.+?)(?=\n\[|\n\n|$)',
            r'([A-Z][a-z]+):\s*(.+?)(?=\n[A-Z][a-z]+:|\n\n|$)',
            r'Speaker\s+(\d+):\s*(.+?)(?=\nSpeaker|\n\n|$)'
        ]

        for pattern in speaker_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE | re.DOTALL)
            for match in matches:
                speaker_id = match.group(1)
                content = match.group(2).strip()

                # Extract timing if available
                start_time, end_time = self._extract_timing(match, audio_metadata)

                turn = SpeakerTurn(
                    speaker_id=speaker_id,
                    start_time=start_time,
                    end_time=end_time,
                    text=content,
                    word_count=len(content.split()),
                    sentiment=None,  # Will be filled by sentiment analyzer
                    role=None
                )
                turns.append(turn)

        # If no explicit speakers found, infer from context
        if not turns:
            turns = self._infer_speakers_from_context(text)

        return turns

    def _extract_timing(
        self,
        match: re.Match,
        audio_metadata: Optional[Dict[str, Any]]
    ) -> Tuple[Optional[float], Optional[float]]:
        """Extract timing information from match and metadata"""
        # Placeholder for timing extraction
        # In real implementation, would parse timestamp markers
        return None, None

    def _infer_speakers_from_context(self, text: str) -> List[SpeakerTurn]:
        """Infer speaker turns from conversation patterns when explicit markers absent"""
        turns = []
        paragraphs = text.split('\n\n')

        speaker_id = "Speaker_A"
        turn_count = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Detect turn-taking patterns
            if self._is_new_turn(para, turn_count):
                # Alternate between speakers
                speaker_id = "Speaker_A" if turn_count % 2 == 0 else "Speaker_B"
                turn_count += 1

            turn = SpeakerTurn(
                speaker_id=speaker_id,
                start_time=None,
                end_time=None,
                text=para,
                word_count=len(para.split()),
                sentiment=None,
                role=None
            )
            turns.append(turn)

        return turns

    def _is_new_turn(self, paragraph: str, turn_count: int) -> bool:
        """Determine if paragraph represents a new turn"""
        # New turn indicators
        indicators = [
            paragraph.startswith(('Yes', 'No', 'Okay', 'Well', 'So')),
            paragraph.endswith('?'),
            len(paragraph) < 50 and turn_count > 0
        ]
        return any(indicators)

    def _identify_speakers(
        self,
        turns: List[SpeakerTurn],
        hints: Optional[List[str]]
    ) -> List[str]:
        """Identify unique speakers in conversation"""
        speakers = set()

        for turn in turns:
            speakers.add(turn.speaker_id)

        # Add hints if provided
        if hints:
            for hint in hints:
                speakers.add(hint)

        return sorted(list(speakers))

    def _classify_speaker_roles(
        self,
        turns: List[SpeakerTurn]
    ) -> Dict[str, str]:
        """Classify role for each speaker"""
        speaker_stats = {}

        for turn in turns:
            speaker = turn.speaker_id
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    'questions': 0,
                    'answers': 0,
                    'interruptions': 0,
                    'leadership': 0,
                    'total_turns': 0
                }

            stats = speaker_stats[speaker]
            stats['total_turns'] += 1

            # Count questions
            if turn.text.strip().endswith('?'):
                stats['questions'] += 1

            # Check for response patterns
            if any(turn.text.lower().startswith(prefix)
                   for prefix in ['yes', 'no', 'i think', 'in my opinion']):
                stats['answers'] += 1

            # Check for leadership
            if any(turn.text.lower().startswith(prefix)
                   for prefix in ['let\'s', 'we should', 'next', 'moving']):
                stats['leadership'] += 1

        # Classify roles based on statistics
        roles = {}
        for speaker, stats in speaker_stats.items():
            q_ratio = stats['questions'] / max(stats['total_turns'], 1)
            leadership_ratio = stats['leadership'] / max(stats['total_turns'], 1)

            if leadership_ratio > 0.2:
                roles[speaker] = "leader"
            elif q_ratio > 0.3:
                roles[speaker] = "questioner"
            elif stats['answers'] > stats['questions']:
                roles[speaker] = "responder"
            else:
                roles[speaker] = "participant"

        return roles

    def _analyze_conversation_dynamics(
        self,
        turns: List[SpeakerTurn]
    ) -> Dict[str, Any]:
        """Analyze overall conversation dynamics"""
        if not turns:
            return {}

        # Calculate balance
        speaker_counts = {}
        for turn in turns:
            speaker = turn.speaker_id
            speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1

        total_turns = len(turns)
        balance_score = 1.0 - (max(speaker_counts.values()) - min(speaker_counts.values())) / total_turns

        # Detect dominant speaker
        dominant_speaker = max(speaker_counts.items(), key=lambda x: x[1])[0]

        # Calculate interruption rate
        interruptions = sum(1 for turn in turns if turn.role == "interrupter")
        interruption_rate = interruptions / total_turns if total_turns > 0 else 0

        # Average turn length
        avg_turn_length = sum(turn.word_count for turn in turns) / total_turns

        return {
            'balance_score': balance_score,
            'dominant_speaker': dominant_speaker,
            'interruption_rate': interruption_rate,
            'average_turn_length': avg_turn_length,
            'total_turns': total_turns,
            'speaker_distribution': speaker_counts
        }

    def _detect_overlaps(self, turns: List[SpeakerTurn]) -> List[Tuple[float, float]]:
        """Detect overlapping speech periods"""
        overlaps = []

        # Simple overlap detection based on turn timing
        for i in range(len(turns) - 1):
            current = turns[i]
            next_turn = turns[i + 1]

            if current.end_time and next_turn.start_time:
                if current.end_time > next_turn.start_time:
                    overlaps.append((next_turn.start_time, current.end_time))

        return overlaps

    def _calculate_speaking_time(self, turns: List[SpeakerTurn]) -> Dict[str, float]:
        """Calculate speaking time per speaker"""
        time_by_speaker = {}

        for turn in turns:
            speaker = turn.speaker_id
            duration = 0.0

            if turn.start_time and turn.end_time:
                duration = turn.end_time - turn.start_time
            else:
                # Estimate from word count (avg 150 WPM)
                duration = (turn.word_count / 150.0) * 60.0

            time_by_speaker[speaker] = time_by_speaker.get(speaker, 0.0) + duration

        return time_by_speaker

    def _analyze_turn_taking(self, turns: List[SpeakerTurn]) -> Dict[str, Any]:
        """Analyze turn-taking patterns"""
        if len(turns) < 2:
            return {}

        # Calculate turn-taking smoothness
        speaker_sequence = [turn.speaker_id for turn in turns]
        switches = sum(1 for i in range(1, len(speaker_sequence))
                      if speaker_sequence[i] != speaker_sequence[i-1])

        switch_rate = switches / len(turns)

        # Detect patterns
        patterns = {
            'alternating': self._detect_alternating_pattern(speaker_sequence),
            'burst': self._detect_burst_pattern(speaker_sequence),
            'sequential': self._detect_sequential_pattern(speaker_sequence)
        }

        return {
            'switch_rate': switch_rate,
            'total_switches': switches,
            'patterns': patterns
        }

    def _detect_alternating_pattern(self, sequence: List[str]) -> float:
        """Detect if speakers alternate regularly"""
        if len(sequence) < 3:
            return 0.0

        alternating_count = 0
        for i in range(1, len(sequence)):
            if sequence[i] != sequence[i-1]:
                alternating_count += 1

        return alternating_count / len(sequence)

    def _detect_burst_pattern(self, sequence: List[str]) -> float:
        """Detect if same speaker has multiple consecutive turns"""
        if len(sequence) < 3:
            return 0.0

        bursts = 0
        i = 0
        while i < len(sequence) - 1:
            j = i + 1
            while j < len(sequence) and sequence[j] == sequence[i]:
                j += 1
            if j - i > 2:  # 3+ consecutive turns
                bursts += 1
            i = j

        return bursts / len(sequence) if sequence else 0.0

    def _detect_sequential_pattern(self, sequence: List[str]) -> float:
        """Detect if speakers follow specific order"""
        # Simplified sequential detection
        return 0.0  # Placeholder

    def _calculate_confidence(
        self,
        turns: List[SpeakerTurn],
        speakers: List[str]
    ) -> float:
        """Calculate confidence in diarization result"""
        if not turns:
            return 0.0

        # Factors affecting confidence:
        # 1. Explicit speaker markers (higher confidence)
        # 2. Clear turn-taking patterns (higher confidence)
        # 3. Sufficient turns per speaker (higher confidence)

        markers_found = any(
            '[' in turn.text or ':' in turn.text[:20]
            for turn in turns
        )

        turns_per_speaker = len(turns) / len(speakers) if speakers else 0

        confidence = 0.5  # Base confidence
        if markers_found:
            confidence += 0.3
        if turns_per_speaker > 5:
            confidence += 0.2

        return min(confidence, 1.0)
