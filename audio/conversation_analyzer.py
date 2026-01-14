#!/usr/bin/env python3
"""
Conversation Analysis Module

Advanced conversation analysis that examines:
- Turn-taking patterns and dynamics
- Interruption and overlap detection
- Conversational flow and rhythm
- Dominance and participation patterns
- Topic transitions and continuity
- Agreement and disagreement patterns
- Question-answer patterns
- Communication effectiveness

Author: NLP Module - Enhanced Audio Processing System v2.0
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import statistics

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    """Represents a conversational turn"""
    speaker_id: str
    start_time: float
    end_time: float
    duration: float
    text: str
    word_count: int
    turn_number: int
    interruption: bool = False
    interrupted_by: Optional[str] = None
    overlap_with: List[str] = field(default_factory=list)
    response_to: Optional[int] = None  # Turn number this responds to
    speech_rate: Optional[float] = None  # Words per minute
    pause_before: Optional[float] = None  # Pause before this turn
    pause_after: Optional[float] = None  # Pause after this turn
    emotion: Optional[str] = None
    sentiment_score: Optional[float] = None
    question_type: Optional[str] = None  # "yes_no", "wh", "open_ended"
    topic: Optional[str] = None
    confidence: float = 0.0


@dataclass
class Interaction:
    """Represents a speaker interaction (question-answer, etc.)"""
    interaction_id: int
    type: str  # "question_answer", "interruption", "topic_change"
    initiator_speaker: str
    responder_speaker: Optional[str]
    start_time: float
    end_time: float
    duration: float
    response_delay: Optional[float] = None  # Time between question and answer
    success: bool = True  # Whether the interaction was successful
    sentiment_progression: Optional[float] = None  # Sentiment change during interaction


@dataclass
class ConversationDynamics:
    """Analysis of conversation dynamics"""
    # Participation metrics
    total_speakers: int
    speaker_participation: Dict[str, float]  # speaker_id -> percentage of conversation
    speaker_word_counts: Dict[str, int]

    # Turn-taking metrics
    total_turns: int
    avg_turn_duration: float
    avg_turns_per_minute: float
    turn_taking_balance: float  # How balanced the conversation is (0-1)

    # Interruption metrics
    interruptions: List[Dict[str, Any]]
    interruption_rate: float  # Interruptions per minute
    interruption_success_rate: float  # % of interruptions that succeed

    # Overlap metrics
    overlap_periods: List[Dict[str, float]]
    overlap_percentage: float
    overlap_episodes: int

    # Flow metrics
    topic_transitions: List[Dict[str, Any]]
    avg_topic_duration: float
    topic_stability: float  # How stable topics are

    # Communication patterns
    question_answer_pairs: List[Interaction]
    response_rate: float  # % of questions that get answered
    avg_response_delay: float

    # Dominance metrics
    dominance_hierarchy: List[Dict[str, Any]]  # Ranked by participation
    dominance_balance: float  # How balanced the power dynamic is
    dominant_speaker: Optional[str] = None

    # Effectiveness metrics
    conversation_coherence: float  # How coherent the conversation is
    communication_effectiveness: float  # Overall effectiveness
    engagement_level: float  # Overall engagement


@dataclass
class ConversationAnalysisResult:
    """Complete conversation analysis result"""
    audio_path: str
    duration_seconds: float
    num_speakers: int
    num_turns: int

    # Detailed analysis
    turns: List[Turn]
    interactions: List[Interaction]
    dynamics: ConversationDynamics

    # Insights
    key_insights: List[str]
    communication_patterns: List[str]
    recommendations: List[str]

    # Quality metrics
    analysis_confidence: float
    processing_time_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    engine_used: str = "enhanced"


class ConversationAnalyzer:
    """
    Advanced conversation analyzer.

    Analyzes:
    - Turn-taking patterns
    - Conversational dynamics
    - Interruption and overlap
    - Topic flow
    - Communication effectiveness
    """

    def __init__(self):
        """Initialize conversation analyzer"""
        self.supported_formats = [".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg"]

        # Question detection patterns
        self.question_indicators = [
            "?", "what", "when", "where", "who", "why", "how",
            "is", "are", "do", "does", "did", "would", "could", "should"
        ]

        # Topic transition indicators
        self.topic_transition_words = [
            "anyway", "moving on", "change subject", "new topic",
            "let's talk about", "speaking of", "that reminds me"
        ]

        logger.info("ConversationAnalyzer initialized")

    def analyze_conversation(
        self,
        transcription_result,
        speaker_segments: Optional[List[Dict[str, Any]]] = None
    ) -> ConversationAnalysisResult:
        """
        Analyze conversation from transcription and speaker segments.

        Args:
            transcription_result: TranscriptionResult with words and segments
            speaker_segments: Optional speaker diarization segments

        Returns:
            ConversationAnalysisResult with comprehensive analysis
        """
        import time

        start_time = time.time()

        try:
            # Extract turns from transcription
            turns = self._extract_turns(transcription_result)

            # Detect interactions (question-answer pairs, etc.)
            interactions = self._detect_interactions(turns)

            # Analyze dynamics
            dynamics = self._analyze_dynamics(turns, interactions)

            # Generate insights
            insights, patterns, recommendations = self._generate_insights(
                turns, interactions, dynamics
            )

            processing_time = (time.time() - start_time) * 1000

            # Create result
            result = ConversationAnalysisResult(
                audio_path=transcription_result.audio_features.get("file_path", ""),
                duration_seconds=transcription_result.duration_seconds,
                num_speakers=len(set(t.speaker_id for t in turns)),
                num_turns=len(turns),
                turns=turns,
                interactions=interactions,
                dynamics=dynamics,
                key_insights=insights,
                communication_patterns=patterns,
                recommendations=recommendations,
                analysis_confidence=self._calculate_confidence(turns, dynamics),
                processing_time_ms=processing_time
            )

            logger.info(
                f"Conversation analysis complete: {len(turns)} turns, "
                f"{len(interactions)} interactions, {processing_time:.0f}ms"
            )

            return result

        except Exception as e:
            logger.error(f"Conversation analysis failed: {str(e)}")
            raise

    def _extract_turns(self, transcription_result) -> List[Turn]:
        """Extract conversational turns from transcription"""
        turns = []
        turn_number = 0
        current_speaker = None
        current_start = 0.0
        current_words = []

        # Get segments or use word-level timing
        if transcription_result.segments:
            # Use segments
            for segment in transcription_result.segments:
                turn_number += 1
                words = segment.words if hasattr(segment, 'words') else []

                turn = Turn(
                    speaker_id=segment.speaker_id or "unknown",
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    duration=segment.end_time - segment.start_time,
                    text=segment.text,
                    word_count=len(segment.text.split()),
                    turn_number=turn_number,
                    emotion=segment.emotion,
                    sentiment_score=segment.sentiment_score,
                    confidence=segment.confidence
                )
                turns.append(turn)
        else:
            # Use words and group by speaker changes
            for word in transcription_result.words:
                if word.speaker_id != current_speaker:
                    # Save previous turn if exists
                    if current_speaker is not None and current_words:
                        turn_number += 1
                        text = " ".join([w.word for w in current_words])
                        start_time = current_words[0].start_time
                        end_time = current_words[-1].end_time

                        turn = Turn(
                            speaker_id=current_speaker,
                            start_time=start_time,
                            end_time=end_time,
                            duration=end_time - start_time,
                            text=text,
                            word_count=len(current_words),
                            turn_number=turn_number,
                            confidence=statistics.mean([w.confidence for w in current_words])
                        )
                        turns.append(turn)

                    # Start new turn
                    current_speaker = word.speaker_id
                    current_start = word.start_time
                    current_words = [word]
                else:
                    # Continue current turn
                    current_words.append(word)

            # Don't forget last turn
            if current_words and current_speaker is not None:
                turn_number += 1
                text = " ".join([w.word for w in current_words])
                start_time = current_words[0].start_time
                end_time = current_words[-1].end_time

                turn = Turn(
                    speaker_id=current_speaker,
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    text=text,
                    word_count=len(current_words),
                    turn_number=turn_number,
                    confidence=statistics.mean([w.confidence for w in current_words])
                )
                turns.append(turn)

        # Calculate pauses and speech rates
        for i, turn in enumerate(turns):
            # Pause before
            if i > 0:
                turn.pause_before = turn.start_time - turns[i-1].end_time

            # Pause after
            if i < len(turns) - 1:
                turn.pause_after = turns[i+1].start_time - turn.end_time

            # Speech rate
            if turn.duration > 0:
                turn.speech_rate = (turn.word_count / turn.duration) * 60

            # Question type detection
            turn.question_type = self._detect_question_type(turn.text)

        return turns

    def _detect_question_type(self, text: str) -> Optional[str]:
        """Detect if turn is a question and what type"""
        text_lower = text.lower().strip()

        if not text_lower.endswith("?"):
            return None

        # Check for question words
        if any(word in text_lower for word in ["what", "when", "where", "who", "why", "how"]):
            return "wh"
        elif any(word in text_lower for word in ["is", "are", "do", "does", "did", "can", "will"]):
            return "yes_no"
        else:
            return "open_ended"

    def _detect_interactions(self, turns: List[Turn]) -> List[Interaction]:
        """Detect interactions like question-answer pairs"""
        interactions = []
        interaction_id = 0

        for i, turn in enumerate(turns):
            if turn.question_type:
                # This is a question, look for answer
                interaction_id += 1

                # Find the next turn from a different speaker
                answer_turn = None
                for j in range(i + 1, len(turns)):
                    if turns[j].speaker_id != turn.speaker_id:
                        # Check if this looks like an answer
                        if not turns[j].question_type:
                            answer_turn = turns[j]
                            break

                response_delay = None
                if answer_turn:
                    response_delay = answer_turn.start_time - turn.end_time

                interaction = Interaction(
                    interaction_id=interaction_id,
                    type="question_answer",
                    initiator_speaker=turn.speaker_id,
                    responder_speaker=answer_turn.speaker_id if answer_turn else None,
                    start_time=turn.start_time,
                    end_time=answer_turn.end_time if answer_turn else turn.end_time,
                    duration=(answer_turn.end_time if answer_turn else turn.end_time) - turn.start_time,
                    response_delay=response_delay,
                    success=answer_turn is not None
                )
                interactions.append(interaction)

        return interactions

    def _analyze_dynamics(self, turns: List[Turn], interactions: List[Interaction]) -> ConversationDynamics:
        """Analyze conversation dynamics"""
        if not turns:
            return ConversationDynamics(
                total_speakers=0,
                speaker_participation={},
                speaker_word_counts={},
                total_turns=0,
                avg_turn_duration=0,
                avg_turns_per_minute=0,
                turn_taking_balance=0,
                interruptions=[],
                interruption_rate=0,
                interruption_success_rate=0,
                overlap_periods=[],
                overlap_percentage=0,
                overlap_episodes=0,
                topic_transitions=[],
                avg_topic_duration=0,
                topic_stability=0,
                question_answer_pairs=[],
                response_rate=0,
                avg_response_delay=0,
                dominance_hierarchy=[],
                dominance_balance=0,
                conversation_coherence=0,
                communication_effectiveness=0,
                engagement_level=0
            )

        # Calculate participation
        total_duration = turns[-1].end_time - turns[0].start_time
        speaker_times = {}
        speaker_words = {}
        speaker_turns = {}

        for turn in turns:
            speaker_id = turn.speaker_id
            if speaker_id not in speaker_times:
                speaker_times[speaker_id] = 0
                speaker_words[speaker_id] = 0
                speaker_turns[speaker_id] = 0

            speaker_times[speaker_id] += turn.duration
            speaker_words[speaker_id] += turn.word_count
            speaker_turns[speaker_id] += 1

        speaker_participation = {
            sid: (time / total_duration * 100) if total_duration > 0 else 0
            for sid, time in speaker_times.items()
        }

        # Calculate turn-taking metrics
        total_turns = len(turns)
        avg_turn_duration = statistics.mean([t.duration for t in turns])
        avg_turns_per_minute = (total_turns / total_duration * 60) if total_duration > 0 else 0

        # Balance metric (entropy-based)
        participation_values = list(speaker_participation.values())
        if participation_values:
            # Normalize to probabilities
            total_participation = sum(participation_values)
            probs = [p / total_participation for p in participation_values if p > 0]
            # Calculate entropy
            import math
            entropy = -sum(p * math.log2(p) for p in probs)
            # Normalize by max possible entropy
            max_entropy = math.log2(len(participation_values))
            turn_taking_balance = entropy / max_entropy if max_entropy > 0 else 0
        else:
            turn_taking_balance = 0

        # Detect interruptions (simplified - would need overlap detection)
        interruptions = []
        for i in range(len(turns) - 1):
            current = turns[i]
            next_turn = turns[i + 1]

            # Check if next turn starts before current ends
            if next_turn.start_time < current.end_time - 0.1:  # Small threshold
                interruptions.append({
                    "interrupted_speaker": current.speaker_id,
                    "interrupting_speaker": next_turn.speaker_id,
                    "time": next_turn.start_time,
                    "success": True  # Simplified
                })

        interruption_rate = len(interruptions) / (total_duration / 60) if total_duration > 0 else 0

        # Overlap detection
        overlap_periods = []
        overlap_duration = 0
        for i in range(len(turns) - 1):
            current = turns[i]
            next_turn = turns[i + 1]

            # Check for overlap
            if next_turn.start_time < current.end_time:
                overlap_start = next_turn.start_time
                overlap_end = min(current.end_time, next_turn.end_time)
                overlap_duration += overlap_end - overlap_start

                overlap_periods.append({
                    "start": overlap_start,
                    "end": overlap_end,
                    "duration": overlap_end - overlap_start,
                    "speakers": [current.speaker_id, next_turn.speaker_id]
                })

        overlap_percentage = (overlap_duration / total_duration * 100) if total_duration > 0 else 0

        # Question-answer analysis
        qa_pairs = [i for i in interactions if i.type == "question_answer"]
        response_rate = sum(1 for i in qa_pairs if i.success) / len(qa_pairs) if qa_pairs else 0

        response_delays = [i.response_delay for i in qa_pairs if i.response_delay is not None]
        avg_response_delay = statistics.mean(response_delays) if response_delays else 0

        # Dominance hierarchy
        dominance_data = []
        for speaker_id in speaker_participation:
            dominance_data.append({
                "speaker_id": speaker_id,
                "participation": speaker_participation[speaker_id],
                "word_count": speaker_words[speaker_id],
                "turn_count": speaker_turns[speaker_id]
            })

        dominance_data.sort(key=lambda x: x["participation"], reverse=True)
        dominance_hierarchy = dominance_data

        # Dominance balance (inverse of concentration)
        if dominance_data:
            top_participation = dominance_data[0]["participation"]
            dominance_balance = 1.0 - (top_participation / 100)  # Lower is more balanced
        else:
            dominance_balance = 0

        # Effectiveness metrics (simplified)
        conversation_coherence = turn_taking_balance  # Simplified
        engagement_level = min(1.0, (avg_turns_per_minute / 10) * (response_rate * 1.2))

        # Communication effectiveness
        communication_effectiveness = (
            conversation_coherence * 0.3 +
            engagement_level * 0.3 +
            (response_rate * 0.4)
        )

        return ConversationDynamics(
            total_speakers=len(speaker_participation),
            speaker_participation=speaker_participation,
            speaker_word_counts=speaker_words,
            total_turns=total_turns,
            avg_turn_duration=avg_turn_duration,
            avg_turns_per_minute=avg_turns_per_minute,
            turn_taking_balance=turn_taking_balance,
            interruptions=interruptions,
            interruption_rate=interruption_rate,
            interruption_success_rate=1.0,  # Simplified
            overlap_periods=overlap_periods,
            overlap_percentage=overlap_percentage,
            overlap_episodes=len(overlap_periods),
            topic_transitions=[],  # Would need topic modeling
            avg_topic_duration=0,  # Would need topic modeling
            topic_stability=0,  # Would need topic modeling
            question_answer_pairs=qa_pairs,
            response_rate=response_rate,
            avg_response_delay=avg_response_delay,
            dominance_hierarchy=dominance_hierarchy,
            dominance_balance=dominance_balance,
            dominant_speaker=dominance_data[0]["speaker_id"] if dominance_data else None,
            conversation_coherence=conversation_coherence,
            communication_effectiveness=communication_effectiveness,
            engagement_level=engagement_level
        )

    def _generate_insights(
        self,
        turns: List[Turn],
        interactions: List[Interaction],
        dynamics: ConversationDynamics
    ) -> Tuple[List[str], List[str], List[str]]:
        """Generate insights, patterns, and recommendations"""
        insights = []
        patterns = []
        recommendations = []

        # Generate insights
        if dynamics.dominant_speaker:
            insights.append(
                f"Speaker '{dynamics.dominant_speaker}' dominated the conversation "
                f"({dynamics.speaker_participation[dynamics.dominant_speaker]:.1f}%)"
            )

        if dynamics.overlap_percentage > 5:
            insights.append(
                f"High overlap detected ({dynamics.overlap_percentage:.1f}%) - "
                f"indicating engagement or competition for speaking time"
            )

        if dynamics.interruption_rate > 2:
            insights.append(
                f"Frequent interruptions ({dynamics.interruption_rate:.1f}/min) - "
                f"may indicate urgency or impatience"
            )

        if dynamics.response_rate < 0.7:
            insights.append(
                f"Low response rate ({dynamics.response_rate:.1%}) - "
                f"some questions may have been ignored"
            )

        # Generate patterns
        if dynamics.turn_taking_balance > 0.8:
            patterns.append("Balanced turn-taking with good conversational flow")

        if dynamics.dominance_balance < 0.3:
            patterns.append("Unbalanced conversation with clear dominant speaker")

        if dynamics.engagement_level > 0.7:
            patterns.append("High engagement with active participation")

        # Generate recommendations
        if dynamics.interruption_rate > 1:
            recommendations.append(
                "Consider implementing speaking protocols to reduce interruptions"
            )

        if dynamics.overlap_percentage > 10:
            recommendations.append(
                "High overlap suggests need for clearer turn-taking signals"
            )

        if dynamics.avg_response_delay > 3:
            recommendations.append(
                "Long response delays may indicate confusion or need for clarification"
            )

        if dynamics.dominance_balance < 0.2:
            recommendations.append(
                "Encourage more balanced participation from all speakers"
            )

        return insights, patterns, recommendations

    def _calculate_confidence(self, turns: List[Turn], dynamics: ConversationDynamics) -> float:
        """Calculate confidence in analysis"""
        if not turns:
            return 0.0

        # Base confidence on turn confidence
        avg_turn_confidence = statistics.mean([t.confidence for t in turns])

        # Boost if we have good dynamics data
        dynamics_score = 0.8 if dynamics.total_turns > 5 else 0.6

        # Combine
        confidence = (avg_turn_confidence * 0.6 + dynamics_score * 0.4)

        return min(1.0, confidence)


# Convenience function
def analyze_conversation(
    transcription_result,
    speaker_segments: Optional[List[Dict[str, Any]]] = None
) -> ConversationAnalysisResult:
    """
    Convenience function to analyze conversation.

    Args:
        transcription_result: TranscriptionResult with words and segments
        speaker_segments: Optional speaker diarization segments

    Returns:
        ConversationAnalysisResult
    """
    analyzer = ConversationAnalyzer()
    return analyzer.analyze_conversation(transcription_result, speaker_segments)


# Example usage
if __name__ == "__main__":
    # Analyze conversation (would need actual transcription result)
    # result = analyze_conversation(transcription_result, speaker_segments)

    print("ConversationAnalyzer ready for use")
