#!/usr/bin/env python3
"""
Ensemble Analyzer for 95%+ Accuracy

Combines multiple analyzers to achieve higher accuracy through consensus voting.
Uses weighted voting based on historical accuracy and confidence calibration.
Critical for reaching 95%+ accuracy target.

Author: NLP Module - Accuracy Enhancement System
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
import statistics

logger = logging.getLogger(__name__)


class ConsensusStrategy(Enum):
    """Strategies for combining analyzer results"""
    MAJORITY_VOTE = "majority_vote"
    WEIGHTED_VOTE = "weighted_vote"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    STACKING = "stacking"


@dataclass
class AnalyzerResult:
    """Result from a single analyzer"""
    analyzer_type: str
    score: float
    confidence: float
    raw_result: Any
    processing_time_ms: float = 0.0


@dataclass
class EnsembleResult:
    """Result from ensemble of analyzers"""
    ensemble_score: float
    ensemble_confidence: float
    individual_results: List[AnalyzerResult]
    agreement_score: float  # How much analyzers agree (0.0-1.0)
    consensus_strategy: str
    boost_applied: bool = False
    final_decision: bool = False  # Binary decision (detected/not detected)


class EnsembleAnalyzer:
    """
    Combines multiple analyzers for higher accuracy through consensus.

    Implements multiple ensemble strategies:
    1. Majority Vote: Simple voting
    2. Weighted Vote: Weight by historical accuracy
    3. Confidence Weighted: Weight by confidence scores
    4. Stacking: Meta-learning approach
    """

    def __init__(self, analyzers: List[Tuple[str, Callable]], strategy: ConsensusStrategy = ConsensusStrategy.WEIGHTED_VOTE):
        """
        Initialize ensemble analyzer.

        Args:
            analyzers: List of (name, function) tuples
            strategy: Consensus strategy to use
        """
        self.analyzers = analyzers
        self.strategy = strategy

        # Historical accuracy weights (can be updated from validation)
        self.analyzer_weights = {
            name: 1.0 for name, _ in analyzers
        }

        # Performance tracking
        self.performance_history: Dict[str, List[float]] = {
            name: [] for name, _ in analyzers
        }

        logger.info(f"EnsembleAnalyzer initialized with {len(analyzers)} analyzers using {strategy.value}")

    def analyze(self, text: str) -> EnsembleResult:
        """
        Analyze text using ensemble of analyzers.

        Args:
            text: Input text to analyze

        Returns:
            EnsembleResult with combined analysis
        """
        import time

        # Run all analyzers
        individual_results = []
        for analyzer_name, analyzer_func in self.analyzers:
            start_time = time.time()
            try:
                result = analyzer_func(text)
                processing_time = (time.time() - start_time) * 1000

                # Extract score and confidence
                score, confidence = self._extract_score_and_confidence(result)

                analyzer_result = AnalyzerResult(
                    analyzer_type=analyzer_name,
                    score=score,
                    confidence=confidence,
                    raw_result=result,
                    processing_time_ms=processing_time
                )

                individual_results.append(analyzer_result)

            except Exception as e:
                logger.error(f"Error in analyzer {analyzer_name}: {str(e)}")
                # Add failed result with zero confidence
                analyzer_result = AnalyzerResult(
                    analyzer_type=analyzer_name,
                    score=0.0,
                    confidence=0.0,
                    raw_result=None,
                    processing_time_ms=0.0
                )
                individual_results.append(analyzer_result)

        # Combine results using selected strategy
        ensemble_result = self._combine_results(individual_results)

        return ensemble_result

    def _extract_score_and_confidence(self, result: Any) -> Tuple[float, float]:
        """Extract score and confidence from analyzer result"""
        if isinstance(result, dict):
            score = result.get('score', result.get('result', 0.0))
            confidence = result.get('confidence', 0.5)
        elif isinstance(result, tuple):
            score, confidence = result
        else:
            score = float(result) if result is not None else 0.0
            confidence = 0.5

        return float(score), float(confidence)

    def _combine_results(self, results: List[AnalyzerResult]) -> EnsembleResult:
        """Combine individual results using consensus strategy"""
        if not results:
            return EnsembleResult(
                ensemble_score=0.0,
                ensemble_confidence=0.0,
                individual_results=[],
                agreement_score=0.0,
                consensus_strategy="none"
            )

        # Calculate agreement score
        agreement_score = self._calculate_agreement(results)

        # Apply consensus strategy
        if self.strategy == ConsensusStrategy.MAJORITY_VOTE:
            ensemble_score, ensemble_confidence = self._majority_vote(results)
        elif self.strategy == ConsensusStrategy.WEIGHTED_VOTE:
            ensemble_score, ensemble_confidence = self._weighted_vote(results)
        elif self.strategy == ConsensusStrategy.CONFIDENCE_WEIGHTED:
            ensemble_score, ensemble_confidence = self._confidence_weighted_vote(results)
        elif self.strategy == ConsensusStrategy.STACKING:
            ensemble_score, ensemble_confidence = self._stacking_vote(results)
        else:
            ensemble_score, ensemble_confidence = self._weighted_vote(results)

        # Apply agreement boost
        boost_applied = False
        if agreement_score > 0.8:
            # High agreement - boost confidence
            ensemble_confidence = min(0.98, ensemble_confidence * 1.15)
            boost_applied = True
        elif agreement_score < 0.4:
            # Low agreement - reduce confidence
            ensemble_confidence = ensemble_confidence * 0.85

        # Make final binary decision
        final_decision = ensemble_score >= 0.5

        return EnsembleResult(
            ensemble_score=ensemble_score,
            ensemble_confidence=ensemble_confidence,
            individual_results=results,
            agreement_score=agreement_score,
            consensus_strategy=self.strategy.value,
            boost_applied=boost_applied,
            final_decision=final_decision
        )

    def _calculate_agreement(self, results: List[AnalyzerResult]) -> float:
        """Calculate how much analyzers agree (0.0-1.0)"""
        if len(results) <= 1:
            return 1.0

        # Calculate variance in scores
        scores = [r.score for r in results]
        mean_score = statistics.mean(scores)
        variance = statistics.variance(scores) if len(scores) > 1 else 0.0

        # Convert variance to agreement score (higher variance = lower agreement)
        # Using inverse relationship with sigmoid-like function
        max_variance = 1.0  # Maximum possible variance
        normalized_variance = min(variance / max_variance, 1.0)
        agreement_score = 1.0 - normalized_variance

        return agreement_score

    def _majority_vote(self, results: List[AnalyzerResult]) -> Tuple[float, float]:
        """Simple majority vote"""
        # Convert scores to binary decisions
        decisions = [1 if r.score >= 0.5 else 0 for r in results]

        # Count votes
        positive_votes = sum(decisions)
        total_votes = len(decisions)

        # Calculate ensemble score as proportion of positive votes
        ensemble_score = positive_votes / total_votes if total_votes > 0 else 0.0

        # Average confidence
        ensemble_confidence = statistics.mean([r.confidence for r in results])

        return ensemble_score, ensemble_confidence

    def _weighted_vote(self, results: List[AnalyzerResult]) -> Tuple[float, float]:
        """Weighted vote based on historical accuracy"""
        weighted_sum = 0.0
        total_weight = 0.0
        confidence_sum = 0.0

        for result in results:
            weight = self.analyzer_weights.get(result.analyzer_type, 1.0)
            weighted_sum += result.score * weight
            total_weight += weight
            confidence_sum += result.confidence

        ensemble_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        ensemble_confidence = confidence_sum / len(results) if results else 0.0

        return ensemble_score, ensemble_confidence

    def _confidence_weighted_vote(self, results: List[AnalyzerResult]) -> Tuple[float, float]:
        """Weight by confidence scores"""
        weighted_sum = 0.0
        total_weight = 0.0
        confidence_sum = 0.0

        for result in results:
            # Weight by both historical accuracy and current confidence
            weight = self.analyzer_weights.get(result.analyzer_type, 1.0) * result.confidence
            weighted_sum += result.score * weight
            total_weight += weight
            confidence_sum += result.confidence

        ensemble_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        ensemble_confidence = confidence_sum / len(results) if results else 0.0

        return ensemble_score, ensemble_confidence

    def _stacking_vote(self, results: List[AnalyzerResult]) -> Tuple[float, float]:
        """
        Stacking approach: Use results as features for meta-learner.

        Simplified version: Weighted average with non-linear combination.
        """
        # Get scores and confidences
        scores = [r.score for r in results]
        confidences = [r.confidence for r in results]

        # Calculate statistics
        mean_score = statistics.mean(scores)
        max_score = max(scores)
        min_score = min(scores)
        std_score = statistics.stdev(scores) if len(scores) > 1 else 0.0

        # Non-linear combination
        # High max with low std indicates strong consensus
        consensus_strength = 1.0 - (std_score / (max_score - min_score + 0.001))

        # Ensemble score: blend mean and max based on consensus
        ensemble_score = (mean_score * 0.6) + (max_score * 0.4)

        # Boost score if consensus is strong
        if consensus_strength > 0.8:
            ensemble_score = min(1.0, ensemble_score * 1.1)

        # Confidence: average with consensus boost
        ensemble_confidence = statistics.mean(confidences)
        if consensus_strength > 0.8:
            ensemble_confidence = min(0.98, ensemble_confidence * 1.2)

        return ensemble_score, ensemble_confidence

    def update_weights_from_validation(
        self,
        analyzer_name: str,
        accuracy_score: float,
        validation_sample_size: int
    ):
        """
        Update analyzer weights based on validation results.

        Args:
            analyzer_name: Name of analyzer
            accuracy_score: Measured accuracy (0.0-1.0)
            validation_sample_size: Number of samples in validation
        """
        if analyzer_name not in self.analyzer_weights:
            logger.warning(f"Unknown analyzer: {analyzer_name}")
            return

        # Calculate weight as accuracy with diminishing returns for small samples
        sample_weight = min(1.0, validation_sample_size / 100.0)  # Full weight at 100+ samples
        new_weight = 0.3 + (accuracy_score * 0.7 * sample_weight)

        # Smooth update (exponential moving average)
        alpha = 0.3  # Weight for new data
        current_weight = self.analyzer_weights[analyzer_name]
        updated_weight = alpha * new_weight + (1 - alpha) * current_weight

        self.analyzer_weights[analyzer_name] = updated_weight

        logger.info(
            f"Updated weight for {analyzer_name}: {current_weight:.3f} -> {updated_weight:.3f} "
            f"(accuracy: {accuracy_score:.1%}, n={validation_sample_size})"
        )

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary of analyzers"""
        return {
            "analyzer_weights": self.analyzer_weights.copy(),
            "strategy": self.strategy.value,
            "total_analyzers": len(self.analyzers),
            "performance_history": {
                name: {
                    "recent_scores": scores[-10:],  # Last 10 scores
                    "average": statistics.mean(scores) if scores else 0.0,
                    "count": len(scores)
                }
                for name, scores in self.performance_history.items()
            }
        }


# Convenience function for creating ensemble analyzers
def create_ensemble(
    analyzer_functions: List[Tuple[str, Callable]],
    strategy: ConsensusStrategy = ConsensusStrategy.WEIGHTED_VOTE
) -> EnsembleAnalyzer:
    """
    Create an ensemble analyzer with specified functions.

    Args:
        analyzer_functions: List of (name, function) tuples
        strategy: Consensus strategy

    Returns:
        EnsembleAnalyzer instance
    """
    return EnsembleAnalyzer(analyzer_functions, strategy)


# Example usage
if __name__ == "__main__":
    # Example: Create ensemble for grooming detection
    from nlp_core.grooming_detector import GroomingDetector
    from nlp_core.manipulation_detector import ManipulationDetector
    from nlp_core.deception_analyzer import DeceptionAnalyzer

    # Create individual analyzers
    grooming_detector = GroomingDetector()
    manipulation_detector = ManipulationDetector()
    deception_analyzer = DeceptionAnalyzer()

    # Create ensemble
    ensemble = create_ensemble([
        ("grooming", lambda text: grooming_detector.analyze(text)),
        ("manipulation", lambda text: manipulation_detector.analyze(text)),
        ("deception", lambda text: deception_analyzer.analyze(text))
    ], strategy=ConsensusStrategy.WEIGHTED_VOTE)

    # Analyze text
    text = "You're so mature for your age, let's keep this secret"
    result = ensemble.analyze(text)

    print(f"Ensemble Score: {result.ensemble_score:.3f}")
    print(f"Ensemble Confidence: {result.ensemble_confidence:.3f}")
    print(f"Agreement: {result.agreement_score:.3f}")
    print(f"Final Decision: {result.final_decision}")
    print(f"Boost Applied: {result.boost_applied}")
