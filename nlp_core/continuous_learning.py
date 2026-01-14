#!/usr/bin/env python3
"""
Continuous Learning Framework for 95%+ Accuracy

Implements feedback loops for continuous accuracy improvement.
Tracks prediction accuracy, adjusts calibration, and refines patterns.
Critical for maintaining 95%+ accuracy over time.

Author: NLP Module - Continuous Improvement System
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import statistics
import json

logger = logging.getLogger(__name__)


class LearningTrigger(Enum):
    """Triggers for learning updates"""
    HIGH_CONFIDENCE_MISS = "high_confidence_miss"
    LOW_CONFIDENCE_HIT = "low_confidence_hit"
    PATTERN_DRIFT = "pattern_drift"
    ACCURACY_DROP = "accuracy_drop"
    MANUAL_REVIEW = "manual_review"


@dataclass
class PredictionRecord:
    """Record of a single prediction for learning"""
    timestamp: datetime
    analyzer_type: str
    input_text_hash: str
    prediction: float
    actual: float
    confidence: float
    is_correct: bool
    error_magnitude: float  # |prediction - actual|
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LearningInsight:
    """Insight from continuous learning analysis"""
    trigger: LearningTrigger
    analyzer_type: str
    description: str
    severity: str  # low, medium, high, critical
    suggested_action: str
    confidence_adjustment: float = 0.0
    pattern_updates: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class AccuracyTrend:
    """Tracks accuracy trends over time"""
    analyzer_type: str
    time_window_days: int
    recent_accuracy: float  # Last N predictions
    historical_accuracy: float  # All predictions
    trend_direction: str  # improving, stable, degrading
    change_rate: float  # Rate of change per day
    sample_size: int
    last_updated: datetime

    @property
    def is_degrading(self) -> bool:
        """Check if accuracy is degrading"""
        return self.trend_direction == "degrading" and self.change_rate < -0.01

    @property
    def needs_attention(self) -> bool:
        """Check if needs attention"""
        return self.recent_accuracy < 0.95 or self.is_degrading


class ContinuousLearningSystem:
    """
    Implements continuous learning for NLP analyzers.

    Features:
    - Tracks prediction accuracy over time
    - Detects accuracy degradation
    - Adjusts confidence calibration
    - Identifies pattern drift
    - Generates improvement recommendations
    """

    def __init__(self, target_accuracy: float = 0.95, window_size: int = 100):
        """
        Initialize continuous learning system.

        Args:
            target_accuracy: Target accuracy to maintain
            window_size: Number of recent predictions to track
        """
        self.target_accuracy = target_accuracy
        self.window_size = window_size

        # Storage
        self.prediction_history: Dict[str, List[PredictionRecord]] = {}
        self.insights: List[LearningInsight] = []
        self.accuracy_trends: Dict[str, AccuracyTrend] = {}

        # Calibration adjustments
        self.calibration_adjustments: Dict[str, float] = {}

        logger.info(f"ContinuousLearningSystem initialized (target: {target_accuracy:.1%}, window: {window_size})")

    def record_prediction(
        self,
        analyzer_type: str,
        input_text: str,
        prediction: float,
        actual: float,
        confidence: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Record a prediction for learning.

        Args:
            analyzer_type: Type of analyzer
            input_text: Input text (will be hashed)
            prediction: Predicted value
            actual: Actual/ground truth value
            confidence: Confidence score
            metadata: Additional metadata
        """
        import hashlib

        # Create prediction record
        record = PredictionRecord(
            timestamp=datetime.now(),
            analyzer_type=analyzer_type,
            input_text_hash=hashlib.sha256(input_text.encode()).hexdigest(),
            prediction=prediction,
            actual=actual,
            confidence=confidence,
            isiction - actual)_correct=abs(pred < 0.5,  # Threshold for binary classification
            error_magnitude=abs(prediction - actual),
            metadata=metadata or {}
        )

        # Initialize list if needed
        if analyzer_type not in self.prediction_history:
            self.prediction_history[analyzer_type] = []

        # Add record
        self.prediction_history[analyzer_type].append(record)

        # Trim to window size
        if len(self.prediction_history[analyzer_type]) > self.window_size:
            self.prediction_history[analyzer_type] = self.prediction_history[analyzer_type][-self.window_size:]

        # Check for learning triggers
        self._check_learning_triggers(record)

        logger.debug(f"Recorded prediction for {analyzer_type}: "
                    f"pred={prediction:.2f}, actual={actual:.2f}, "
                    f"correct={record.is_correct}, conf={confidence:.2f}")

    def _check_learning_triggers(self, record: PredictionRecord):
        """Check if record triggers learning insights"""
        # High confidence miss: High confidence but wrong
        if record.confidence > 0.8 and not record.is_correct:
            insight = LearningInsight(
                trigger=LearningTrigger.HIGH_CONFIDENCE_MISS,
                analyzer_type=record.analyzer_type,
                description=f"High confidence prediction ({record.confidence:.1%}) was incorrect",
                severity="high",
                suggested_action="Reduce confidence calibration for this pattern",
                confidence_adjustment=-0.1
            )
            self.insights.append(insight)
            logger.warning(f"HIGH CONFIDENCE MISS detected for {record.analyzer_type}")

        # Low confidence hit: Low confidence but correct
        if record.confidence < 0.6 and record.is_correct:
            insight = LearningInsight(
                trigger=LearningTrigger.LOW_CONFIDENCE_HIT,
                analyzer_type=record.analyzer_type,
                description=f"Low confidence prediction ({record.confidence:.1%}) was correct",
                severity="medium",
                suggested_action="Increase confidence calibration for this pattern",
                confidence_adjustment=0.1
            )
            self.insights.append(insight)
            logger.info(f"Low confidence hit detected for {record.analyzer_type}")

    def calculate_accuracy_trends(self) -> Dict[str, AccuracyTrend]:
        """
        Calculate accuracy trends for all analyzers.

        Returns:
            Dictionary of analyzer_type -> AccuracyTrend
        """
        trends = {}

        for analyzer_type, records in self.prediction_history.items():
            if not records:
                continue

            # Calculate recent accuracy (last 30 predictions or all if fewer)
            recent_records = records[-min(30, len(records)):]
            recent_accuracy = sum(1 for r in recent_records if r.is_correct) / len(recent_records)

            # Calculate historical accuracy (all records)
            historical_accuracy = sum(1 for r in records if r.is_correct) / len(records)

            # Calculate trend
            if len(records) >= 10:
                # Compare first half vs second half
                mid_point = len(records) // 2
                first_half = records[:mid_point]
                second_half = records[mid_point:]

                first_accuracy = sum(1 for r in first_half if r.is_correct) / len(first_half)
                second_accuracy = sum(1 for r in second_half if r.is_correct) / len(second_half)

                # Calculate change rate (per day)
                days_span = (records[-1].timestamp - records[0].timestamp).days or 1
                change_rate = (second_accuracy - first_accuracy) / days_span

                # Determine trend direction
                if change_rate > 0.01:
                    trend_direction = "improving"
                elif change_rate < -0.01:
                    trend_direction = "degrading"
                else:
                    trend_direction = "stable"
            else:
                trend_direction = "stable"
                change_rate = 0.0

            # Create trend object
            trend = AccuracyTrend(
                analyzer_type=analyzer_type,
                time_window_days=30,
                recent_accuracy=recent_accuracy,
                historical_accuracy=historical_accuracy,
                trend_direction=trend_direction,
                change_rate=change_rate,
                sample_size=len(records),
                last_updated=datetime.now()
            )

            trends[analyzer_type] = trend
            self.accuracy_trends[analyzer_type] = trend

        return trends

    def get_calibration_adjustment(self, analyzer_type: str) -> float:
        """
        Get recommended calibration adjustment for an analyzer.

        Args:
            analyzer_type: Type of analyzer

        Returns:
            Calibration adjustment factor (-0.5 to +0.5)
        """
        # Get recent insights for this analyzer
        recent_insights = [
            i for i in self.insights
            if i.analyzer_type == analyzer_type
            and (datetime.now() - i.timestamp).days < 7
        ]

        if not recent_insights:
            return 0.0

        # Aggregate adjustments
        total_adjustment = sum(i.confidence_adjustment for i in recent_insights)

        # Limit adjustment to reasonable range
        return max(-0.3, min(0.3, total_adjustment))

    def generate_improvement_recommendations(self) -> List[Dict[str, Any]]:
        """
        Generate recommendations for improving accuracy.

        Returns:
            List of recommendation dictionaries
        """
        recommendations = []

        # Get accuracy trends
        trends = self.calculate_accuracy_trends()

        for analyzer_type, trend in trends.items():
            # Check if accuracy is below target
            if trend.recent_accuracy < self.target_accuracy:
                recommendations.append({
                    "analyzer": analyzer_type,
                    "priority": "high" if trend.recent_accuracy < 0.90 else "medium",
                    "issue": f"Accuracy below target: {trend.recent_accuracy:.1%} < {self.target_accuracy:.1%}",
                    "current_accuracy": trend.recent_accuracy,
                    "historical_accuracy": trend.historical_accuracy,
                    "trend": trend.trend_direction,
                    "sample_size": trend.sample_size,
                    "suggested_actions": [
                        "Review pattern matching rules",
                        "Increase evidence requirements",
                        "Add cross-validation",
                        "Consider ensemble methods"
                    ]
                })

            # Check for degrading trend
            if trend.is_degrading:
                recommendations.append({
                    "analyzer": analyzer_type,
                    "priority": "critical",
                    "issue": f"Accuracy degrading: {trend.change_rate:.3f} per day",
                    "trend_direction": trend.trend_direction,
                    "change_rate": trend.change_rate,
                    "suggested_actions": [
                        "Immediate pattern review required",
                        "Check for concept drift",
                        "Verify recent changes",
                        "Consider model retraining"
                    ]
                })

            # Check for high variance in errors
            if analyzer_type in self.prediction_history:
                errors = [r.error_magnitude for r in self.prediction_history[analyzer_type]]
                if len(errors) >= 10:
                    error_std = statistics.stdev(errors)
                    if error_std > 0.3:
                        recommendations.append({
                            "analyzer": analyzer_type,
                            "priority": "medium",
                            "issue": f"High error variance: {error_std:.3f}",
                            "suggested_actions": [
                                "Improve pattern consistency",
                                "Review edge cases",
                                "Add intermediate confidence levels"
                            ]
                        })

        # Sort by priority
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        recommendations.sort(key=lambda x: priority_order.get(x.get("priority", "low"), 3))

        return recommendations

    def export_learning_report(self, output_path: str) -> bool:
        """
        Export learning report to JSON file.

        Args:
            output_path: Path to output file

        Returns:
            Success status
        """
        try:
            trends = self.calculate_accuracy_trends()

            report = {
                "timestamp": datetime.now().isoformat(),
                "target_accuracy": self.target_accuracy,
                "total_predictions": sum(len(records) for records in self.prediction_history.values()),
                "analyzers_tracked": list(self.prediction_history.keys()),
                "accuracy_trends": {
                    analyzer: {
                        "recent_accuracy": trend.recent_accuracy,
                        "historical_accuracy": trend.historical_accuracy,
                        "trend_direction": trend.trend_direction,
                        "change_rate": trend.change_rate,
                        "sample_size": trend.sample_size,
                        "needs_attention": trend.needs_attention
                    }
                    for analyzer, trend in trends.items()
                },
                "recent_insights": [
                    {
                        "timestamp": i.timestamp.isoformat(),
                        "analyzer": i.analyzer_type,
                        "trigger": i.trigger.value,
                        "description": i.description,
                        "severity": i.severity,
                        "suggested_action": i.suggested_action,
                        "confidence_adjustment": i.confidence_adjustment
                    }
                    for i in self.insights[-50:]  # Last 50 insights
                ],
                "recommendations": self.generate_improvement_recommendations()
            }

            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)

            logger.info(f"Learning report exported to: {output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to export learning report: {str(e)}")
            return False

    def get_system_health(self) -> Dict[str, Any]:
        """
        Get overall system health status.

        Returns:
            Dictionary with health metrics
        """
        trends = self.calculate_accuracy_trends()

        if not trends:
            return {
                "status": "no_data",
                "message": "No predictions recorded yet"
            }

        # Calculate overall metrics
        avg_accuracy = statistics.mean(t.recent_accuracy for t in trends.values())
        analyzers_below_target = sum(1 for t in trends.values() if t.recent_accuracy < self.target_accuracy)
        analyzers_degrading = sum(1 for t in trends.values() if t.is_degrading)

        # Determine status
        if analyzers_degrading > 0:
            status = "critical"
            message = f"{analyzers_degrading} analyzers degrading"
        elif analyzers_below_target > len(trends) * 0.5:
            status = "warning"
            message = f"{analyzers_below_target}/{len(trends)} analyzers below target"
        elif avg_accuracy >= self.target_accuracy:
            status = "healthy"
            message = f"All analyzers meeting {self.target_accuracy:.1%} target"
        else:
            status = "acceptable"
            message = f"Average accuracy: {avg_accuracy:.1%}"

        return {
            "status": status,
            "message": message,
            "avg_accuracy": avg_accuracy,
            "analyzers_below_target": analyzers_below_target,
            "analyzers_degrading": analyzers_degrading,
            "total_analyzers": len(trends),
            "total_predictions": sum(len(records) for records in self.prediction_history.values()),
            "recent_insights_count": len([i for i in self.insights if (datetime.now() - i.timestamp).days < 7])
        }


# Global continuous learning instance
_global_learning_system = ContinuousLearningSystem()


def get_learning_system() -> ContinuousLearningSystem:
    """Get global continuous learning instance"""
    return _global_learning_system


# Example usage
if __name__ == "__main__":
    # Initialize learning system
    learning_system = ContinuousLearningSystem(target_accuracy=0.95)

    # Record some predictions
    learning_system.record_prediction(
        analyzer_type="grooming",
        input_text="You're so mature for your age",
        prediction=0.8,
        actual=1.0,
        confidence=0.75
    )

    learning_system.record_prediction(
        analyzer_type="grooming",
        input_text="Let's keep this secret",
        prediction=0.9,
        actual=1.0,
        confidence=0.85
    )

    # Generate recommendations
    recommendations = learning_system.generate_improvement_recommendations()
    print(f"Generated {len(recommendations)} recommendations")

    # Get system health
    health = learning_system.get_system_health()
    print(f"System health: {health['status']} - {health['message']}")

    # Export report
    learning_system.export_learning_report("learning_report.json")
