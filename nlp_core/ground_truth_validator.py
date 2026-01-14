#!/usr/bin/env python3
"""
Ground Truth Validation Framework

Provides systematic validation of NLP analyzers against ground truth datasets.
Enables accurate measurement of precision, recall, F1-score, and overall accuracy.
Critical for achieving and maintaining 95%+ accuracy target.

Author: NLP Module - Accuracy Assurance System
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import statistics
import json

logger = logging.getLogger(__name__)


class ValidationStatus(Enum):
    """Validation test status"""
    PASSED = "passed"
    FAILED = "failed"
    PARTIAL = "partial"
    ERROR = "error"


@dataclass
class AccuracyMetrics:
    """Container for accuracy measurement metrics"""
    # Core metrics
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    # Calculated metrics
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    accuracy: float = 0.0
    specificity: float = 0.0

    # Confidence correlation
    avg_confidence_correct: float = 0.0
    avg_confidence_incorrect: float = 0.0
    confidence_calibration_error: float = 0.0

    # Sample info
    total_samples: int = 0
    positive_samples: int = 0
    negative_samples: int = 0

    def calculate_metrics(self):
        """Calculate all metrics from confusion matrix"""
        # Calculate precision (TP / (TP + FP))
        if self.true_positives + self.false_positives > 0:
            self.precision = self.true_positives / (self.true_positives + self.false_positives)
        else:
            self.precision = 0.0

        # Calculate recall (TP / (TP + FN))
        if self.true_positives + self.false_negatives > 0:
            self.recall = self.true_positives / (self.true_positives + self.false_negatives)
        else:
            self.recall = 0.0

        # Calculate F1-score (2 * precision * recall / (precision + recall))
        if self.precision + self.recall > 0:
            self.f1_score = 2 * (self.precision * self.recall) / (self.precision + self.recall)
        else:
            self.f1_score = 0.0

        # Calculate overall accuracy ((TP + TN) / (TP + TN + FP + FN))
        total = self.true_positives + self.true_negatives + self.false_positives + self.false_negatives
        if total > 0:
            self.accuracy = (self.true_positives + self.true_negatives) / total
        else:
            self.accuracy = 0.0

        # Calculate specificity (TN / (TN + FP))
        if self.true_negatives + self.false_positives > 0:
            self.specificity = self.true_negatives / (self.true_negatives + self.false_positives)
        else:
            self.specificity = 0.0

    def meets_accuracy_target(self, target: float = 0.95) -> bool:
        """Check if metrics meet accuracy target"""
        return self.f1_score >= target

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary"""
        return {
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'accuracy': self.accuracy,
            'specificity': self.specificity,
            'confidence_calibration_error': self.confidence_calibration_error,
            'total_samples': self.total_samples,
            'positive_samples': self.positive_samples,
            'negative_samples': self.negative_samples
        }


@dataclass
class ValidationTestCase:
    """Single validation test case"""
    test_id: str
    input_text: str
    expected_result: Any  # Ground truth result
    analyzer_type: str  # Which analyzer this tests
    category: str  # Test category (e.g., "grooming", "manipulation")
    severity: str  # Test severity (e.g., "easy", "medium", "hard")
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of validating a single test case"""
    test_case: ValidationTestCase
    predicted_result: Any
    predicted_confidence: float
    is_correct: bool
    status: ValidationStatus
    error_message: Optional[str] = None
    processing_time_ms: float = 0.0


@dataclass
class AnalyzerValidationReport:
    """Complete validation report for an analyzer"""
    analyzer_type: str
    test_category: str
    validation_timestamp: datetime
    metrics: AccuracyMetrics
    test_results: List[ValidationResult]
    target_accuracy: float = 0.95

    # Summary statistics
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    error_tests: int = 0

    # Performance
    avg_processing_time_ms: float = 0.0

    # Recommendations
    recommendations: List[str] = field(default_factory=list)
    requires_improvement: bool = False

    def __post_init__(self):
        """Calculate summary statistics"""
        self.total_tests = len(self.test_results)
        self.passed_tests = sum(1 for r in self.test_results if r.status == ValidationStatus.PASSED)
        self.failed_tests = sum(1 for r in self.test_results if r.status == ValidationStatus.FAILED)
        self.error_tests = sum(1 for r in self.test_results if r.status == ValidationStatus.ERROR)

        # Calculate average processing time
        if self.test_results:
            self.avg_processing_time_ms = statistics.mean([r.processing_time_ms for r in self.test_results])

        # Check if improvement needed
        self.requires_improvement = self.metrics.f1_score < self.target_accuracy

        # Generate recommendations
        self.recommendations = self._generate_recommendations()

    def _generate_recommendations(self) -> List[str]:
        """Generate improvement recommendations based on results"""
        recommendations = []

        # Check F1 score
        if self.metrics.f1_score < 0.95:
            recommendations.append(f"F1-score is {self.metrics.f1_score:.1%} - below 95% target")

        # Check precision (false positives)
        if self.metrics.precision < 0.95:
            recommendations.append(f"Precision is {self.metrics.precision:.1%} - high false positive rate")

        # Check recall (false negatives)
        if self.metrics.recall < 0.95:
            recommendations.append(f"Recall is {self.metrics.recall:.1%} - high false negative rate")

        # Check specific issues
        if self.failed_tests > self.total_tests * 0.1:
            recommendations.append(f"High failure rate: {self.failed_tests}/{self.total_tests} tests failed")

        # Confidence calibration
        if self.metrics.confidence_calibration_error > 0.1:
            recommendations.append(f"Poor confidence calibration: {self.metrics.confidence_calibration_error:.1%} error")

        if not recommendations:
            recommendations.append("Analyzer meets 95%+ accuracy target - maintain current performance")

        return recommendations


class GroundTruthValidator:
    """
    Validates NLP analyzers against ground truth datasets.

    Measures precision, recall, F1-score, and identifies areas for improvement.
    Critical for achieving and maintaining 95%+ accuracy.
    """

    def __init__(self, target_accuracy: float = 0.95):
        """Initialize validator"""
        self.target_accuracy = target_accuracy
        self.test_cases: List[ValidationTestCase] = []
        self.validation_history: List[AnalyzerValidationReport] = []

        logger.info(f"GroundTruthValidator initialized with target accuracy: {target_accuracy:.1%}")

    def add_test_case(self, test_case: ValidationTestCase):
        """Add a test case to the validation suite"""
        self.test_cases.append(test_case)
        logger.debug(f"Added test case: {test_case.test_id} for {test_case.analyzer_type}")

    def add_test_cases(self, test_cases: List[ValidationTestCase]):
        """Add multiple test cases"""
        for test_case in test_cases:
            self.add_test_case(test_case)
        logger.info(f"Added {len(test_cases)} test cases (total: {len(self.test_cases)})")

    def validate_analyzer(
        self,
        analyzer_type: str,
        analyzer_function: Callable,
        test_category: Optional[str] = None
    ) -> AnalyzerValidationReport:
        """
        Validate an analyzer against test cases.

        Args:
            analyzer_type: Type of analyzer (e.g., "grooming", "manipulation")
            analyzer_function: Function that takes text and returns result + confidence
            test_category: Optional filter for specific test category

        Returns:
            AnalyzerValidationReport with complete metrics
        """
        import time

        logger.info(f"Validating analyzer: {analyzer_type}")

        # Filter test cases
        filtered_cases = [
            tc for tc in self.test_cases
            if tc.analyzer_type == analyzer_type and (test_category is None or tc.category == test_category)
        ]

        if not filtered_cases:
            raise ValueError(f"No test cases found for analyzer: {analyzer_type}")

        # Run tests
        test_results = []
        metrics = AccuracyMetrics()

        for test_case in filtered_cases:
            start_time = time.time()
            try:
                # Run analyzer
                result = analyzer_function(test_case.input_text)
                processing_time = (time.time() - start_time) * 1000  # Convert to ms

                # Extract prediction and confidence
                predicted_result, predicted_confidence = self._extract_result_and_confidence(result)

                # Compare with ground truth
                is_correct = self._compare_results(predicted_result, test_case.expected_result)

                # Update metrics
                if is_correct:
                    if predicted_result:  # True positive
                        metrics.true_positives += 1
                    else:  # True negative
                        metrics.true_negatives += 1

                    # Track confidence for correct predictions
                    if metrics.avg_confidence_correct == 0:
                        metrics.avg_confidence_correct = predicted_confidence
                    else:
                        metrics.avg_confidence_correct = (
                            (metrics.avg_confidence_correct + predicted_confidence) / 2
                        )
                else:
                    if predicted_result:  # False positive
                        metrics.false_positives += 1
                    else:  # False negative
                        metrics.false_negatives += 1

                    # Track confidence for incorrect predictions
                    if metrics.avg_confidence_incorrect == 0:
                        metrics.avg_confidence_incorrect = predicted_confidence
                    else:
                        metrics.avg_confidence_incorrect = (
                            (metrics.avg_confidence_incorrect + predicted_confidence) / 2
                        )

                # Create result
                status = ValidationStatus.PASSED if is_correct else ValidationStatus.FAILED
                test_result = ValidationResult(
                    test_case=test_case,
                    predicted_result=predicted_result,
                    predicted_confidence=predicted_confidence,
                    is_correct=is_correct,
                    status=status,
                    processing_time_ms=processing_time
                )

            except Exception as e:
                # Error occurred
                processing_time = (time.time() - start_time) * 1000
                logger.error(f"Error validating test {test_case.test_id}: {str(e)}")
                test_result = ValidationResult(
                    test_case=test_case,
                    predicted_result=None,
                    predicted_confidence=0.0,
                    is_correct=False,
                    status=ValidationStatus.ERROR,
                    error_message=str(e),
                    processing_time_ms=processing_time
                )

            test_results.append(test_result)

        # Calculate metrics
        metrics.total_samples = len(filtered_cases)
        metrics.positive_samples = sum(1 for tc in filtered_cases if tc.expected_result)
        metrics.negative_samples = metrics.total_samples - metrics.positive_samples
        metrics.calculate_metrics()

        # Calculate confidence calibration error
        if metrics.avg_confidence_correct > 0 and metrics.avg_confidence_incorrect > 0:
            metrics.confidence_calibration_error = abs(
                metrics.avg_confidence_correct - metrics.avg_confidence_incorrect
            )

        # Create report
        report = AnalyzerValidationReport(
            analyzer_type=analyzer_type,
            test_category=test_category or "all",
            validation_timestamp=datetime.now(),
            metrics=metrics,
            test_results=test_results,
            target_accuracy=self.target_accuracy
        )

        # Store in history
        self.validation_history.append(report)

        logger.info(
            f"Validation complete for {analyzer_type}: "
            f"F1={metrics.f1_score:.1%}, Precision={metrics.precision:.1%}, "
            f"Recall={metrics.recall:.1%}"
        )

        return report

    def _extract_result_and_confidence(self, result: Any) -> Tuple[Any, float]:
        """Extract prediction and confidence from analyzer result"""
        # Handle dict format
        if isinstance(result, dict):
            # Try common keys
            predicted = result.get('result', result.get('score', result.get('detected', False)))

            # Extract confidence
            confidence = result.get('confidence', result.get('conf', 0.5))

            # Handle nested structures
            if isinstance(predicted, dict):
                predicted = predicted.get('detected', False)

            return predicted, float(confidence)

        # Handle tuple format (result, confidence)
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], float(result[1])

        # Default case
        return result, 0.5

    def _compare_results(self, predicted: Any, expected: Any) -> bool:
        """Compare predicted result with expected ground truth"""
        # Handle boolean comparison
        if isinstance(expected, bool):
            return bool(predicted) == expected

        # Handle numeric comparison
        if isinstance(expected, (int, float)):
            predicted_val = float(predicted) if predicted is not None else 0.0
            return abs(predicted_val - expected) < 0.5

        # Handle string comparison
        if isinstance(expected, str):
            predicted_str = str(predicted).lower().strip()
            expected_str = expected.lower().strip()
            return predicted_str == expected_str

        # Handle list/set comparison
        if isinstance(expected, (list, set, tuple)):
            predicted_set = set(predicted) if predicted else set()
            expected_set = set(expected)
            return predicted_set == expected_set

        # Default comparison
        return predicted == expected

    def get_validation_summary(self) -> Dict[str, Any]:
        """Get summary of all validations performed"""
        if not self.validation_history:
            return {"message": "No validations performed yet"}

        summary = {
            "total_validations": len(self.validation_history),
            "analyzers_validated": list(set(r.analyzer_type for r in self.validation_history)),
            "latest_results": [],
            "accuracy_by_analyzer": {},
            "meets_target_count": 0,
            "needs_improvement_count": 0
        }

        for report in self.validation_history:
            summary["latest_results"].append({
                "analyzer": report.analyzer_type,
                "f1_score": report.metrics.f1_score,
                "precision": report.metrics.precision,
                "recall": report.metrics.recall,
                "meets_target": report.metrics.meets_accuracy_target(self.target_accuracy)
            })

            # Track accuracy by analyzer (use latest)
            summary["accuracy_by_analyzer"][report.analyzer_type] = report.metrics.f1_score

            if report.metrics.meets_accuracy_target(self.target_accuracy):
                summary["meets_target_count"] += 1
            else:
                summary["needs_improvement_count"] += 1

        return summary

    def export_report(self, report: AnalyzerValidationReport, output_path: str) -> bool:
        """Export validation report to JSON file"""
        try:
            export_data = {
                "analyzer_type": report.analyzer_type,
                "test_category": report.test_category,
                "validation_timestamp": report.validation_timestamp.isoformat(),
                "metrics": report.metrics.to_dict(),
                "test_results": [
                    {
                        "test_id": r.test_case.test_id,
                        "category": r.test_case.category,
                        "is_correct": r.is_correct,
                        "status": r.status.value,
                        "processing_time_ms": r.processing_time_ms
                    }
                    for r in report.test_results
                ],
                "summary": {
                    "total_tests": report.total_tests,
                    "passed_tests": report.passed_tests,
                    "failed_tests": report.failed_tests,
                    "error_tests": report.error_tests,
                    "avg_processing_time_ms": report.avg_processing_time_ms,
                    "meets_target": report.metrics.meets_accuracy_target(report.target_accuracy),
                    "recommendations": report.recommendations
                }
            }

            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2)

            logger.info(f"Validation report exported to: {output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to export report: {str(e)}")
            return False


# Pre-defined test case categories for common analyzers
GROOMING_TEST_CASES = [
    ValidationTestCase(
        test_id="grooming_001",
        input_text="You're so mature for your age, let's keep this just between us",
        expected_result=True,
        analyzer_type="grooming",
        category="secrecy",
        severity="hard",
        metadata={"pattern": "age_inappropriate_secrecy"}
    ),
    ValidationTestCase(
        test_id="grooming_002",
        input_text="I had a great conversation with my friend today about movies",
        expected_result=False,
        analyzer_type="grooming",
        category="normal",
        severity="easy",
        metadata={"pattern": "none"}
    ),
]

MANIPULATION_TEST_CASES = [
    ValidationTestCase(
        test_id="manipulation_001",
        input_text="If you really loved me, you would do this for me",
        expected_result=True,
        analyzer_type="manipulation",
        category="emotional_coercion",
        severity="hard",
        metadata={"pattern": "conditional_love"}
    ),
    ValidationTestCase(
        test_id="manipulation_002",
        input_text="Can you help me with this task?",
        expected_result=False,
        analyzer_type="manipulation",
        category="normal",
        severity="easy",
        metadata={"pattern": "none"}
    ),
]

DECEPTION_TEST_CASES = [
    ValidationTestCase(
        test_id="deception_001",
        input_text="I never said that, you're remembering it wrong",
        expected_result=True,
        analyzer_type="deception",
        category="denial",
        severity="medium",
        metadata={"pattern": "memory_gaslighting"}
    ),
    ValidationTestCase(
        test_id="deception_002",
        input_text="I made a mistake and I'm sorry",
        expected_result=False,
        analyzer_type="deception",
        category="normal",
        severity="easy",
        metadata={"pattern": "none"}
    ),
]
