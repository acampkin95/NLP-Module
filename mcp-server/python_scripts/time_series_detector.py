#!/usr/bin/env python3
"""
Time Series Detection and Analysis

Detects and analyzes time series patterns in data
"""

import sys
import json
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple


def detect_time_series(data: List[float], timestamps: List[str] = None) -> dict:
    """
    Detect time series patterns in data

    Args:
        data: Time series data points
        timestamps: Optional timestamps for data points

    Returns:
        Dictionary with time series analysis results
    """
    try:
        # Convert to numpy array
        values = np.array(data)

        # Basic statistics
        stats = {
            'count': len(values),
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values)),
            'range': float(np.max(values) - np.min(values))
        }

        # Detect trends
        trend = detect_trend(values)

        # Detect seasonality
        seasonality = detect_seasonality(values)

        # Detect anomalies
        anomalies = detect_anomalies(values)

        # Detect patterns
        patterns = detect_patterns(values)

        # Calculate moving averages
        moving_averages = calculate_moving_averages(values)

        # Calculate rate of change
        rate_of_change = calculate_rate_of_change(values)

        # Create timestamps if not provided
        if not timestamps:
            timestamps = generate_timestamps(len(values))

        # Compile results
        result = {
            'success': True,
            'statistics': stats,
            'trend': trend,
            'seasonality': seasonality,
            'anomalies': anomalies,
            'patterns': patterns,
            'moving_averages': moving_averages,
            'rate_of_change': rate_of_change,
            'data_points': len(values),
            'time_span': {
                'start': timestamps[0] if timestamps else None,
                'end': timestamps[-1] if timestamps else None
            },
            'quality_score': calculate_quality_score(values),
            'recommendations': generate_recommendations(trend, seasonality, anomalies)
        }

        return result

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "data_points": len(data) if data else 0
        }


def detect_trend(values: np.ndarray) -> dict:
    """Detect trend in time series"""
    try:
        # Linear regression
        x = np.arange(len(values))
        coeffs = np.polyfit(x, values, 1)
        slope = coeffs[0]
        intercept = coeffs[1]

        # Calculate R-squared
        y_pred = slope * x + intercept
        ss_res = np.sum((values - y_pred) ** 2)
        ss_tot = np.sum((values - np.mean(values)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Determine trend direction and strength
        if abs(slope) < 0.01:
            direction = "stable"
            strength = "weak"
        elif slope > 0:
            direction = "increasing"
            strength = "strong" if abs(slope) > 0.1 else "moderate"
        else:
            direction = "decreasing"
            strength = "strong" if abs(slope) > 0.1 else "moderate"

        return {
            "direction": direction,
            "strength": strength,
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_squared),
            "equation": f"y = {slope:.4f}x + {intercept:.4f}",
            "confidence": float(r_squared)
        }

    except Exception as e:
        return {
            "error": str(e),
            "direction": "unknown",
            "strength": "unknown"
        }


def detect_seasonality(values: np.ndarray) -> dict:
    """Detect seasonality in time series"""
    try:
        # Simple seasonality detection using autocorrelation
        # For more advanced detection, would use FFT or other methods

        n = len(values)
        if n < 4:
            return {
                "has_seasonality": False,
                "period": None,
                "strength": 0.0
            }

        # Calculate autocorrelation at different lags
        max_lag = min(n // 2, 24)  # Check up to 24 periods or half the data
        autocorr = []

        for lag in range(1, max_lag + 1):
            if n - lag > 0:
                corr = np.corrcoef(values[:-lag], values[lag:])[0, 1]
                if not np.isnan(corr):
                    autocorr.append((lag, abs(corr)))

        # Find the lag with highest autocorrelation
        if autocorr:
            best_period, best_corr = max(autocorr, key=lambda x: x[1])
            strength = best_corr

            # Determine if seasonality is significant
            has_seasonality = strength > 0.5 and best_period > 1
        else:
            best_period = None
            strength = 0.0
            has_seasonality = False

        return {
            "has_seasonality": has_seasonality,
            "period": best_period,
            "strength": float(strength),
            "confidence": float(strength)
        }

    except Exception as e:
        return {
            "error": str(e),
            "has_seasonality": False,
            "period": None,
            "strength": 0.0
        }


def detect_anomalies(values: np.ndarray, threshold: float = 2.0) -> dict:
    """Detect anomalies using statistical methods"""
    try:
        mean = np.mean(values)
        std = np.std(values)

        # Z-score method
        z_scores = np.abs((values - mean) / std)
        anomaly_indices = np.where(z_scores > threshold)[0].tolist()

        # IQR method
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        iqr_anomalies = np.where((values < lower_bound) | (values > upper_bound))[0].tolist()

        # Combine methods
        all_anomalies = sorted(set(anomaly_indices + iqr_anomalies))

        # Get anomaly values
        anomaly_values = [values[i] for i in all_anomalies]

        return {
            "count": len(all_anomalies),
            "percentage": (len(all_anomalies) / len(values) * 100) if len(values) > 0 else 0,
            "indices": all_anomalies,
            "values": anomaly_values,
            "method": "z_score_and_iqr",
            "threshold": threshold,
            "severity": "high" if len(all_anomalies) > len(values) * 0.1 else "moderate" if len(all_anomalies) > len(values) * 0.05 else "low"
        }

    except Exception as e:
        return {
            "error": str(e),
            "count": 0,
            "percentage": 0,
            "indices": [],
            "values": []
        }


def detect_patterns(values: np.ndarray) -> dict:
    """Detect patterns in time series"""
    try:
        patterns = {
            "has_patterns": False,
            "pattern_types": [],
            "confidence": 0.0
        }

        if len(values) < 4:
            return patterns

        # Detect monotonic sequences
        increasing = all(values[i] <= values[i+1] for i in range(len(values)-1))
        decreasing = all(values[i] >= values[i+1] for i in range(len(values)-1))

        if increasing:
            patterns["pattern_types"].append("monotonic_increasing")
            patterns["has_patterns"] = True
        elif decreasing:
            patterns["pattern_types"].append("monotonic_decreasing")
            patterns["has_patterns"] = True

        # Detect cyclical patterns (simplified)
        # Look for repeated patterns
        n = len(values)
        for period in range(2, min(n // 2, 10)):
            cycles = []
            for start in range(0, n - period, period):
                end = start + period
                if end < n:
                    cycles.append(values[start:end])

            if len(cycles) > 1:
                # Check if cycles are similar
                avg_cycle = np.mean(cycles, axis=0)
                similarities = []
                for cycle in cycles:
                    corr = np.corrcoef(cycle, avg_cycle)[0, 1]
                    if not np.isnan(corr):
                        similarities.append(abs(corr))

                if similarities and np.mean(similarities) > 0.7:
                    patterns["pattern_types"].append(f"cyclical_period_{period}")
                    patterns["has_patterns"] = True
                    patterns["confidence"] = float(np.mean(similarities))
                    break

        return patterns

    except Exception as e:
        return {
            "error": str(e),
            "has_patterns": False,
            "pattern_types": [],
            "confidence": 0.0
        }


def calculate_moving_averages(values: np.ndarray, windows: List[int] = None) -> dict:
    """Calculate moving averages"""
    if windows is None:
        windows = [3, 5, 10, 20]

    try:
        result = {}
        n = len(values)

        for window in windows:
            if window < n:
                ma = []
                for i in range(n - window + 1):
                    ma.append(float(np.mean(values[i:i+window])))
                result[f"ma_{window}"] = ma

        return result

    except Exception as e:
        return {
            "error": str(e),
            "available_windows": []
        }


def calculate_rate_of_change(values: np.ndarray) -> dict:
    """Calculate rate of change"""
    try:
        if len(values) < 2:
            return {
                "average_rate": 0.0,
                "instantaneous_rates": []
            }

        # Calculate instantaneous rates (differences)
        diffs = np.diff(values)
        instantaneous_rates = diffs.tolist()

        # Calculate average rate
        avg_rate = float(np.mean(diffs))

        # Calculate acceleration (rate of change of rate)
        if len(diffs) > 1:
            acceleration = np.diff(diffs).tolist()
        else:
            acceleration = []

        return {
            "average_rate": avg_rate,
            "instantaneous_rates": instantaneous_rates,
            "acceleration": acceleration,
            "max_rate": float(np.max(diffs)) if len(diffs) > 0 else 0.0,
            "min_rate": float(np.min(diffs)) if len(diffs) > 0 else 0.0,
            "volatility": float(np.std(diffs)) if len(diffs) > 0 else 0.0
        }

    except Exception as e:
        return {
            "error": str(e),
            "average_rate": 0.0,
            "instantaneous_rates": []
        }


def calculate_quality_score(values: np.ndarray) -> float:
    """Calculate quality score for time series"""
    try:
        if len(values) < 2:
            return 0.5

        score = 1.0

        # Penalize for NaN or inf values
        if np.any(np.isnan(values)) or np.any(np.isinf(values)):
            score -= 0.3

        # Penalize for too little data
        if len(values) < 10:
            score -= 0.2

        # Penalize for high variance relative to mean
        mean_val = np.mean(values)
        if mean_val != 0:
            cv = np.std(values) / abs(mean_val)
            if cv > 1.0:
                score -= 0.2

        return max(0.0, min(1.0, score))

    except Exception as e:
        return 0.5


def generate_recommendations(trend: dict, seasonality: dict, anomalies: dict) -> List[str]:
    """Generate recommendations based on analysis"""
    recommendations = []

    # Trend recommendations
    if trend.get("direction") == "increasing" and trend.get("strength") == "strong":
        recommendations.append("Strong upward trend detected - consider if this is sustainable")
    elif trend.get("direction") == "decreasing" and trend.get("strength") == "strong":
        recommendations.append("Strong downward trend detected - investigate potential causes")

    # Seasonality recommendations
    if seasonality.get("has_seasonality"):
        recommendations.append(
            f"Seasonal pattern detected with period of {seasonality.get('period')} - "
            "account for seasonality in forecasting"
        )

    # Anomaly recommendations
    if anomalies.get("count", 0) > 0:
        if anomalies.get("severity") == "high":
            recommendations.append(
                f"High number of anomalies ({anomalies.get('count')}) detected - "
                "investigate unusual events"
            )
        else:
            recommendations.append(
                f"Few anomalies detected ({anomalies.get('count')}) - data appears consistent"
            )

    # General recommendations
    if len(recommendations) == 0:
        recommendations.append("Time series appears stable with no significant patterns")

    return recommendations


def generate_timestamps(count: int) -> List[str]:
    """Generate timestamps for data points"""
    now = datetime.now()
    timestamps = []

    for i in range(count):
        timestamp = now - timedelta(minutes=count - i)
        timestamps.append(timestamp.isoformat())

    return timestamps


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python time_series_detector.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        data = params.get('data', [])
        timestamps = params.get('timestamps', [])

        if not data:
            print(json.dumps({
                "error": "No data provided",
                "success": False
            }))
            sys.exit(1)

        # Perform analysis
        result = detect_time_series(data, timestamps)

        # Print result
        print(json.dumps(result, indent=2))

    except Exception as e:
        error_result = {
            "error": f"Analysis failed: {str(e)}",
            "success": False
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
