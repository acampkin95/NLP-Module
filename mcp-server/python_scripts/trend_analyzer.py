#!/usr/bin/env python3
"""
Trend Analysis Wrapper for MCP Server

Provides Python interface to trend analysis for MCP server
"""

import sys
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

# Import time series detector
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from time_series_detector import (
    detect_trend,
    detect_seasonality,
    detect_anomalies,
    detect_patterns,
    calculate_moving_averages,
    calculate_rate_of_change
)


def analyze_trends(data: List[float], analysis_type: str = 'trend') -> dict:
    """
    Analyze trends in time series data

    Args:
        data: Time series data
        analysis_type: Type of trend analysis (trend, seasonality, anomalies, forecast)

    Returns:
        Dictionary with trend analysis results
    """
    try:
        if not data or len(data) < 2:
            return {
                "error": "Insufficient data for analysis",
                "success": False,
                "analysis_type": analysis_type
            }

        values = np.array(data)

        results = {
            "success": True,
            "analysis_type": analysis_type,
            "data_points": len(values)
        }

        # Perform requested analysis
        if analysis_type == 'trend' or analysis_type == 'all':
            trend_result = detect_trend(values)
            results['trend'] = trend_result

            # Add trend interpretation
            if 'direction' in trend_result:
                direction = trend_result['direction']
                strength = trend_result.get('strength', 'unknown')
                confidence = trend_result.get('confidence', 0)

                if direction == 'increasing' and strength == 'strong':
                    interpretation = "Strong upward trend detected - data is increasing significantly over time"
                elif direction == 'decreasing' and strength == 'strong':
                    interpretation = "Strong downward trend detected - data is decreasing significantly over time"
                elif direction == 'increasing':
                    interpretation = "Moderate upward trend detected - data shows gradual increase"
                elif direction == 'decreasing':
                    interpretation = "Moderate downward trend detected - data shows gradual decrease"
                else:
                    interpretation = "No significant trend detected - data appears stable"

                results['trend']['interpretation'] = interpretation

        if analysis_type == 'seasonality' or analysis_type == 'all':
            seasonality_result = detect_seasonality(values)
            results['seasonality'] = seasonality_result

            # Add seasonality interpretation
            if seasonality_result.get('has_seasonality'):
                period = seasonality_result.get('period')
                strength = seasonality_result.get('strength', 0)
                results['seasonality']['interpretation'] = f"Seasonal pattern detected with period of {period} and strength {strength:.2f}"
            else:
                results['seasonality']['interpretation'] = "No significant seasonality detected"

        if analysis_type == 'anomalies' or analysis_type == 'all':
            anomalies_result = detect_anomalies(values)
            results['anomalies'] = anomalies_result

            # Add anomaly interpretation
            count = anomalies_result.get('count', 0)
            percentage = anomalies_result.get('percentage', 0)
            severity = anomalies_result.get('severity', 'low')

            if count > 0:
                results['anomalies']['interpretation'] = f"{count} anomalies detected ({percentage:.1f}% of data) - severity: {severity}"
            else:
                results['anomalies']['interpretation'] = "No anomalies detected - data appears consistent"

        if analysis_type == 'forecast' or analysis_type == 'all':
            # Generate simple forecast based on trend
            forecast_result = generate_forecast(values)
            results['forecast'] = forecast_result

        # Calculate summary metrics
        results['summary'] = generate_trend_summary(results)

        return results

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "analysis_type": analysis_type
        }


def generate_forecast(values: np.ndarray, periods: int = 5) -> dict:
    """
    Generate simple forecast based on linear trend

    Args:
        values: Time series data
        periods: Number of periods to forecast

    Returns:
        Dictionary with forecast results
    """
    try:
        if len(values) < 2:
            return {
                "error": "Insufficient data for forecasting",
                "forecast": []
            }

        # Calculate linear trend
        x = np.arange(len(values))
        coeffs = np.polyfit(x, values, 1)
        slope = coeffs[0]
        intercept = coeffs[1]

        # Generate forecast
        forecast_x = np.arange(len(values), len(values) + periods)
        forecast_values = slope * forecast_x + intercept

        # Calculate confidence intervals (simplified)
        residuals = values - (slope * x + intercept)
        std_error = np.std(residuals)

        forecast_data = []
        for i, val in enumerate(forecast_values):
            forecast_data.append({
                'period': len(values) + i + 1,
                'forecast': float(val),
                'lower_bound': float(val - 1.96 * std_error),
                'upper_bound': float(val + 1.96 * std_error)
            })

        return {
            'forecast': forecast_data,
            'trend_slope': float(slope),
            'confidence_interval': 0.95,
            'method': 'linear_regression',
            'note': 'Simple linear forecast - consider more sophisticated methods for complex data'
        }

    except Exception as e:
        return {
            "error": f"Forecast generation failed: {str(e)}",
            "forecast": []
        }


def generate_trend_summary(results: dict) -> dict:
    """
    Generate summary of trend analysis

    Args:
        results: Trend analysis results

    Returns:
        Dictionary with summary
    """
    summary = {
        "key_findings": [],
        "recommendations": []
    }

    # Analyze trend
    if 'trend' in results:
        trend = results['trend']
        direction = trend.get('direction', 'unknown')
        strength = trend.get('strength', 'unknown')

        if direction == 'increasing' and strength == 'strong':
            summary["key_findings"].append("Strong upward trend detected")
            summary["recommendations"].append("Investigate causes of rapid growth")
        elif direction == 'decreasing' and strength == 'strong':
            summary["key_findings"].append("Strong downward trend detected")
            summary["recommendations"].append("Investigate causes of rapid decline")

    # Analyze seasonality
    if 'seasonality' in results:
        seasonality = results['seasonality']
        if seasonality.get('has_seasonality'):
            period = seasonality.get('period')
            summary["key_findings"].append(f"Seasonal pattern detected (period: {period})")
            summary["recommendations"].append("Account for seasonality in planning and forecasting")

    # Analyze anomalies
    if 'anomalies' in results:
        anomalies = results['anomalies']
        count = anomalies.get('count', 0)
        severity = anomalies.get('severity', 'low')

        if count > 0:
            summary["key_findings"].append(f"{count} anomalies detected (severity: {severity})")
            if severity == 'high':
                summary["recommendations"].append("Investigate unusual events or data quality issues")

    return summary


def main():
    """Main entry point for MCP server"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python trend_analyzer.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        data = params.get('data', [])
        analysis_type = params.get('analysis_type', 'trend')

        if not data:
            print(json.dumps({
                "error": "No data provided",
                "success": False
            }))
            sys.exit(1)

        # Perform analysis
        result = analyze_trends(data, analysis_type)

        # Print result as JSON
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
