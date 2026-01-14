#!/usr/bin/env python3
"""
Feedback Generation Wrapper for MCP Server

Provides Python interface to feedback generation for MCP server
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List


def generate_feedback(analysis_results: Dict[str, Any], feedback_type: str = 'general', context: str = '') -> Dict[str, Any]:
    """
    Generate feedback based on analysis results

    Args:
        analysis_results: Results from text, audio, or time series analysis
        feedback_type: Type of feedback to generate (performance, communication, trend, general)
        context: Additional context for feedback

    Returns:
        Dictionary with feedback and recommendations
    """
    try:
        feedback = {
            "success": True,
            "feedback_type": feedback_type,
            "generated_at": datetime.now().isoformat(),
            "context": context,
            "feedback": [],
            "recommendations": [],
            "summary": ""
        }

        # Generate feedback based on type
        if feedback_type == 'performance':
            feedback.update(generate_performance_feedback(analysis_results, context))
        elif feedback_type == 'communication':
            feedback.update(generate_communication_feedback(analysis_results, context))
        elif feedback_type == 'trend':
            feedback.update(generate_trend_feedback(analysis_results, context))
        else:  # general
            feedback.update(generate_general_feedback(analysis_results, context))

        return feedback

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "feedback_type": feedback_type,
            "feedback": [],
            "recommendations": []
        }


def generate_performance_feedback(results: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Generate performance-focused feedback"""
    feedback = {
        "feedback": [],
        "recommendations": [],
        "summary": ""
    }

    # Analyze text performance
    if 'sentiment' in results:
        sentiment = results['sentiment']
        label = sentiment.get('label', 'neutral')
        confidence = sentiment.get('confidence', 0)

        if label == 'positive' and confidence > 0.8:
            feedback["feedback"].append("Strong positive sentiment detected with high confidence")
            feedback["recommendations"].append("Maintain this positive tone in future communications")
        elif label == 'negative':
            feedback["feedback"].append("Negative sentiment detected")
            feedback["recommendations"].append("Consider addressing concerns that may be causing negative sentiment")

    # Analyze emotions
    if 'emotions' in results:
        emotions = results['emotions']
        primary = emotions.get('primary', {})
        emotion_label = primary.get('label', '')

        if emotion_label:
            feedback["feedback"].append(f"Primary emotion detected: {emotion_label}")

            if emotion_label in ['anger', 'frustration']:
                feedback["recommendations"].append("High emotion levels detected - consider calming strategies")
            elif emotion_label in ['joy', 'excitement']:
                feedback["recommendations"].append("Positive emotions can enhance communication effectiveness")

    # Analyze behavioral patterns
    if 'behavioral' in results:
        behavioral = results['behavioral']
        patterns = behavioral.get('patterns', [])

        if patterns:
            feedback["feedback"].append(f"Behavioral patterns detected: {', '.join(patterns[:3])}")

            if any('manipulative' in str(p).lower() for p in patterns):
                feedback["recommendations"].append("Avoid manipulative communication patterns - focus on transparent dialogue")

    # Generate summary
    if feedback["feedback"]:
        feedback["summary"] = "Performance feedback generated based on detected communication patterns and emotional state"
    else:
        feedback["summary"] = "No significant patterns detected - communication appears neutral and stable"

    return feedback


def generate_communication_feedback(results: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Generate communication-focused feedback"""
    feedback = {
        "feedback": [],
        "recommendations": [],
        "summary": ""
    }

    # Analyze speaker balance (for multi-speaker data)
    if 'conversation_analysis' in results:
        conv_analysis = results['conversation_analysis']
        balance_score = conv_analysis.get('balance_score', 0)

        if balance_score > 0.7:
            feedback["feedback"].append(f"Excellent communication balance (score: {balance_score:.2f})")
            feedback["recommendations"].append("Continue fostering balanced participation in conversations")
        elif balance_score < 0.3:
            feedback["feedback"].append(f"Communication imbalance detected (score: {balance_score:.2f})")
            feedback["recommendations"].append("Encourage more equal participation from all speakers")

    # Analyze sentiment distribution
    if 'sentiment_distribution' in results:
        sent_dist = results['sentiment_distribution']
        total_speakers = sum(sent_dist.values())

        if total_speakers > 0:
            if len(sent_dist) == 1 and 'neutral' in sent_dist:
                feedback["feedback"].append("Consistently neutral sentiment across all speakers")
                feedback["recommendations"].append("Consider adding more emotional engagement to conversations")
            elif len(sent_dist) > 2:
                feedback["feedback"].append("Diverse emotional expressions detected")
                feedback["recommendations"].append("Acknowledge and address different emotional perspectives")

    # Analyze communication styles
    if 'communication_styles' in results:
        styles = results['communication_styles']
        style_counts = {}

        for speaker, style in styles.items():
            style_counts[style] = style_counts.get(style, 0) + 1

        if 'potentially_manipulative' in style_counts:
            count = style_counts['potentially_manipulative']
            feedback["feedback"].append(f"{count} speaker(s) showing potentially manipulative communication patterns")
            feedback["recommendations"].append("Address manipulative behaviors through clear, direct communication")

        if 'dominant' in style_counts:
            count = style_counts['dominant']
            feedback["feedback"].append(f"{count} speaker(s) showing dominant communication style")
            feedback["recommendations"].append("Balance dominant speakers with encouragement for quieter participants")

    # Generate summary
    feedback["summary"] = "Communication feedback based on interaction patterns and speaker dynamics"

    return feedback


def generate_trend_feedback(results: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Generate trend-focused feedback"""
    feedback = {
        "feedback": [],
        "recommendations": [],
        "summary": ""
    }

    # Analyze trend
    if 'trend' in results:
        trend = results['trend']
        direction = trend.get('direction', 'unknown')
        strength = trend.get('strength', 'unknown')

        if direction == 'increasing':
            feedback["feedback"].append(f"Upward trend detected (strength: {strength})")
            feedback["recommendations"].append("Leverage positive momentum - investigate what's driving the increase")
        elif direction == 'decreasing':
            feedback["feedback"].append(f"Downward trend detected (strength: {strength})")
            feedback["recommendations"].append("Address declining trend - identify root causes and implement corrective measures")

    # Analyze seasonality
    if 'seasonality' in results:
        seasonality = results['seasonality']
        if seasonality.get('has_seasonality'):
            period = seasonality.get('period')
            feedback["feedback"].append(f"Seasonal pattern detected with period of {period}")
            feedback["recommendations"].append("Plan for seasonal variations in future analysis and forecasting")

    # Analyze anomalies
    if 'anomalies' in results:
        anomalies = results['anomalies']
        count = anomalies.get('count', 0)
        severity = anomalies.get('severity', 'low')

        if count > 0:
            feedback["feedback"].append(f"{count} anomalies detected (severity: {severity})")
            feedback["recommendations"].append("Investigate anomalous data points for insights or data quality issues")

    # Generate summary
    if 'key_findings' in results.get('summary', {}):
        findings = results['summary']['key_findings']
        feedback["summary"] = f"Trend analysis identified: {', '.join(findings[:3])}"
    else:
        feedback["summary"] = "Trend feedback based on time series analysis"

    return feedback


def generate_general_feedback(results: Dict[str, Any], context: str) -> Dict[str, Any]:
    """Generate general feedback"""
    feedback = {
        "feedback": [],
        "recommendations": [],
        "summary": ""
    }

    # Collect key findings
    if 'sentiment' in results:
        sentiment = results['sentiment']
        label = sentiment.get('label', 'neutral')
        confidence = sentiment.get('confidence', 0)
        feedback["feedback"].append(f"Overall sentiment: {label} (confidence: {confidence:.2f})")

    if 'emotions' in results:
        emotions = results['emotions']
        primary = emotions.get('primary', {})
        if primary:
            feedback["feedback"].append(f"Primary emotion: {primary.get('label', 'unknown')}")

    if 'risk_assessment' in results:
        risk = results['risk_assessment']
        level = risk.get('level', 'low')
        feedback["feedback"].append(f"Risk level: {level}")

        if level in ['high', 'critical']:
            feedback["recommendations"].append("High risk indicators require immediate attention and review")

    if 'trend' in results:
        trend = results['trend']
        direction = trend.get('direction', 'stable')
        feedback["feedback"].append(f"Trend direction: {direction}")

    if 'anomalies' in results:
        anomalies = results['anomalies']
        count = anomalies.get('count', 0)
        if count > 0:
            feedback["feedback"].append(f"{count} anomalies detected in data")

    # General recommendations
    if not feedback["recommendations"]:
        feedback["recommendations"].append("Continue monitoring and analysis for ongoing insights")

    feedback["summary"] = "General feedback based on comprehensive analysis of provided data"

    return feedback


def main():
    """Main entry point for MCP server"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python feedback_generator.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        analysis_results = params.get('analysis_results', {})
        feedback_type = params.get('feedback_type', 'general')
        context = params.get('context', '')

        if not analysis_results:
            print(json.dumps({
                "error": "No analysis results provided",
                "success": False
            }))
            sys.exit(1)

        # Generate feedback
        result = generate_feedback(analysis_results, feedback_type, context)

        # Print result as JSON
        print(json.dumps(result, indent=2))

    except Exception as e:
        error_result = {
            "error": f"Feedback generation failed: {str(e)}",
            "success": False
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
