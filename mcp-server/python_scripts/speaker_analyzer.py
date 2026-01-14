#!/usr/bin/env python3
"""
Speaker Analysis Wrapper for MCP Server

Provides Python interface to multi-speaker analysis for MCP server
"""

import sys
import json
from pathlib import Path

# Add parent directory to path for NLP module
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from nlp_module import NLPModule, ModuleConfig
except ImportError as e:
    print(json.dumps({
        "error": f"Failed to import NLP module: {str(e)}",
        "available": False
    }))
    sys.exit(1)


def analyze_speakers(texts: list, speaker_count: int = 2) -> dict:
    """
    Analyze multiple speakers in conversation

    Args:
        texts: List of speaker texts with metadata
        speaker_count: Expected number of speakers

    Returns:
        Dictionary with speaker analysis results
    """
    try:
        # Configure NLP module
        config = ModuleConfig(
            enable_sentiment_analysis=True,
            enable_behavioral_analysis=True,
            enable_grooming_detection=True,
            enable_risk_assessment=True,
            enable_caching=True,
            include_confidence_scores=True,
            include_explanations=True
        )

        # Initialize NLP module
        nlp = NLPModule(config=config)

        results = {
            'success': True,
            'total_speakers': len(texts),
            'expected_speakers': speaker_count,
            'individual_speakers': [],
            'conversation_analysis': {}
        }

        # Analyze each speaker separately
        for i, speaker_data in enumerate(texts):
            speaker_id = speaker_data.get('speaker_id', f'speaker_{i+1}')
            speaker_text = speaker_data.get('text', '')

            if not speaker_text:
                continue

            # Process speaker text
            speaker_result = nlp.process(speaker_text, output_format='dict')

            # Parse result if it's a string
            if isinstance(speaker_result, str):
                speaker_result = json.loads(speaker_result)

            # Extract speaker metrics
            speaker_metrics = {
                'speaker_id': speaker_id,
                'text_length': len(speaker_text),
                'word_count': len(speaker_text.split()),
                'analysis': speaker_result
            }

            # Extract sentiment
            if 'sentiment' in speaker_result:
                sentiment = speaker_result['sentiment']
                speaker_metrics['sentiment'] = {
                    'label': sentiment.get('label', 'neutral'),
                    'confidence': sentiment.get('confidence', 0),
                    'scores': sentiment.get('scores', {})
                }

            # Extract emotions
            if 'emotions' in speaker_result:
                emotions = speaker_result['emotions']
                speaker_metrics['emotions'] = {
                    'primary': emotions.get('primary', {}),
                    'all': emotions.get('emotions', {})
                }

            # Extract behavioral patterns
            if 'behavioral' in speaker_result:
                behavioral = speaker_result['behavioral']
                speaker_metrics['behavioral'] = {
                    'patterns': behavioral.get('patterns', []),
                    'confidence': behavioral.get('confidence', 0)
                }

            # Extract risk indicators
            if 'risk_assessment' in speaker_result:
                risk = speaker_result['risk_assessment']
                speaker_metrics['risk'] = {
                    'level': risk.get('level', 'low'),
                    'confidence': risk.get('confidence', 0),
                    'indicators': risk.get('indicators', [])
                }

            results['individual_speakers'].append(speaker_metrics)

        # Analyze conversation dynamics
        if len(texts) > 1:
            results['conversation_analysis'] = analyze_conversation_dynamics(results['individual_speakers'])

        # Calculate overall conversation metrics
        results['summary'] = calculate_conversation_summary(results['individual_speakers'])

        return results

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "total_speakers": len(texts) if texts else 0,
            "expected_speakers": speaker_count
        }


def analyze_conversation_dynamics(speakers: list) -> dict:
    """
    Analyze conversation dynamics between speakers

    Args:
        speakers: List of speaker analysis results

    Returns:
        Dictionary with conversation dynamics
    """
    try:
        dynamics = {
            'balance_score': 0.0,
            'sentiment_distribution': {},
            'communication_styles': {},
            'interaction_summary': {}
        }

        if not speakers:
            return dynamics

        # Calculate balance score based on participation
        word_counts = [s.get('word_count', 0) for s in speakers]
        total_words = sum(word_counts)

        if total_words > 0:
            # Use entropy to measure balance
            import math
            entropy = 0.0
            for count in word_counts:
                if count > 0:
                    p = count / total_words
                    entropy -= p * math.log2(p)

            # Normalize by max possible entropy
            max_entropy = math.log2(len(speakers))
            dynamics['balance_score'] = entropy / max_entropy if max_entropy > 0 else 0.0

        # Analyze sentiment distribution
        sentiment_labels = [s.get('sentiment', {}).get('label', 'neutral') for s in speakers]
        sentiment_counts = {}
        for label in sentiment_labels:
            sentiment_counts[label] = sentiment_counts.get(label, 0) + 1

        dynamics['sentiment_distribution'] = sentiment_counts

        # Analyze communication styles
        for speaker in speakers:
            speaker_id = speaker.get('speaker_id', 'unknown')
            behavioral = speaker.get('behavioral', {})
            patterns = behavioral.get('patterns', [])

            # Identify communication style from patterns
            style = 'neutral'
            if any('manipulative' in str(p).lower() for p in patterns):
                style = 'potentially_manipulative'
            elif any('dominant' in str(p).lower() for p in patterns):
                style = 'dominant'
            elif any('passive' in str(p).lower() for p in patterns):
                style = 'passive'

            dynamics['communication_styles'][speaker_id] = style

        # Calculate interaction summary
        dynamics['interaction_summary'] = {
            'speaker_count': len(speakers),
            'avg_word_count': total_words / len(speakers) if speakers else 0,
            'most_active_speaker': max(speakers, key=lambda s: s.get('word_count', 0)).get('speaker_id', 'unknown') if speakers else None,
            'sentiment_range': len(set(sentiment_labels))
        }

        return dynamics

    except Exception as e:
        return {
            'error': str(e),
            'balance_score': 0.0,
            'sentiment_distribution': {},
            'communication_styles': {},
            'interaction_summary': {}
        }


def calculate_conversation_summary(speakers: list) -> dict:
    """
    Calculate overall conversation summary

    Args:
        speakers: List of speaker analysis results

    Returns:
        Dictionary with summary metrics
    """
    try:
        summary = {
            'total_word_count': sum(s.get('word_count', 0) for s in speakers),
            'average_sentiment': 'neutral',
            'dominant_emotions': [],
            'risk_level': 'low',
            'communication_effectiveness': 'unknown',
            'key_insights': []
        }

        if not speakers:
            return summary

        # Calculate average sentiment
        sentiments = [s.get('sentiment', {}).get('label', 'neutral') for s in speakers]
        sentiment_counts = {}
        for sentiment in sentiments:
            sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1

        if sentiment_counts:
            summary['average_sentiment'] = max(sentiment_counts, key=sentiment_counts.get)

        # Collect dominant emotions
        all_emotions = []
        for speaker in speakers:
            emotions = speaker.get('emotions', {})
            primary = emotions.get('primary', {})
            if primary:
                all_emotions.append(primary.get('label', ''))

        if all_emotions:
            emotion_counts = {}
            for emotion in all_emotions:
                if emotion:
                    emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

            summary['dominant_emotions'] = sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)[:3]

        # Determine overall risk level
        risk_levels = [s.get('risk', {}).get('level', 'low') for s in speakers]
        risk_scores = {'low': 0, 'moderate': 1, 'high': 2, 'critical': 3}
        max_risk = max(risk_scores.get(level, 0) for level in risk_levels)

        summary['risk_level'] = max_risk

        # Generate key insights
        if len(speakers) > 1:
            summary['key_insights'].append(f"Conversation involves {len(speakers)} speakers")

        if summary['balance_score'] > 0.7:
            summary['key_insights'].append("Balanced conversation with equitable participation")
        elif summary['balance_score'] < 0.3:
            summary['key_insights'].append("Uneven conversation with dominant speaker")

        if summary['average_sentiment'] != 'neutral':
            summary['key_insights'].append(f"Overall sentiment: {summary['average_sentiment']}")

        if summary['risk_level'] >= 2:
            summary['key_insights'].append("High risk indicators detected - review recommended")

        return summary

    except Exception as e:
        return {
            'error': str(e),
            'total_word_count': 0,
            'average_sentiment': 'unknown',
            'dominant_emotions': [],
            'risk_level': 'unknown',
            'communication_effectiveness': 'unknown',
            'key_insights': []
        }


def main():
    """Main entry point for MCP server"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python speaker_analyzer.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        texts = params.get('texts', [])
        speaker_count = params.get('speaker_count', 2)

        if not texts:
            print(json.dumps({
                "error": "No texts provided",
                "success": False
            }))
            sys.exit(1)

        # Perform analysis
        result = analyze_speakers(texts, speaker_count)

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
