#!/usr/bin/env python3
"""
Text Analysis Wrapper for MCP Server

Provides Python interface to NLP module for MCP server
"""

import sys
import json
from pathlib import Path

# Add parent directory to path for NLP module
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from nlp_module import NLPModule, ModuleConfig
    from audio import AudioNLPProcessor, AudioProcessingConfig
except ImportError as e:
    print(json.dumps({
        "error": f"Failed to import NLP module: {str(e)}",
        "available": False
    }))
    sys.exit(1)


def analyze_text(text: str, analysis_types: list = None) -> dict:
    """
    Analyze text using the NLP module

    Args:
        text: Text to analyze
        analysis_types: Types of analysis to perform

    Returns:
        Dictionary with analysis results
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

        # Process text
        result = nlp.process(text, output_format='dict')

        # Parse result if it's a string
        if isinstance(result, str):
            result = json.loads(result)

        # Add analysis metadata
        result['analysis_metadata'] = {
            'text_length': len(text),
            'word_count': len(text.split()),
            'analysis_types': analysis_types or ['all'],
            'processing_timestamp': result.get('timestamp', ''),
            'success': True
        }

        return result

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "analysis_metadata": {
                "text_length": len(text),
                "analysis_types": analysis_types or ['all'],
                "processing_timestamp": "",
                "success": False
            }
        }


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
        # Combine all texts
        combined_text = " ".join([t.get('text', '') for t in texts])

        # Analyze combined text
        result = analyze_text(combined_text, ['behavioral', 'sentiment', 'risk'])

        # Add speaker-specific analysis
        result['speaker_analysis'] = {
            'total_speakers': speaker_count,
            'individual_speakers': []
        }

        # Analyze each speaker's text separately
        for i, speaker_data in enumerate(texts):
            speaker_text = speaker_data.get('text', '')
            if speaker_text:
                speaker_result = analyze_text(speaker_text, ['sentiment', 'emotion'])
                result['speaker_analysis']['individual_speakers'].append({
                    'speaker_id': speaker_data.get('speaker_id', f'speaker_{i+1}'),
                    'text_length': len(speaker_text),
                    'word_count': len(speaker_text.split()),
                    'analysis': speaker_result
                })

        # Add conversation dynamics
        result['conversation_dynamics'] = {
            'balance_score': calculate_balance_score(texts),
            'participation_distribution': calculate_participation(texts),
            'speaker_comparison': compare_speakers(texts)
        }

        return result

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "speaker_analysis": {
                "total_speakers": speaker_count,
                "individual_speakers": [],
                "error": str(e)
            }
        }


def calculate_balance_score(texts: list) -> float:
    """Calculate how balanced the conversation is"""
    if not texts:
        return 0.0

    word_counts = [len(t.get('text', '').split()) for t in texts]
    total_words = sum(word_counts)

    if total_words == 0:
        return 0.0

    # Calculate balance using entropy
    import math
    entropy = 0.0
    for count in word_counts:
        if count > 0:
            p = count / total_words
            entropy -= p * math.log2(p)

    # Normalize by max possible entropy
    max_entropy = math.log2(len(texts))
    return entropy / max_entropy if max_entropy > 0 else 0.0


def calculate_participation(texts: list) -> dict:
    """Calculate participation distribution"""
    if not texts:
        return {}

    word_counts = [len(t.get('text', '').split()) for t in texts]
    total_words = sum(word_counts)

    if total_words == 0:
        return {}

    participation = {}
    for i, count in enumerate(word_counts):
        speaker_id = texts[i].get('speaker_id', f'speaker_{i+1}')
        participation[speaker_id] = {
            'word_count': count,
            'percentage': (count / total_words * 100) if total_words > 0 else 0
        }

    return participation


def compare_speakers(texts: list) -> dict:
    """Compare speakers in the conversation"""
    if len(texts) < 2:
        return {}

    comparisons = {}

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            speaker1_id = texts[i].get('speaker_id', f'speaker_{i+1}')
            speaker2_id = texts[j].get('speaker_id', f'speaker_{j+1}')

            text1 = texts[i].get('text', '')
            text2 = texts[j].get('text', '')

            # Simple comparison metrics
            word_count1 = len(text1.split())
            word_count2 = len(text2.split())

            comparisons[f'{speaker1_id}_vs_{speaker2_id}'] = {
                'word_count_difference': abs(word_count1 - word_count2),
                'balance_ratio': min(word_count1, word_count2) / max(word_count1, word_count2) if max(word_count1, word_count2) > 0 else 0,
                'length_similarity': 1.0 - abs(word_count1 - word_count2) / (word_count1 + word_count2) if (word_count1 + word_count2) > 0 else 0
            }

    return comparisons


def main():
    """Main entry point for MCP server"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python text_analyzer.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        text = params.get('text', '')
        analysis_types = params.get('analysis_types', ['all'])

        # Perform analysis
        if text:
            result = analyze_text(text, analysis_types)
        else:
            result = {
                "error": "No text provided",
                "success": False
            }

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
