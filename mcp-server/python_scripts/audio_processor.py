#!/usr/bin/env python3
"""
Audio Processing Wrapper for MCP Server

Provides Python interface to audio processing pipeline for MCP server
"""

import sys
import json
from pathlib import Path

# Add parent directory to path for NLP module
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from audio import AudioNLPProcessor, AudioProcessingConfig
    from audio_transcriber import AudioTranscriber, TranscriptionConfig
    from audio_analyzer import AudioAnalyzer
    from conversation_analyzer import ConversationAnalyzer
except ImportError as e:
    print(json.dumps({
        "error": f"Failed to import audio module: {str(e)}",
        "available": False
    }))
    sys.exit(1)


def process_audio(audio_path: str, options: dict = None) -> dict:
    """
    Process audio file with transcription and analysis

    Args:
        audio_path: Path to audio file
        options: Processing options

    Returns:
        Dictionary with audio processing results
    """
    try:
        # Default options
        if options is None:
            options = {}

        enable_transcription = options.get('enable_transcription', True)
        enable_speaker_diarization = options.get('enable_speaker_diarization', True)
        enable_emotion_detection = options.get('enable_emotion_detection', True)
        enable_conversation_analysis = options.get('enable_conversation_analysis', True)

        results = {
            'success': True,
            'audio_path': audio_path,
            'processing_options': options
        }

        # Step 1: Audio Transcription
        if enable_transcription:
            transcription_config = TranscriptionConfig(
                language=options.get('language', 'en'),
                enable_punctuation=True,
                enable_speaker_diarization=enable_speaker_diarization,
                word_level_timestamps=True
            )

            transcriber = AudioTranscriber(config=transcription_config)
            transcription_result = transcriber.transcribe(audio_path)

            results['transcription'] = {
                'success': transcription_result.success,
                'text': transcription_result.text,
                'language': transcription_result.language,
                'confidence': transcription_result.confidence,
                'duration': transcription_result.duration,
                'word_count': len(transcription_result.text.split()) if transcription_result.text else 0
            }

            if transcription_result.segments:
                results['transcription']['segments'] = [
                    {
                        'start': seg.start,
                        'end': seg.end,
                        'text': seg.text,
                        'speaker': seg.speaker,
                        'confidence': seg.confidence
                    }
                    for seg in transcription_result.segments
                ]

            if transcription_result.words:
                results['transcription']['words'] = [
                    {
                        'word': word.word,
                        'start': word.start,
                        'end': word.end,
                        'confidence': word.confidence
                    }
                    for word in transcription_result.words[:100]  # Limit to first 100 words
                ]

        # Step 2: Audio Analysis
        if enable_emotion_detection or enable_speaker_diarization:
            audio_config = AudioProcessingConfig(
                enable_emotion_detection=enable_emotion_detection,
                enable_speaker_diarization=enable_speaker_diarization,
                enable_prosodic_analysis=True,
                enable_communication_style_detection=True
            )

            audio_processor = AudioNLPProcessor(config=audio_config)
            audio_result = audio_processor.process_audio(audio_path)

            results['audio_analysis'] = {
                'success': audio_result.get('success', False),
                'duration': audio_result.get('duration', 0),
                'sample_rate': audio_result.get('sample_rate', 0),
                'channels': audio_result.get('channels', 0)
            }

            # Add speaker analysis if available
            if 'speaker_analysis' in audio_result:
                speaker_data = audio_result['speaker_analysis']
                results['audio_analysis']['speakers'] = {
                    'count': speaker_data.get('speaker_count', 0),
                    'details': speaker_data.get('speakers', [])
                }

            # Add emotion analysis if available
            if 'emotion_analysis' in audio_result:
                results['audio_analysis']['emotions'] = audio_result['emotion_analysis']

            # Add behavioral analysis if available
            if 'behavioral_analysis' in audio_result:
                results['audio_analysis']['behavioral'] = audio_result['behavioral_analysis']

        # Step 3: Conversation Analysis
        if enable_conversation_analysis and enable_transcription:
            conversation_analyzer = ConversationAnalyzer()

            # Prepare conversation data
            conversation_data = {
                'transcript': transcription_result.text if enable_transcription else '',
                'segments': transcription_result.segments if enable_transcription else [],
                'duration': transcription_result.duration if enable_transcription else 0
            }

            conversation_result = conversation_analyzer.analyze_conversation(conversation_data)

            results['conversation_analysis'] = {
                'success': conversation_result.get('success', False),
                'turn_count': conversation_result.get('turn_count', 0),
                'interaction_count': conversation_result.get('interaction_count', 0),
                'average_turn_length': conversation_result.get('average_turn_length', 0),
                'communication_effectiveness': conversation_result.get('communication_effectiveness', 0)
            }

            # Add conversation dynamics
            if 'conversation_dynamics' in conversation_result:
                dynamics = conversation_result['conversation_dynamics']
                results['conversation_analysis']['dynamics'] = {
                    'balance_score': dynamics.get('balance_score', 0),
                    'engagement_level': dynamics.get('engagement_level', 'unknown'),
                    'dominant_speaker': dynamics.get('dominant_speaker', None),
                    'interruption_frequency': dynamics.get('interruption_frequency', 0)
                }

        # Step 4: Combined Summary
        results['summary'] = {
            'total_duration': transcription_result.duration if enable_transcription else 0,
            'word_count': len(transcription_result.text.split()) if enable_transcription and transcription_result.text else 0,
            'speakers_detected': audio_result.get('speaker_analysis', {}).get('speaker_count', 0) if enable_speaker_diarization else 0,
            'processing_complete': True,
            'timestamp': audio_result.get('timestamp', '')
        }

        return results

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "audio_path": audio_path,
            "processing_options": options or {}
        }


def transcribe_audio(audio_path: str, language: str = 'en') -> dict:
    """
    Transcribe audio to text

    Args:
        audio_path: Path to audio file
        language: Language code

    Returns:
        Dictionary with transcription results
    """
    try:
        config = TranscriptionConfig(
            language=language,
            enable_punctuation=True,
            enable_speaker_diarization=True,
            word_level_timestamps=True
        )

        transcriber = AudioTranscriber(config=config)
        result = transcriber.transcribe(audio_path)

        return {
            "success": result.success,
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "duration": result.duration,
            "word_count": len(result.text.split()) if result.text else 0,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "speaker": seg.speaker,
                    "confidence": seg.confidence
                }
                for seg in result.segments
            ] if result.segments else []
        }

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "audio_path": audio_path,
            "language": language
        }


def main():
    """Main entry point for MCP server"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python audio_processor.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        audio_path = params.get('audio_path', '')
        options = params.get('options', {})

        if not audio_path:
            print(json.dumps({
                "error": "No audio path provided",
                "success": False
            }))
            sys.exit(1)

        # Perform processing
        result = process_audio(audio_path, options)

        # Print result as JSON
        print(json.dumps(result, indent=2))

    except Exception as e:
        error_result = {
            "error": f"Processing failed: {str(e)}",
            "success": False
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
