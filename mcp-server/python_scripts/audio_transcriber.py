#!/usr/bin/env python3
"""
Audio Transcription Wrapper for MCP Server

Provides Python interface to audio transcription for MCP server
"""

import sys
import json
from pathlib import Path

# Add parent directory to path for NLP module
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from audio_transcriber import AudioTranscriber, TranscriptionConfig
except ImportError as e:
    print(json.dumps({
        "error": f"Failed to import audio transcriber: {str(e)}",
        "available": False
    }))
    sys.exit(1)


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
        # Configure transcription
        config = TranscriptionConfig(
            language=language,
            enable_punctuation=True,
            enable_speaker_diarization=True,
            word_level_timestamps=True,
            enable_confidence_calibration=True
        )

        # Initialize transcriber
        transcriber = AudioTranscriber(config=config)

        # Perform transcription
        result = transcriber.transcribe(audio_path)

        # Format response
        response = {
            "success": result.success,
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "duration": result.duration,
            "word_count": len(result.text.split()) if result.text else 0,
            "audio_path": audio_path
        }

        # Add segments if available
        if result.segments:
            response["segments"] = [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "speaker": seg.speaker,
                    "confidence": seg.confidence
                }
                for seg in result.segments
            ]

        # Add words if available
        if result.words:
            response["words"] = [
                {
                    "word": word.word,
                    "start": word.start,
                    "end": word.end,
                    "confidence": word.confidence
                }
                for word in result.words[:100]  # Limit to first 100 words
            ]

        return response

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
            "usage": "python audio_transcriber.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        audio_path = params.get('audio_path', '')
        language = params.get('language', 'en')

        if not audio_path:
            print(json.dumps({
                "error": "No audio path provided",
                "success": False
            }))
            sys.exit(1)

        # Perform transcription
        result = transcribe_audio(audio_path, language)

        # Print result as JSON
        print(json.dumps(result, indent=2))

    except Exception as e:
        error_result = {
            "error": f"Transcription failed: {str(e)}",
            "success": False
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
