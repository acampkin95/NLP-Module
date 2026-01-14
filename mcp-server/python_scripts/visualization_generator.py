#!/usr/bin/env python3
"""
Visualization Generation Wrapper for MCP Server

Provides Python interface to data visualization for MCP server
"""

import sys
import json
import base64
from pathlib import Path
from typing import Dict, Any, List


def create_visualization(data: Dict[str, Any], visualization_type: str = 'time_series', output_format: str = 'html') -> Dict[str, Any]:
    """
    Create visualization for analysis results

    Args:
        data: Data to visualize
        visualization_type: Type of visualization (time_series, sentiment, emotion, speakers, trends)
        output_format: Output format (html, json, base64)

    Returns:
        Dictionary with visualization results
    """
    try:
        # Try to import visualization libraries
        try:
            import matplotlib
            matplotlib.use('Agg')  # Use non-interactive backend
            import matplotlib.pyplot as plt
            import numpy as np
            HAS_MATPLOTLIB = True
        except ImportError:
            HAS_MATPLOTLIB = False

        try:
            import plotly.graph_objects as go
            import plotly.express as px
            from plotly.utils import PlotlyJSONEncoder
            HAS_PLOTLY = True
        except ImportError:
            HAS_PLOTLY = False

        result = {
            "success": True,
            "visualization_type": visualization_type,
            "output_format": output_format,
            "visualization": None,
            "metadata": {
                "data_points": extract_data_point_count(data),
                "visualization_engines": {
                    "matplotlib": HAS_MATPLOTLIB,
                    "plotly": HAS_PLOTLY
                }
            }
        }

        # Generate visualization based on type
        if visualization_type == 'time_series':
            result["visualization"] = create_time_series_visualization(data, output_format, HAS_MATPLOTLIB, HAS_PLOTLY)
        elif visualization_type == 'sentiment':
            result["visualization"] = create_sentiment_visualization(data, output_format, HAS_MATPLOTLIB, HAS_PLOTLY)
        elif visualization_type == 'emotion':
            result["visualization"] = create_emotion_visualization(data, output_format, HAS_MATPLOTLIB, HAS_PLOTLY)
        elif visualization_type == 'speakers':
            result["visualization"] = create_speakers_visualization(data, output_format, HAS_MATPLOTLIB, HAS_PLOTLY)
        elif visualization_type == 'trends':
            result["visualization"] = create_trends_visualization(data, output_format, HAS_MATPLOTLIB, HAS_PLOTLY)
        else:
            result["visualization"] = create_generic_visualization(data, output_format, HAS_MATPLOTLIB, HAS_PLOTLY)

        return result

    except Exception as e:
        return {
            "error": str(e),
            "success": False,
            "visualization_type": visualization_type,
            "output_format": output_format
        }


def extract_data_point_count(data: Dict[str, Any]) -> int:
    """Extract number of data points from various data structures"""
    count = 0

    # Check for time series data
    if isinstance(data, dict):
        if 'data' in data and isinstance(data['data'], list):
            count = len(data['data'])
        elif 'time_series' in data:
            ts_data = data['time_series']
            if isinstance(ts_data, dict) and 'data' in ts_data:
                count = len(ts_data['data'])

    return count


def create_time_series_visualization(data: Dict[str, Any], output_format: str, has_matplotlib: bool, has_plotly: bool) -> Any:
    """Create time series visualization"""
    if not has_matplotlib and not has_plotly:
        return create_html_placeholder("Time Series Visualization", "Visualization libraries not available")

    # Extract time series data
    ts_data = None
    if isinstance(data, dict):
        if 'data' in data:
            ts_data = data['data']
        elif 'time_series' in data and 'data' in data['time_series']:
            ts_data = data['time_series']['data']

    if not ts_data:
        return create_html_placeholder("Time Series Visualization", "No time series data found")

    # Create visualization using available library
    if has_plotly:
        return create_plotly_time_series(ts_data, output_format)
    elif has_matplotlib:
        return create_matplotlib_time_series(ts_data, output_format)

    return None


def create_sentiment_visualization(data: Dict[str, Any], output_format: str, has_matplotlib: bool, has_plotly: bool) -> Any:
    """Create sentiment visualization"""
    if not has_matplotlib and not has_plotly:
        return create_html_placeholder("Sentiment Visualization", "Visualization libraries not available")

    # Extract sentiment data
    sentiment_data = None
    if isinstance(data, dict) and 'sentiment' in data:
        sentiment_data = data['sentiment']

    if not sentiment_data:
        return create_html_placeholder("Sentiment Visualization", "No sentiment data found")

    # Create pie chart for sentiment distribution
    if has_plotly:
        return create_plotly_sentiment(sentiment_data, output_format)
    elif has_matplotlib:
        return create_matplotlib_sentiment(sentiment_data, output_format)

    return None


def create_emotion_visualization(data: Dict[str, Any], output_format: str, has_matplotlib: bool, has_plotly: bool) -> Any:
    """Create emotion visualization"""
    if not has_matplotlib and not has_plotly:
        return create_html_placeholder("Emotion Visualization", "Visualization libraries not available")

    # Extract emotion data
    emotion_data = None
    if isinstance(data, dict) and 'emotions' in data:
        emotion_data = data['emotions']

    if not emotion_data:
        return create_html_placeholder("Emotion Visualization", "No emotion data found")

    # Create bar chart for emotions
    if has_plotly:
        return create_plotly_emotions(emotion_data, output_format)
    elif has_matplotlib:
        return create_matplotlib_emotions(emotion_data, output_format)

    return None


def create_speakers_visualization(data: Dict[str, Any], output_format: str, has_matplotlib: bool, has_plotly: bool) -> Any:
    """Create speakers visualization"""
    if not has_matplotlib and not has_plotly:
        return create_html_placeholder("Speakers Visualization", "Visualization libraries not available")

    # Extract speakers data
    speakers_data = None
    if isinstance(data, dict) and 'individual_speakers' in data:
        speakers_data = data['individual_speakers']

    if not speakers_data:
        return create_html_placeholder("Speakers Visualization", "No speakers data found")

    # Create comparison chart
    if has_plotly:
        return create_plotly_speakers(speakers_data, output_format)
    elif has_matplotlib:
        return create_matplotlib_speakers(speakers_data, output_format)

    return None


def create_trends_visualization(data: Dict[str, Any], output_format: str, has_matplotlib: bool, has_plotly: bool) -> Any:
    """Create trends visualization"""
    if not has_matplotlib and not has_plotly:
        return create_html_placeholder("Trends Visualization", "Visualization libraries not available")

    # Extract trend data
    trend_data = None
    if isinstance(data, dict) and 'trend' in data:
        trend_data = data['trend']

    if not trend_data:
        return create_html_placeholder("Trends Visualization", "No trend data found")

    # Create trend chart
    if has_plotly:
        return create_plotly_trends(trend_data, output_format)
    elif has_matplotlib:
        return create_matplotlib_trends(trend_data, output_format)

    return None


def create_generic_visualization(data: Dict[str, Any], output_format: str, has_matplotlib: bool, has_plotly: bool) -> Any:
    """Create generic visualization"""
    return create_html_placeholder("Data Visualization", "Visualization type not recognized")


# Plotly implementations
def create_plotly_time_series(ts_data: List[float], output_format: str) -> Any:
    """Create Plotly time series chart"""
    import plotly.graph_objects as go
    import plotly.express as px

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=ts_data,
        mode='lines+markers',
        name='Time Series'
    ))

    fig.update_layout(
        title='Time Series Analysis',
        xaxis_title='Time Point',
        yaxis_title='Value',
        template='plotly_white'
    )

    if output_format == 'json':
        return fig.to_json()
    elif output_format == 'html':
        return fig.to_html(include_plotlyjs='cdn')
    else:
        return fig.to_base64()


def create_plotly_sentiment(sentiment_data: Dict[str, Any], output_format: str) -> Any:
    """Create Plotly sentiment chart"""
    import plotly.graph_objects as go

    labels = ['Positive', 'Neutral', 'Negative']
    scores = [
        sentiment_data.get('scores', {}).get('positive', 0),
        sentiment_data.get('scores', {}).get('neutral', 0),
        sentiment_data.get('scores', {}).get('negative', 0)
    ]

    fig = go.Figure(data=[go.Pie(labels=labels, values=scores)])
    fig.update_layout(title='Sentiment Distribution')

    if output_format == 'json':
        return fig.to_json()
    elif output_format == 'html':
        return fig.to_html(include_plotlyjs='cdn')
    else:
        return fig.to_base64()


def create_plotly_emotions(emotion_data: Dict[str, Any], output_format: str) -> Any:
    """Create Plotly emotions chart"""
    import plotly.graph_objects as go

    emotions = emotion_data.get('emotions', {})
    labels = list(emotions.keys())
    values = list(emotions.values())

    fig = go.Figure(data=[go.Bar(x=labels, y=values)])
    fig.update_layout(title='Emotion Analysis', xaxis_title='Emotion', yaxis_title='Score')

    if output_format == 'json':
        return fig.to_json()
    elif output_format == 'html':
        return fig.to_html(include_plotlyjs='cdn')
    else:
        return fig.to_base64()


def create_plotly_speakers(speakers_data: List[Dict[str, Any]], output_format: str) -> Any:
    """Create Plotly speakers chart"""
    import plotly.graph_objects as go

    speaker_ids = [s.get('speaker_id', f'Speaker {i+1}') for i, s in enumerate(speakers_data)]
    word_counts = [s.get('word_count', 0) for s in speakers_data]

    fig = go.Figure(data=[go.Bar(x=speaker_ids, y=word_counts)])
    fig.update_layout(title='Speaker Participation', xaxis_title='Speaker', yaxis_title='Word Count')

    if output_format == 'json':
        return fig.to_json()
    elif output_format == 'html':
        return fig.to_html(include_plotlyjs='cdn')
    else:
        return fig.to_base64()


def create_plotly_trends(trend_data: Dict[str, Any], output_format: str) -> Any:
    """Create Plotly trends chart"""
    import plotly.graph_objects as go

    direction = trend_data.get('direction', 'stable')
    slope = trend_data.get('slope', 0)

    fig = go.Figure()
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=slope,
        title={'text': f"Trend Direction: {direction}"},
        gauge={'axis': {'range': [None, 1]},
               'bar': {'color': "darkblue"},
               'steps': [{'range': [0, 0.5], 'color': "lightgray"},
                         {'range': [0.5, 1], 'color': "gray"}]}
    ))

    if output_format == 'json':
        return fig.to_json()
    elif output_format == 'html':
        return fig.to_html(include_plotlyjs='cdn')
    else:
        return fig.to_base64()


# Matplotlib implementations
def create_matplotlib_time_series(ts_data: List[float], output_format: str) -> Any:
    """Create Matplotlib time series chart"""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(10, 6))
    plt.plot(ts_data, marker='o', linestyle='-')
    plt.title('Time Series Analysis')
    plt.xlabel('Time Point')
    plt.ylabel('Value')
    plt.grid(True)

    if output_format == 'html':
        return save_plot_as_html(plt, "Time Series")
    else:
        return save_plot_as_base64(plt)


def create_matplotlib_sentiment(sentiment_data: Dict[str, Any], output_format: str) -> Any:
    """Create Matplotlib sentiment chart"""
    import matplotlib.pyplot as plt

    labels = ['Positive', 'Neutral', 'Negative']
    scores = [
        sentiment_data.get('scores', {}).get('positive', 0),
        sentiment_data.get('scores', {}).get('neutral', 0),
        sentiment_data.get('scores', {}).get('negative', 0)
    ]

    plt.figure(figsize=(8, 8))
    plt.pie(scores, labels=labels, autopct='%1.1f%%')
    plt.title('Sentiment Distribution')

    if output_format == 'html':
        return save_plot_as_html(plt, "Sentiment")
    else:
        return save_plot_as_base64(plt)


def create_matplotlib_emotions(emotion_data: Dict[str, Any], output_format: str) -> Any:
    """Create Matplotlib emotions chart"""
    import matplotlib.pyplot as plt

    emotions = emotion_data.get('emotions', {})
    labels = list(emotions.keys())
    values = list(emotions.values())

    plt.figure(figsize=(10, 6))
    plt.bar(labels, values)
    plt.title('Emotion Analysis')
    plt.xlabel('Emotion')
    plt.ylabel('Score')
    plt.xticks(rotation=45)

    if output_format == 'html':
        return save_plot_as_html(plt, "Emotions")
    else:
        return save_plot_as_base64(plt)


def create_matplotlib_speakers(speakers_data: List[Dict[str, Any]], output_format: str) -> Any:
    """Create Matplotlib speakers chart"""
    import matplotlib.pyplot as plt

    speaker_ids = [s.get('speaker_id', f'Speaker {i+1}') for i, s in enumerate(speakers_data)]
    word_counts = [s.get('word_count', 0) for s in speakers_data]

    plt.figure(figsize=(10, 6))
    plt.bar(speaker_ids, word_counts)
    plt.title('Speaker Participation')
    plt.xlabel('Speaker')
    plt.ylabel('Word Count')

    if output_format == 'html':
        return save_plot_as_html(plt, "Speakers")
    else:
        return save_plot_as_base64(plt)


def create_matplotlib_trends(trend_data: Dict[str, Any], output_format: str) -> Any:
    """Create Matplotlib trends chart"""
    import matplotlib.pyplot as plt

    direction = trend_data.get('direction', 'stable')
    slope = trend_data.get('slope', 0)

    plt.figure(figsize=(8, 6))
    plt.text(0.5, 0.5, f'Trend: {direction}\nSlope: {slope:.4f}',
             horizontalalignment='center', verticalalignment='center',
             fontsize=20, transform=plt.gca().transAxes)
    plt.title('Trend Analysis')
    plt.axis('off')

    if output_format == 'html':
        return save_plot_as_html(plt, "Trends")
    else:
        return save_plot_as_base64(plt)


# Helper functions
def create_html_placeholder(title: str, message: str) -> str:
    """Create HTML placeholder when libraries are not available"""
    return f"""
    <div style="padding: 20px; border: 2px dashed #ccc; border-radius: 10px;">
        <h3>{title}</h3>
        <p>{message}</p>
        <p><em>Install matplotlib or plotly for visualizations</em></p>
    </div>
    """


def save_plot_as_html(plt_obj, title: str) -> str:
    """Save matplotlib plot as HTML"""
    import io
    import base64

    img_buffer = io.BytesIO()
    plt_obj.savefig(img_buffer, format='png', bbox_inches='tight')
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.read()).decode()

    html = f"""
    <div>
        <h3>{title}</h3>
        <img src="data:image/png;base64,{img_base64}" alt="{title}" />
    </div>
    """
    plt_obj.close()

    return html


def save_plot_as_base64(plt_obj) -> str:
    """Save matplotlib plot as base64"""
    import io
    import base64

    img_buffer = io.BytesIO()
    plt_obj.savefig(img_buffer, format='png', bbox_inches='tight')
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.read()).decode()
    plt_obj.close()

    return img_base64


def main():
    """Main entry point for MCP server"""
    if len(sys.argv) < 2:
        print(json.dumps({
            "error": "No arguments provided",
            "usage": "python visualization_generator.py <json_params>"
        }))
        sys.exit(1)

    try:
        # Parse arguments
        params_json = sys.argv[1]
        params = json.loads(params_json)

        # Extract parameters
        data = params.get('data', {})
        visualization_type = params.get('visualization_type', 'time_series')
        output_format = params.get('output_format', 'html')

        if not data:
            print(json.dumps({
                "error": "No data provided",
                "success": False
            }))
            sys.exit(1)

        # Create visualization
        result = create_visualization(data, visualization_type, output_format)

        # Print result as JSON
        print(json.dumps(result, indent=2))

    except Exception as e:
        error_result = {
            "error": f"Visualization failed: {str(e)}",
            "success": False
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
