#!/usr/bin/env node
/**
 * NLP MCP Server
 *
 * Model Context Protocol server for NLP processing with time series analysis
 * and audio processing capabilities.
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListResourcesRequestSchema,
  ListToolsRequestSchema,
  ReadResourceRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';

// Import tools
import { registerTextAnalysisTools } from './tools/textAnalysis.js';
import { registerTimeSeriesTools } from './tools/timeSeries.js';
import { registerAudioProcessingTools } from './tools/audioProcessing.js';
import { registerFeedbackTools } from './tools/feedback.js';

// Server info
const SERVER_NAME = 'nlp-mcp-server';
const SERVER_VERSION = '2.0.0';

async function main() {
  // Create server instance
  const server = new Server(
    {
      name: SERVER_NAME,
      version: SERVER_VERSION,
    },
    {
      capabilities: {
        tools: {},
        resources: {},
      },
    }
  );

  // Register all tools
  registerTextAnalysisTools(server);
  registerTimeSeriesTools(server);
  registerAudioProcessingTools(server);
  registerFeedbackTools(server);

  // Handle list_tools request
  server.setRequestHandler(ListToolsRequestSchema, async () => {
    return {
      tools: [
        // Text Analysis Tools
        {
          name: 'analyze_text',
          description: 'Analyze text for emotions, sentiment, behavioral patterns, and risk factors',
          inputSchema: {
            type: 'object',
            properties: {
              text: {
                type: 'string',
                description: 'Text to analyze'
              },
              analysis_types: {
                type: 'array',
                items: { type: 'string' },
                description: 'Types of analysis to perform',
                default: ['all']
              }
            },
            required: ['text']
          }
        },
        {
          name: 'analyze_speakers',
          description: 'Analyze multiple speakers in conversation',
          inputSchema: {
            type: 'object',
            properties: {
              texts: {
                type: 'array',
                items: { type: 'string' },
                description: 'Array of speaker texts with metadata'
              },
              speaker_count: {
                type: 'number',
                description: 'Expected number of speakers',
                default: 2
              }
            },
            required: ['texts']
          }
        },

        // Time Series Tools
        {
          name: 'detect_time_series',
          description: 'Detect time series patterns in data',
          inputSchema: {
            type: 'object',
            properties: {
              data: {
                type: 'array',
                items: { type: 'number' },
                description: 'Time series data points'
              },
              timestamps: {
                type: 'array',
                items: { type: 'string' },
                description: 'Optional timestamps for data points'
              }
            },
            required: ['data']
          }
        },
        {
          name: 'analyze_trends',
          description: 'Analyze trends in time series data',
          inputSchema: {
            type: 'object',
            properties: {
              data: {
                type: 'array',
                items: { type: 'number' },
                description: 'Time series data'
              },
              analysis_type: {
                type: 'string',
                enum: ['trend', 'seasonality', 'anomalies', 'forecast'],
                description: 'Type of trend analysis'
              }
            },
            required: ['data']
          }
        },

        // Audio Processing Tools
        {
          name: 'process_audio',
          description: 'Process audio file with transcription and analysis',
          inputSchema: {
            type: 'object',
            properties: {
              audio_path: {
                type: 'string',
                description: 'Path to audio file'
              },
              options: {
                type: 'object',
                description: 'Processing options',
                properties: {
                  enable_transcription: { type: 'boolean', default: true },
                  enable_speaker_diarization: { type: 'boolean', default: true },
                  enable_emotion_detection: { type: 'boolean', default: true },
                  enable_conversation_analysis: { type: 'boolean', default: true }
                }
              }
            },
            required: ['audio_path']
          }
        },
        {
          name: 'transcribe_audio',
          description: 'Transcribe audio to text',
          inputSchema: {
            type: 'object',
            properties: {
              audio_path: {
                type: 'string',
                description: 'Path to audio file'
              },
              language: {
                type: 'string',
                description: 'Language code',
                default: 'en'
              }
            },
            required: ['audio_path']
          }
        },

        // Feedback Tools
        {
          name: 'generate_feedback',
          description: 'Generate feedback based on analysis results',
          inputSchema: {
            type: 'object',
            properties: {
              analysis_results: {
                type: 'object',
                description: 'Results from text, audio, or time series analysis'
              },
              feedback_type: {
                type: 'string',
                enum: ['performance', 'communication', 'trend', 'general'],
                description: 'Type of feedback to generate'
              },
              context: {
                type: 'string',
                description: 'Additional context for feedback'
              }
            },
            required: ['analysis_results']
          }
        },
        {
          name: 'create_visualization',
          description: 'Create visualization for analysis results',
          inputSchema: {
            type: 'object',
            properties: {
              data: {
                type: 'object',
                description: 'Data to visualize'
              },
              visualization_type: {
                type: 'string',
                enum: ['time_series', 'sentiment', 'emotion', 'speakers', 'trends'],
                description: 'Type of visualization'
              },
              output_format: {
                type: 'string',
                enum: ['html', 'json', 'base64'],
                default: 'html'
              }
            },
            required: ['data', 'visualization_type']
          }
        }
      ]
    };
  });

  // Handle call_tool request
  server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name, arguments: args } = request.params;

    try {
      switch (name) {
        // Text Analysis
        case 'analyze_text':
          return await handleAnalyzeText(args);
        case 'analyze_speakers':
          return await handleAnalyzeSpeakers(args);

        // Time Series
        case 'detect_time_series':
          return await handleDetectTimeSeries(args);
        case 'analyze_trends':
          return await handleAnalyzeTrends(args);

        // Audio Processing
        case 'process_audio':
          return await handleProcessAudio(args);
        case 'transcribe_audio':
          return await handleTranscribeAudio(args);

        // Feedback
        case 'generate_feedback':
          return await handleGenerateFeedback(args);
        case 'create_visualization':
          return await handleCreateVisualization(args);

        default:
          throw new Error(`Unknown tool: ${name}`);
      }
    } catch (error) {
      return {
        content: [
          {
            type: 'text',
            text: `Error: ${error instanceof Error ? error.message : String(error)}`
          }
        ],
        isError: true
      };
    }
  });

  // Handle list_resources request
  server.setRequestHandler(ListResourcesRequestSchema, async () => {
    return {
      resources: []
    };
  });

  // Handle read_resource request
  server.setRequestHandler(ReadResourceRequestSchema, async (request) => {
    return {
      contents: []
    };
  });

  // Connect using stdio transport
  const transport = new StdioServerTransport();
  await server.connect(transport);

  console.error('NLP MCP Server running on stdio');
}

// Tool handlers
async function handleAnalyzeText(args: any) {
  const { text, analysis_types } = args;

  // This will call the Python NLP module
  const result = await callPythonScript('text_analyzer.py', {
    text,
    analysis_types: analysis_types || ['all']
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleAnalyzeSpeakers(args: any) {
  const { texts, speaker_count } = args;

  const result = await callPythonScript('speaker_analyzer.py', {
    texts,
    speaker_count: speaker_count || 2
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleDetectTimeSeries(args: any) {
  const { data, timestamps } = args;

  const result = await callPythonScript('time_series_detector.py', {
    data,
    timestamps: timestamps || []
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleAnalyzeTrends(args: any) {
  const { data, analysis_type } = args;

  const result = await callPythonScript('trend_analyzer.py', {
    data,
    analysis_type
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleProcessAudio(args: any) {
  const { audio_path, options } = args;

  const result = await callPythonScript('audio_processor.py', {
    audio_path,
    options: options || {}
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleTranscribeAudio(args: any) {
  const { audio_path, language } = args;

  const result = await callPythonScript('audio_transcriber.py', {
    audio_path,
    language: language || 'en'
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleGenerateFeedback(args: any) {
  const { analysis_results, feedback_type, context } = args;

  const result = await callPythonScript('feedback_generator.py', {
    analysis_results,
    feedback_type,
    context: context || ''
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

async function handleCreateVisualization(args: any) {
  const { data, visualization_type, output_format } = args;

  const result = await callPythonScript('visualization_generator.py', {
    data,
    visualization_type,
    output_format: output_format || 'html'
  });

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2)
      }
    ]
  };
}

// Helper function to call Python scripts
async function callPythonScript(scriptName: string, params: any): Promise<any> {
  return new Promise((resolve, reject) => {
    const { PythonShell } = require('python-shell');

    const scriptPath = `${process.cwd()}/python_scripts/${scriptName}`;

    PythonShell.run(
      scriptPath,
      {
        pythonPath: 'python3',
        args: [JSON.stringify(params)]
      },
      (err: any, results: string[]) => {
        if (err) {
          reject(err);
        } else {
          try {
            const result = JSON.parse(results[0]);
            resolve(result);
          } catch (e) {
            reject(e);
          }
        }
      }
    );
  });
}

// Run the server
main().catch((error) => {
  console.error('Fatal error:', error);
  process.exit(1);
});
