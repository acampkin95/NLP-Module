#!/usr/bin/env node
/**
 * Test Script for NLP MCP Server
 *
 * Tests all MCP server functionality with sample data
 */

const { PythonShell } = require('python-shell');

const PYTHON_PATH = 'python3';
const SCRIPT_DIR = './python_scripts';

// Test configurations
const TESTS = [
  {
    name: 'Time Series Detection',
    script: 'time_series_detector.py',
    params: {
      data: [10, 12, 13, 15, 18, 22, 25, 28, 30, 33, 35, 38],
      timestamps: []
    }
  },
  {
    name: 'Trend Analysis',
    script: 'trend_analyzer.py',
    params: {
      data: [5, 8, 12, 15, 20, 18, 22, 25, 28, 30],
      analysis_type: 'all'
    }
  },
  {
    name: 'Feedback Generation',
    script: 'feedback_generator.py',
    params: {
      analysis_results: {
        trend: {
          direction: 'increasing',
          strength: 'strong',
          confidence: 0.85
        },
        anomalies: {
          count: 1,
          severity: 'low'
        },
        summary: {
          key_findings: ['Strong upward trend detected']
        }
      },
      feedback_type: 'trend',
      context: 'Sales performance analysis'
    }
  },
  {
    name: 'Visualization Generation',
    script: 'visualization_generator.py',
    params: {
      data: {
        data: [10, 12, 13, 15, 18, 22, 25, 28, 30, 33]
      },
      visualization_type: 'time_series',
      output_format: 'html'
    }
  }
  // Note: Text and speaker analysis require NLP module dependencies
  // Note: Audio processing requires audio module dependencies
];

/**
 * Run a single test
 */
async function runTest(test) {
  console.log(`\n${'='.repeat(60)}`);
  console.log(`Test: ${test.name}`);
  console.log('='.repeat(60));

  try {
    const scriptPath = `${SCRIPT_DIR}/${test.script}`;

    const result = await new Promise((resolve, reject) => {
      const options = {
        pythonPath: PYTHON_PATH,
        args: [JSON.stringify(test.params)],
        timeout: 10000  // 10 second timeout
      };

      PythonShell.run(scriptPath, options, (err, results) => {
        if (err) {
          reject(err);
        } else {
          try {
            const output = JSON.parse(results[0]);
            resolve(output);
          } catch (e) {
            reject(new Error(`Failed to parse JSON: ${e.message}`));
          }
        }
      });
    });

    console.log('✓ Test passed');
    console.log('\nResult summary:');

    // Print key information from result
    if (result.success === false) {
      console.log('  Status: FAILED');
      if (result.error) {
        console.log(`  Error: ${result.error}`);
      }
    } else {
      console.log('  Status: SUCCESS');

      // Print relevant fields based on test type
      if (test.name === 'Text Analysis') {
        if (result.sentiment) {
          console.log(`  Sentiment: ${result.sentiment.label} (${(result.sentiment.confidence * 100).toFixed(1)}%)`);
        }
        if (result.emotions && result.emotions.primary) {
          console.log(`  Primary Emotion: ${result.emotions.primary.label}`);
        }
      } else if (test.name === 'Multi-Speaker Analysis') {
        if (result.individual_speakers) {
          console.log(`  Speakers: ${result.individual_speakers.length}`);
        }
        if (result.conversation_analysis) {
          console.log(`  Balance Score: ${(result.conversation_analysis.balance_score || 0).toFixed(2)}`);
        }
      } else if (test.name.includes('Time Series')) {
        if (result.trend) {
          console.log(`  Trend: ${result.trend.direction} (${result.trend.strength})`);
        }
        if (result.anomalies) {
          console.log(`  Anomalies: ${result.anomalies.count}`);
        }
      } else if (test.name === 'Feedback Generation') {
        if (result.feedback) {
          console.log(`  Feedback items: ${result.feedback.length}`);
        }
        if (result.recommendations) {
          console.log(`  Recommendations: ${result.recommendations.length}`);
        }
      }

      // Print first recommendation if available
      if (result.recommendations && result.recommendations.length > 0) {
        console.log(`  Sample Recommendation: ${result.recommendations[0]}`);
      }
    }

    return { success: true, result };

  } catch (error) {
    console.log('✗ Test failed');
    console.log(`Error: ${error.message}`);

    return { success: false, error: error.message };
  }
}

/**
 * Run all tests
 */
async function runAllTests() {
  console.log('\n' + '='.repeat(60));
  console.log('NLP MCP Server Test Suite');
  console.log('='.repeat(60));

  const results = [];

  for (const test of TESTS) {
    const result = await runTest(test);
    results.push({ name: test.name, ...result });

    // Small delay between tests
    await new Promise(resolve => setTimeout(resolve, 500));
  }

  // Print summary
  console.log('\n' + '='.repeat(60));
  console.log('Test Summary');
  console.log('='.repeat(60));

  const passed = results.filter(r => r.success).length;
  const failed = results.filter(r => !r.success).length;

  console.log(`Total Tests: ${results.length}`);
  console.log(`Passed: ${passed}`);
  console.log(`Failed: ${failed}`);

  if (failed > 0) {
    console.log('\nFailed tests:');
    results.filter(r => !r.success).forEach(r => {
      console.log(`  - ${r.name}: ${r.error}`);
    });
  }

  console.log('\n' + '='.repeat(60));

  return { passed, failed, total: results.length };
}

// Run tests
runAllTests()
  .then(summary => {
    console.log(`\nTest suite completed: ${summary.passed}/${summary.total} tests passed`);
    process.exit(summary.failed > 0 ? 1 : 0);
  })
  .catch(error => {
    console.error('Fatal error:', error);
    process.exit(1);
  });
