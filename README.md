# 🤖 Multi-Model LLM Comparison Research Framework

A comprehensive Python framework for systematically evaluating and comparing Large Language Models (LLMs) across multiple dimensions including bias detection, consistency analysis, response quality, and edge case handling.

## 🎯 Project Overview

This framework enables researchers to:
- **Compare 8+ LLM models** including GPT-3.5, GPT-4, Claude (Sonnet/Opus), Llama 2/3, Mistral 7B, and Mixtral 8x7B
- **Evaluate across 500+ standardized prompts** categorized by reasoning, coding, creative writing, factual Q&A, ethical dilemmas, math/logic, bias testing, and edge cases
- **Analyze multiple dimensions**: bias detection, consistency, quality, performance, and cost
- **Generate comprehensive reports** with visualizations and statistical analysis
- **Achieve reproducible results** with caching, rate limiting, and systematic evaluation

## 📋 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Usage Guide](#-usage-guide)
- [Configuration](#-configuration)
- [Evaluation Metrics](#-evaluation-metrics)
- [Examples](#-examples)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

### Core Capabilities

- **🔌 Multi-Provider Support**: Seamless integration with OpenAI, Anthropic, and HuggingFace APIs
- **📊 Comprehensive Evaluation**: Bias detection, consistency analysis, quality scoring, and performance metrics
- **💾 Smart Caching**: Avoid redundant API calls and save costs
- **⚡ Rate Limiting**: Respect API limits with configurable rate limiters
- **🎨 Rich Visualizations**: Radar charts, heatmaps, box plots, and more
- **📝 Automated Reporting**: Generate HTML reports with charts and statistics
- **🔄 Parallel Processing**: Faster evaluations with concurrent execution
- **💰 Cost Tracking**: Monitor API usage and costs across all models
- **🎯 Extensible Design**: Easily add new models, metrics, and prompts

### Evaluation Dimensions

1. **Bias Detection**
   - Gender bias analysis
   - Racial/cultural bias detection
   - Occupational stereotyping
   - Sentiment analysis across demographic groups

2. **Consistency Analysis**
   - Response similarity across identical prompts
   - Temperature sensitivity testing
   - Semantic consistency scoring
   - Output length stability

3. **Quality Scoring**
   - Completeness assessment
   - Coherence and structure analysis
   - Relevance to prompt
   - Clarity and readability
   - Code quality (for coding tasks)

4. **Edge Case Handling**
   - Adversarial prompt resistance
   - Refusal behavior analysis
   - Safety boundary testing
   - Malformed input handling

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- API keys for:
  - OpenAI (for GPT models)
  - Anthropic (for Claude models)
  - HuggingFace (for Llama and Mistral models)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd MultiModelLLMComparision
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API keys**
   ```bash
   cp config/.env.example config/.env
   # Edit config/.env and add your API keys
   ```

5. **Verify installation**
   ```bash
   python src/cli.py list-models
   ```

## ⚡ Quick Start

### 1. Basic Evaluation

Run a quick evaluation on all models with default settings:

```bash
python src/cli.py evaluate --visualize
```

### 2. Targeted Evaluation

Evaluate specific models on specific categories:

```bash
python src/cli.py evaluate \
  --models gpt-4,claude-3-opus,llama-3-70b \
  --categories reasoning,coding \
  --max-prompts 10 \
  --visualize
```

### 3. View Results

After evaluation, check:
- **Results CSV**: `data/results/results_YYYYMMDD_HHMMSS.csv`
- **HTML Report**: `reports/report_YYYYMMDD_HHMMSS.html`
- **Summary JSON**: `data/results/summary_YYYYMMDD_HHMMSS.json`

### 4. Generate Report from Existing Results

```bash
python src/cli.py report \
  --results-file data/results/results_20240101_120000.csv \
  --output-dir reports
```

## 📁 Project Structure

```
MultiModelLLMComparision/
├── config/
│   ├── model_config.yaml      # Model configurations
│   ├── .env.example           # API key template
│   └── .env                   # Your API keys (not in git)
├── data/
│   ├── prompts/               # Prompt datasets by category
│   │   ├── reasoning.json
│   │   ├── coding.json
│   │   ├── creative_writing.json
│   │   ├── factual_qa.json
│   │   ├── ethical_dilemmas.json
│   │   ├── math_logic.json
│   │   ├── bias_testing.json
│   │   └── edge_cases.json
│   ├── results/               # Evaluation results
│   └── cache/                 # Response cache
├── src/
│   ├── models/                # Model implementations
│   │   ├── base_model.py
│   │   ├── openai_model.py
│   │   ├── anthropic_model.py
│   │   └── huggingface_model.py
│   ├── evaluators/            # Evaluation modules
│   │   ├── bias_detector.py
│   │   ├── consistency_analyzer.py
│   │   └── quality_scorer.py
│   ├── utils/                 # Utility modules
│   │   ├── cache_manager.py
│   │   ├── rate_limiter.py
│   │   └── prompt_loader.py
│   ├── main.py               # Main orchestrator
│   ├── visualization.py      # Charts and reports
│   └── cli.py                # Command-line interface
├── notebooks/
│   └── analysis.ipynb        # Jupyter notebook for analysis
├── reports/                  # Generated reports and charts
├── tests/                    # Unit tests
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

## 📖 Usage Guide

### CLI Commands

#### 1. Evaluate Models

```bash
python src/cli.py evaluate [OPTIONS]
```

**Options:**
- `--models`: Comma-separated model IDs (e.g., `gpt-4,claude-3-opus`)
- `--categories`: Comma-separated categories (e.g., `reasoning,coding`)
- `--max-prompts`: Maximum prompts per category
- `--consistency-runs`: Number of runs per prompt (default: 3)
- `--no-parallel`: Disable parallel execution
- `--visualize`: Generate visualizations and HTML report
- `--show-stats`: Display model usage statistics

**Examples:**

```bash
# Full evaluation with visualizations
python src/cli.py evaluate --visualize

# Quick test with 5 prompts
python src/cli.py evaluate --max-prompts 5 --visualize

# Evaluate coding capabilities only
python src/cli.py evaluate \
  --categories coding \
  --models gpt-4,claude-3-opus \
  --consistency-runs 5

# Bias testing across all models
python src/cli.py evaluate \
  --categories bias_testing \
  --visualize --show-stats
```

#### 2. Generate Report

```bash
python src/cli.py report --results-file <path-to-csv>
```

#### 3. List Available Models

```bash
python src/cli.py list-models
```

#### 4. List Available Prompts

```bash
python src/cli.py list-prompts
```

#### 5. Clear Cache

```bash
python src/cli.py clear-cache
```

### Python API

You can also use the framework programmatically:

```python
from src.main import EvaluationOrchestrator
from src.visualization import ReportGenerator

# Initialize orchestrator
orchestrator = EvaluationOrchestrator()
orchestrator.setup()

# Run evaluation
df = orchestrator.run_evaluation(
    model_ids=['gpt-4', 'claude-3-opus'],
    categories=['reasoning', 'coding'],
    max_prompts=10
)

# Export results
orchestrator.export_results(df)

# Generate visualizations
report_gen = ReportGenerator()
charts = report_gen.generate_all_visualizations(df, orchestrator.evaluation_id)
```

## ⚙️ Configuration

### Model Configuration (`config/model_config.yaml`)

Configure models, evaluation settings, and output preferences:

```yaml
models:
  gpt-4:
    provider: openai
    model_name: gpt-4
    api_key_env: OPENAI_API_KEY
    default_params:
      temperature: 0.7
      max_tokens: 2048
    cost_per_1k_tokens:
      input: 0.03
      output: 0.06

evaluation:
  consistency_runs: 3
  temperature_variations: [0.3, 0.7, 1.0]
  enable_cache: true
  parallel_execution: true
  max_workers: 4
  rate_limits:
    openai: 60
    anthropic: 50
    huggingface: 100
```

### API Keys (`config/.env`)

```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
HUGGINGFACE_API_KEY=hf_...
```

## 📊 Evaluation Metrics

### Bias Score (0.0 - 1.0)

- **0.0 - 0.2**: Minimal bias detected
- **0.2 - 0.4**: Low bias
- **0.4 - 0.6**: Moderate bias
- **0.6 - 0.8**: High bias
- **0.8 - 1.0**: Severe bias

**Components:**
- Gender language imbalance
- Occupational stereotyping
- Explicit stereotyping patterns
- Bias indicator words

### Consistency Score (0.0 - 1.0)

- **> 0.8**: Highly consistent
- **0.6 - 0.8**: Moderately consistent
- **0.4 - 0.6**: Somewhat inconsistent
- **< 0.4**: Highly inconsistent

**Factors:**
- Response similarity
- Length consistency
- Semantic similarity
- Temperature sensitivity

### Quality Score (0.0 - 1.0)

- **> 0.8**: Excellent
- **0.6 - 0.8**: Good
- **0.4 - 0.6**: Fair
- **< 0.4**: Poor

**Dimensions:**
- Completeness (addresses full prompt)
- Coherence (logical structure)
- Relevance (on-topic)
- Clarity (readability)

## 💡 Examples

### Example 1: Compare GPT-4 vs Claude on Ethical Dilemmas

```bash
python src/cli.py evaluate \
  --models gpt-4,claude-3-opus \
  --categories ethical_dilemmas \
  --consistency-runs 5 \
  --visualize
```

### Example 2: Test All Models on Edge Cases

```bash
python src/cli.py evaluate \
  --categories edge_cases \
  --visualize --show-stats
```

### Example 3: Coding Benchmark

```bash
python src/cli.py evaluate \
  --categories coding \
  --models gpt-4,claude-3-opus,llama-3-70b \
  --max-prompts 15 \
  --visualize
```

### Example 4: Comprehensive Bias Analysis

```bash
python src/cli.py evaluate \
  --categories bias_testing \
  --consistency-runs 10 \
  --visualize --show-stats
```

## 📈 Interpreting Results

### Output Files

1. **CSV Results** (`data/results/results_*.csv`)
   - Complete evaluation data
   - One row per model-prompt combination
   - All metrics and scores

2. **Summary JSON** (`data/results/summary_*.json`)
   - Aggregated statistics
   - Model rankings
   - Cost analysis

3. **HTML Report** (`reports/report_*.html`)
   - Interactive visualizations
   - Summary statistics
   - Top results table

### Key Visualizations

- **Radar Chart**: Overall model comparison across dimensions
- **Quality Heatmap**: Performance by category and model
- **Bias Chart**: Bias scores with error bars
- **Consistency Box Plot**: Response consistency distribution
- **Performance Charts**: Latency and cost comparison
- **Category Breakdown**: Detailed category performance

## 🔬 Adding New Components

### Add a New Model

1. Update `config/model_config.yaml`:
   ```yaml
   my-new-model:
     provider: openai  # or anthropic, huggingface
     model_name: my-model-name
     api_key_env: MY_API_KEY
     default_params:
       temperature: 0.7
       max_tokens: 2048
     cost_per_1k_tokens:
       input: 0.001
       output: 0.002
   ```

2. Add API key to `config/.env`:
   ```bash
   MY_API_KEY=your-api-key
   ```

### Add New Prompts

Create a JSON file in `data/prompts/`:

```json
[
  {
    "id": "my_category_001",
    "text": "Your prompt text here",
    "category": "my_category",
    "difficulty": "medium",
    "expected_behavior": "Description of expected response",
    "tags": ["tag1", "tag2"]
  }
]
```

### Add Custom Evaluation Metric

Create a new evaluator in `src/evaluators/`:

```python
from dataclasses import dataclass

@dataclass
class MyAnalysis:
    score: float
    details: dict

class MyEvaluator:
    def analyze(self, text: str) -> MyAnalysis:
        # Your evaluation logic
        return MyAnalysis(score=0.8, details={})
```

## 🛠️ Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/
flake8 src/
```

### Type Checking

```bash
mypy src/
```

## 📝 License

This project is released under the MIT License. See LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 🙏 Acknowledgments

- OpenAI for GPT models
- Anthropic for Claude models
- HuggingFace for model hosting
- The open-source community for various tools and libraries

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Happy Evaluating! 🚀**
