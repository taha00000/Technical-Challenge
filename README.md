# COVID-19 LLM Analysis - Auxin Security Technical Challenge

AI/ML Engineer Data Modeling & Inference Challenge

## Overview

This project demonstrates using pre-trained LLMs (OpenAI) to extract insights from COVID-19 data through:
- **Prompt Engineering** for COVID-19 insights extraction
- **Summarization, Anomaly Detection, and Q&A** examples
- **Token Efficiency, Security, and Output Reliability** considerations

## Features

- ✅ Pre-trained LLM integration (OpenAI GPT-3.5-turbo)
- ✅ Prompt engineering for multiple task types
- ✅ Fine-tuning templates
- ✅ Three example types: Summarization, Anomaly Detection, Q&A
- ✅ Token efficiency optimizations
- ✅ Security features (input sanitization, output validation)
- ✅ Output reliability (error handling, validation)

## Project Structure

```
ai_ml_challenge/
├── covid19_llm_analysis.ipynb  # Main notebook (Google Colab compatible)
├── requirements.txt             # Python dependencies
├── src/                        # LLM interface and prompt engineering
│   ├── llm_interface.py
│   └── prompt_engineering.py
└── utils/                      # Data loading utilities
    └── data_loader.py
```

## Quick Start

### Option 1: Google Colab (Recommended)

1. Upload `covid19_llm_analysis.ipynb` to Google Colab
2. Run all cells - the notebook will:
   - Install dependencies automatically
   - Download data from GitHub automatically
   - Define all modules inline (no local files needed)

3. Set your OpenAI API key in Cell 9:
   ```python
   import os
   os.environ["OPENAI_API_KEY"] = "your-key-here"
   ```

### Option 2: Local Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set OpenAI API key:**
   ```bash
   # Windows
   set OPENAI_API_KEY=your-key-here
   
   # Linux/Mac
   export OPENAI_API_KEY="your-key-here"
   ```

3. **Place COVID-19 data:**
   - Download from: https://github.com/Auxin-io/covid-19-data
   - Place at: `../data/public/data/owid-covid-data.csv`
   - Or update the path in Cell 5

4. **Run Jupyter Notebook:**
   ```bash
   jupyter notebook covid19_llm_analysis.ipynb
   ```

## Data Source

The notebook uses COVID-19 data from:
- **GitHub**: https://github.com/Auxin-io/covid-19-data
- **Data URL**: https://raw.githubusercontent.com/Auxin-io/covid-19-data/master/public/data/owid-covid-data.csv

The notebook automatically downloads data when using the GitHub URL (Google Colab).

## Examples

### 1. Summarization
Generates comprehensive summaries of COVID-19 data with key insights and trends.

### 2. Anomaly Detection
Uses statistical methods (Z-score) to detect anomalies, then analyzes them with LLM.

### 3. Question & Answer
Interactive Q&A system for COVID-19 data queries.

## Token Efficiency

The implementation includes:
- Token estimation and monitoring
- Context window limiting
- Response caching
- Intelligent data truncation
- Summary statistics instead of raw data

## Security Features

- API key validation
- Input sanitization
- Prompt injection prevention
- Output validation and sanitization
- Secure prompt constraints

## Output Reliability

- Response completeness checks
- Error handling for API failures
- Structured response format
- Data quality validation

## Requirements

- Python 3.8+
- OpenAI API key (for LLM examples)
- pandas, numpy, openai

See `requirements.txt` for full list.

## License

Technical Challenge Submission - Auxin Security

## Author

Technical Challenge - AI/ML Engineer Position

