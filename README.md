# 🎭 EmoText: Emotion Detection from Text

A production-ready emotion classification system that analyzes text and detects emotions using state-of-the-art machine learning models. Built with FastAPI backend and Streamlit frontend, featuring LIME-inspired explainability.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)

---

## 📋 Overview

**EmoText** classifies English text into **6 fine-grained emotions**:
- 😢 Sadness
- 😊 Joy  
- ❤️ Love
- 😠 Anger
- 😨 Fear
- 😲 Surprise

### ✨ Key Features

- **🎯 Multiple Models**: Compare Baseline (TF-IDF), BiLSTM, and DistilBERT
- **⚡ Fast Inference**: Sub-50ms response time for real-time applications
- **🔍 Explainability**: Word-level importance highlighting using LIME-inspired approach
- **🌐 REST API**: Clean OpenAPI documentation with FastAPI
- **💻 Interactive UI**: Beautiful Streamlit interface with sample texts
- **📊 High Accuracy**: 93% test accuracy with DistilBERT model

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/l242585-ai/Emotion_Detector.git
cd Emotion_Detector

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

**Step 1: Start Backend Server**
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
✅ Backend running at: `http://localhost:8000`  
📚 API Docs: `http://localhost:8000/docs`

**Step 2: Launch Frontend** (in new terminal)
```bash
cd frontend
streamlit run app.py
```
✅ Web App: `http://localhost:8501`

---

## 📊 Model Performance

| Model | Architecture | Test Accuracy | Macro-F1 | Parameters | Inference |
|-------|-------------|---------------|----------|------------|-----------|
| Baseline | TF-IDF + LogReg | 89.6% | 86.0% | 30K | <5ms |
| BiLSTM | Bidirectional LSTM | 91.1% | 87.3% | 1.5M | ~15ms |
| **DistilBERT** | Fine-tuned Transformer | **93.0%** | **88.0%** | 67M | ~50ms |

### Dataset
- **Source**: [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (Hugging Face)
- **Total Samples**: 19,529 (after cleaning)
- **Split**: 80% train (16,000) | 10% validation (2,000) | 10% test (2,000)
- **Class Distribution**: Imbalanced dataset with Joy (33.6%) and Sadness (29.2%) as majority classes

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────┐
│                 User Browser                      │
└───────────────────┬──────────────────────────────┘
                    │ HTTP Requests
                    ▼
┌──────────────────────────────────────────────────┐
│          FRONTEND TIER (Port 8501)               │
│                 Streamlit UI                      │
│  • Text Input  • Model Selection  • Results      │
└───────────────────┬──────────────────────────────┘
                    │ REST API Calls
                    ▼
┌──────────────────────────────────────────────────┐
│          BACKEND TIER (Port 8000)                │
│               FastAPI Server                      │
│  • /predict  • /predict/explain  • /models       │
└───────────────────┬──────────────────────────────┘
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
┌─────────────────┐   ┌─────────────────┐
│ Model Service   │   │   Explainer     │
│ • Load models   │   │ • LIME-inspired │
│ • Inference     │   │ • Word scores   │
└────────┬────────┘   └────────┬────────┘
         │                     │
         └──────────┬──────────┘
                    ▼
         ┌────────────────────┐
         │   Trained Models   │
         │ • best_baseline.pkl│
         │ • best_bilstm.pth  │
         │ • best_model.pth   │
         └────────────────────┘
```

---

## 📁 Project Structure

```
Emotion_Detector/
├── backend/
│   ├── app.py              # FastAPI server with endpoints
│   ├── model_service.py    # Model loading & inference
│   └── explainer.py        # LIME-inspired explainability
├── frontend/
│   ├── app.py              # Main Streamlit application
│   └── hero_section.py     # Landing page component
├── models/
│   ├── best_baseline.pkl   # TF-IDF + Logistic Regression (0.41 MB)
│   ├── best_bilstm.pth     # Bidirectional LSTM (16.95 MB)
│   └── best_model.pth      # Fine-tuned DistilBERT (16.95 MB)
├── src/                    # Training scripts for each model
│   ├── train_baseline.py
│   ├── train_deep.py
│   ├── train_distilbert.py
│   └── evaluate_all.py
├── scripts/                # Data processing pipeline
│   └── data_processing/
├── data/
│   ├── raw/                # Original dair-ai/emotion dataset
│   └── processed/          # Cleaned & preprocessed data
├── notebooks/              # Jupyter notebooks for experiments
├── metrics/                # Evaluation results & confusion matrices
├── figures/                # Visualizations & plots
├── docs/                   # Complete project documentation
│   ├── ARCHITECTURE.md
│   ├── VIVA_PREP.md
│   └── Reports/            # Deliverable PDFs
└── requirements.txt        # Python dependencies
```

---

## 🔌 API Usage

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Welcome message with available models |
| `GET` | `/health` | Backend health check |
| `GET` | `/models` | List all models with load status |
| `POST` | `/predict` | Get emotion prediction |
| `POST` | `/predict/explain` | Prediction + word-level importance |

### Example: Simple Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I feel absolutely wonderful today!",
    "model": "distilbert"
  }'
```

**Response:**
```json
{
  "emotion": "joy",
  "emotion_id": 1,
  "emoji": "😊",
  "confidence": 0.973,
  "probabilities": {
    "sadness": 0.004,
    "joy": 0.973,
    "love": 0.014,
    "anger": 0.003,
    "fear": 0.003,
    "surprise": 0.003
  },
  "model": "distilbert",
  "latency_ms": 48.3
}
```

### Example: Prediction with Explanation

```bash
curl -X POST "http://localhost:8000/predict/explain" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I am terrified of what might happen",
    "model": "distilbert"
  }'
```

Returns prediction + word importance scores with color categories.

---

## 🔍 Explainability Feature

The system implements a **LIME-inspired leave-one-out perturbation** approach:

1. **Baseline Prediction**: Get confidence for original text
2. **Word Removal**: For each word, remove it and re-predict
3. **Importance Score**: Calculate confidence drop (or rise)
4. **Visualization**: Color-code words based on contribution

**Color Scheme:**
- 🟢 **Strong** (opacity 100%): Major positive contributor to predicted emotion
- 🟡 **Moderate** (opacity 73%): Minor positive contributor  
- ⚪ **Neutral**: Minimal impact on prediction
- ⚫ **Contradictory**: Reduces predicted emotion confidence

---

## 🛠️ Development

### Training Models from Scratch

```bash
# Download and preprocess dataset
python scripts/data_processing/01_download_data.py
python scripts/data_processing/02_clean_data.py
python scripts/data_processing/03_eda.py
python scripts/data_processing/04_features.py

# Train models
python src/train_baseline.py     # TF-IDF + Logistic Regression
python src/train_deep.py         # BiLSTM model
python src/train_distilbert.py   # DistilBERT model

# Evaluate all models
python src/evaluate_all.py
python src/error_analysis.py
python src/visualize_results.py
```

### Testing

```bash
# Health check
curl http://localhost:8000/health

# Test prediction endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so excited!", "model": "distilbert"}'
```

---

## 📚 Documentation

Comprehensive documentation available in `docs/`:

- **[Deliverable 1 Report](docs/Reports/AI_phase1.pdf)**: Data collection & EDA
- **[Deliverable 2 Report](docs/Reports/Deliverable_2_Report.pdf)**: Model development & tuning
- **[Deliverable 3 Documentation](docs/Deliverable3.md)**: Complete system documentation
- **[Architecture Guide](docs/ARCHITECTURE.md)**: Technical design details
- **[VIVA Preparation](docs/VIVA_PREP.md)**: Project presentation guide

---

## 👥 Team

**Artificial Intelligence Course Project - BDS 5B**  
**FAST-NUCES Lahore Campus**

| Name | Roll Number | Contribution |
|------|-------------|--------------|
| Anoushay Fatima | 24L-2585 | Backend Development & Explainability |
| Gul-e-Zara | 24L-2592 | Model Training & Evaluation |
| Rumesha Naveed | 24L-2603 | Frontend Development & Documentation |

**Submission Date**: November 20, 2026

---

## 🙏 Acknowledgments

- **Dataset**: [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset from Hugging Face
- **Framework**: [Hugging Face Transformers](https://huggingface.co/transformers/) library
- **Pre-trained Model**: [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased)
- **LIME**: Explainability approach inspired by Ribeiro et al. (2016)

---

## 📄 License

This project is developed as part of an academic assignment for educational purposes at FAST-NUCES.

---

<div align="center">

**Built with ❤️ by Team EmoText**

[📖 Documentation](docs/) • [🐛 Report Issues](../../issues) • [✨ Request Features](../../issues)

</div>
