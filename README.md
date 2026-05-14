# Nepali Sentiment Analysis (3-class)

This project compares traditional machine learning (SVM + TF‑IDF) with a fine‑tuned multilingual transformer (XLM‑RoBERTa) for sentiment analysis of Nepali text (negative, neutral, positive).

## Dataset

Kaggle: [Nepali Sentiment Analysis](https://www.kaggle.com/datasets/aayamoza/nepali-sentiment-analysis) – 35,789 sentences.

## Requirements

- Python 3.9+
- Install dependencies: `pip install -r requirements.txt`

## Running the code

1. Prepare data splits: `python dataset.py`
2. Train and evaluate models: `python main.py`
3. Launch web app: `python app.py` then open `http://localhost:8000`

## Results

| Model            | Macro F1 |
|------------------|----------|
| SVM + TF‑IDF     | 0.6603   |
| XLM‑RoBERTa      | 0.7079   |

Absolute improvement: **+4.76 percentage points**.

## Repository structure

- `data/` – train/dev/test splits
- `svm_model.py`, `transformer_model.py` – model definitions
- `main.py` – full pipeline
- `app.py` – FastAPI web interface
- `results/` – figures and summary (generated on run)