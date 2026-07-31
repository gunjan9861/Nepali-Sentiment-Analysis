"""
app.py - FastAPI web app for Nepali sentiment analysis (3 classes)
"""

import os

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from data_loader import clean_nepali_text

app = FastAPI(title="Nepali Sentiment Analysis")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

svm_pipeline = None
xlmr_model = None
xlmr_tokenizer = None
device = None
IDX_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def load_models():
    """Load the SVM unconditionally; only import torch/transformers (heavy deps)
    if an xlmr_checkpoint is actually present, so the app also runs fine on a
    machine that only has the SVM baseline installed."""
    global svm_pipeline, xlmr_model, xlmr_tokenizer, device

    if os.path.exists("svm_pipeline.joblib"):
        svm_pipeline = joblib.load("svm_pipeline.joblib")
        print("SVM loaded")
    else:
        print("svm_pipeline.joblib not found — SVM predictions will be unavailable")

    if os.path.exists("xlmr_checkpoint"):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            xlmr_tokenizer = AutoTokenizer.from_pretrained("xlmr_checkpoint")
            xlmr_model = AutoModelForSequenceClassification.from_pretrained("xlmr_checkpoint")
            xlmr_model.to(device)
            xlmr_model.eval()
            print("XLM-RoBERTa loaded")
        except Exception as e:  # missing torch/transformers, bad checkpoint, etc.
            print(f"Could not load XLM-RoBERTa ({e}); XLM-R predictions will be unavailable")
    else:
        print("xlmr_checkpoint/ not found — XLM-R predictions will be unavailable")


def predict_svm(text: str):
    if svm_pipeline is None:
        return None
    cleaned = clean_nepali_text(text)
    pred = svm_pipeline.predict([cleaned])[0]
    decisions = svm_pipeline.decision_function([cleaned])[0]
    exp = np.exp(decisions - np.max(decisions))
    probs = exp / exp.sum()
    return {"label": IDX_TO_LABEL[pred], "confidence": float(probs[pred])}


def predict_xlmr(text: str):
    if xlmr_model is None:
        return None
    import torch  # only reached when xlmr_model was successfully loaded

    cleaned = clean_nepali_text(text)
    if not cleaned:
        return {"label": "neutral", "confidence": 0.5}
    inputs = xlmr_tokenizer(
        cleaned, max_length=128, padding="max_length", truncation=True, return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = xlmr_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    pred = int(probs.argmax())
    return {"label": IDX_TO_LABEL[pred], "confidence": float(probs[pred])}


@app.on_event("startup")
async def startup():
    load_models()


class PredictRequest(BaseModel):
    text: str


@app.get("/")
async def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/status")
async def status():
    return {"svm_ready": svm_pipeline is not None, "xlmr_ready": xlmr_model is not None}


@app.post("/api/predict")
async def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        return JSONResponse({"error": "empty_text"}, status_code=400)

    svm_result = predict_svm(text)
    xlmr_result = predict_xlmr(text)

    agree = (
        svm_result is not None
        and xlmr_result is not None
        and svm_result["label"] == xlmr_result["label"]
    )

    return {
        "text": text,
        "svm": svm_result,
        "xlmr": xlmr_result,
        "agree": agree,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000)
