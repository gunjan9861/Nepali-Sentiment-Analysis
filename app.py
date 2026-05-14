from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import torch, joblib, os, numpy as np
from data_loader import clean_nepali_text
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Nepali Sentiment Analysis")
svm_pipeline = None; xlmr_model = None; xlmr_tokenizer = None; device = None
IDX_TO_LABEL = {0:"negative", 1:"neutral", 2:"positive"}

def load_models():
    global svm_pipeline, xlmr_model, xlmr_tokenizer, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.exists("svm_pipeline.joblib"):
        svm_pipeline = joblib.load("svm_pipeline.joblib")
        print("✅ SVM loaded")
    if os.path.exists("xlmr_checkpoint"):
        xlmr_tokenizer = AutoTokenizer.from_pretrained("xlmr_checkpoint")
        xlmr_model = AutoModelForSequenceClassification.from_pretrained("xlmr_checkpoint")
        xlmr_model.to(device); xlmr_model.eval()
        print("✅ XLM-RoBERTa loaded")

def predict_svm(text):
    cleaned = clean_nepali_text(text)
    pred = svm_pipeline.predict([cleaned])[0]
    dec = svm_pipeline.decision_function([cleaned])[0]
    exp = np.exp(dec - np.max(dec))
    prob = exp / exp.sum()
    return IDX_TO_LABEL[pred], float(prob[pred])

def predict_xlmr(text):
    if xlmr_model is None: return "neutral", 0.5
    cleaned = clean_nepali_text(text)
    if not cleaned: return "neutral", 0.5
    inputs = xlmr_tokenizer(cleaned, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
    inputs = {k:v.to(device) for k,v in inputs.items()}
    with torch.no_grad():
        probs = torch.softmax(xlmr_model(**inputs).logits, dim=1).cpu().numpy()[0]
    pred = int(probs.argmax())
    return IDX_TO_LABEL[pred], float(probs[pred])

@app.on_event("startup")
async def startup(): load_models()

@app.get("/", response_class=HTMLResponse)
async def home():
    html = """<!DOCTYPE html><html><head><title>Nepali Sentiment Analyzer</title>
    <style>body{font-family:Arial;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);padding:20px;}
    .container{max-width:800px;margin:auto;background:white;border-radius:20px;padding:30px;}
    textarea{width:100%;padding:10px;}button{background:#764ba2;color:white;border:none;padding:12px 30px;border-radius:25px;margin-top:15px;}
    .positive{color:green;}.neutral{color:orange;}.negative{color:red;}.model-box{margin:20px 0;padding:15px;background:#f8f9fa;border-radius:10px;}
    </style></head><body><div class="container"><h1>🇳🇵 Nepali Sentiment Analyzer (3 classes)</h1>
    <form method="post" action="/predict"><textarea name="text" rows="4" placeholder="Enter Nepali text..."></textarea><br>
    <button type="submit">Analyze Sentiment</button></form></div></body></html>"""
    return HTMLResponse(content=html)

@app.post("/predict", response_class=HTMLResponse)
async def predict(text: str = Form(...)):
    if not text.strip(): return HTMLResponse("<h3>Please enter text.</h3><a href='/'>Back</a>")
    svm_sent, svm_conf = predict_svm(text)
    xlmr_sent, xlmr_conf = predict_xlmr(text)
    consensus = f"✅ Both models agree: {svm_sent.upper()}" if svm_sent == xlmr_sent else f"⚠️ Models disagree! SVM: {svm_sent.upper()}, XLM-R: {xlmr_sent.upper()}"
    html = f"""<!DOCTYPE html><html><head><title>Result</title><style>
    body{{font-family:Arial;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);padding:20px;}}
    .container{{max-width:800px;margin:auto;background:white;border-radius:20px;padding:30px;}}
    .positive{{color:green;}}.neutral{{color:orange;}}.negative{{color:red;}}
    .model-box{{background:#f8f9fa;padding:15px;margin:15px 0;border-radius:10px;}}
    </style></head><body><div class="container"><h2>Analysis Result</h2>
    <p><strong>Text:</strong> {text}</p>
    <div class="model-box"><strong>📐 SVM + TF-IDF:</strong> <span class="{svm_sent}">{svm_sent.upper()}</span> (confidence: {svm_conf:.1%})</div>
    <div class="model-box"><strong>🤖 XLM-RoBERTa:</strong> <span class="{xlmr_sent}">{xlmr_sent.upper()}</span> (confidence: {xlmr_conf:.1%})</div>
    <p><strong>{consensus}</strong></p><a href="/">← Analyze another text</a></div></body></html>"""
    return HTMLResponse(content=html)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
