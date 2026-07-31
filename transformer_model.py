"""
transformer_model.py
--------------------
Fine-tune XLM-RoBERTa for 3-class sentiment.
"""

import os
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, classification_report

MODEL_NAME = "xlm-roberta-base"

class NepaliSentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx], max_length=self.max_length, padding='max_length',
            truncation=True, return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Apple MPS detected")
    else:
        device = torch.device('cpu')
        print("CPU mode (slow)")
    return device

def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            preds = torch.argmax(outputs.logits, dim=1)
            total_loss += outputs.loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_preds), np.array(all_labels), total_loss / len(loader)

def train_transformer(X_train, y_train, X_val, y_val, num_labels=3, epochs=5,
                      batch_size=16, learning_rate=2e-5, max_length=128,
                      save_dir='xlmr_checkpoint', early_stopping_patience=2):
    print("="*60)
    print("Fine-tuning XLM-RoBERTa")
    print("="*60)
    print(f"Epochs: {epochs} | Batch: {batch_size} | LR: {learning_rate}")
    
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
    model.to(device)
    
    train_dataset = NepaliSentimentDataset(X_train, y_train, tokenizer, max_length)
    val_dataset = NepaliSentimentDataset(X_val, y_val, tokenizer, max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    total_steps = len(train_loader) * epochs
    warmup_steps = total_steps // 10
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    
    best_val_f1 = 0.0
    patience_left = early_stopping_patience
    history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
    os.makedirs(save_dir, exist_ok=True)
    
    for epoch in range(1, epochs+1):
        print(f"\nEpoch {epoch}/{epochs}")
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_preds, val_true, val_loss = evaluate_epoch(model, val_loader, device)
        val_f1 = f1_score(val_true, val_preds, average='macro')
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)
        elapsed = time.time() - t0
        print(f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | Val F1: {val_f1:.4f} | Time: {elapsed:.0f}s")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_left = early_stopping_patience
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"New best model saved (F1={best_val_f1:.4f})")
        else:
            patience_left -= 1
            if patience_left == 0:
                print("Early stopping.")
                break
    
    # Load best checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(save_dir)
    model.to(device)
    return model, tokenizer, device, history

def evaluate_transformer(model, tokenizer, device, X_test, y_test, label_names=None, batch_size=16, max_length=128):
    test_dataset = NepaliSentimentDataset(X_test, y_test, tokenizer, max_length)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    y_pred, y_true, _ = evaluate_epoch(model, test_loader, device)
    f1 = f1_score(y_true, y_pred, average='macro')
    report_str = classification_report(y_true, y_pred, target_names=label_names, digits=4)
    print("─"*60)
    print("XLM-RoBERTa Test Results")
    print("─"*60)
    print(report_str)
    print(f"Macro F1-score: {f1:.4f}\n")
    return y_pred, report_str, f1

def predict_single(text, model, tokenizer, device, label_encoder=None, max_length=128):
    model.eval()
    encoding = tokenizer(text, max_length=max_length, padding='max_length', truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = model(encoding['input_ids'].to(device), attention_mask=encoding['attention_mask'].to(device))
    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    if label_encoder is not None:
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
    else:
        pred_label = pred_idx
    return pred_label, confidence