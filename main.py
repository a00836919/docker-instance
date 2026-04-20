from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

SAVE_DIR = "saved_model"
LABELS = {0: "negative", 1: "neutral", 2: "positive"}

if not os.path.exists(SAVE_DIR):
    print("No saved model found — training now...")
    from train_model import train
    train()

tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
model.eval()

app = FastAPI(title="Financial Sentiment API")


class InputData(BaseModel):
    text: str


@app.post("/predict")
def predict(data: InputData):
    inputs = tokenizer(data.text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0].tolist()
    pred_idx = int(torch.argmax(logits, dim=1))
    return {
        "prediction": LABELS[pred_idx],
        "probabilities": {LABELS[i]: round(p, 4) for i, p in enumerate(probs)},
    }
