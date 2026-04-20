from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import kagglehub
import os

MODEL_NAME = "distilbert-base-uncased"
LABELS = {"negative": 0, "neutral": 1, "positive": 2}
SAVE_DIR = "saved_model"


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def train():
    path = kagglehub.dataset_download("sbhatti/financial-sentiment-analysis")
    data = pd.read_csv(path + "/data.csv").dropna()
    data.columns = data.columns.str.strip()

    texts = data["Sentence"].tolist()
    labels = [LABELS[s.strip().lower()] for s in data["Sentiment"].tolist()]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    dataset = SentimentDataset(texts, labels, tokenizer)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()

    for epoch in range(3):
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            total_loss += outputs.loss.item()
        print(f"Epoch {epoch+1} — loss: {total_loss/len(loader):.4f}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Model saved to {SAVE_DIR}/")


if __name__ == "__main__":
    train()
