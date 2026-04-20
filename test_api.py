import requests

URL = "http://127.0.0.1:8000/predict"

samples = [
    "The company reported record profits this quarter.",
    "Stocks plunged after the massive earnings miss.",
    "Revenue remained flat compared to last year.",
    "The firm declared bankruptcy amid rising debt concerns.",
    "Investors are optimistic about the upcoming IPO.",
]

print("\n  FINANCIAL SENTIMENT ANALYZER\n  powered by bert-tiny\n")
print("-" * 55)

for text in samples:
    r = requests.post(URL, json={"text": text})
    result = r.json()
    pred = result["prediction"].upper()
    probs = result["probabilities"]
    print(f"Text : {text}")
    print(f"Pred : {pred}  |  probs: {probs}")
    print("-" * 55)
