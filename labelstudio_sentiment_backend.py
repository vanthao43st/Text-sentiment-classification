# -*- coding: utf-8 -*-
"""
Label Studio backend cho sentiment (PhoBERT + SGDClassifier).
- Chỉ dự đoán, KHÔNG train tự động.
- conf >= 0.8 -> pre-label (0/1/2)
- conf < 0.8  -> để trống cho annotator gán tay

Chạy:
    python labelstudio_sentiment_backend.py --host 0.0.0.0 --port 9090

Kết nối trong Label Studio:
    Settings -> Model -> Connect Model -> Backend URL: http://<server>:9090
"""

import os
import re
import gc
import joblib
import argparse
from typing import List, Dict

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import Normalizer

from fastapi import FastAPI, Request
from pydantic import BaseModel
import uvicorn

# ===== Giữ NGUYÊN tên biến như notebook train của bạn =====
PHOBERT_PATH = 'vinai/phobert-base'
MODEL_PATH = 'models/sentiment_classifier.pkl'
LABEL_MAP_PATH = "models/label_map.pkl"  # không bắt buộc
MAX_LEN = 128
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LABEL_NAME_MAP = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}  # chỉ để tham khảo

# ===== Cấu hình khớp Label Studio =====
FROM_NAME   = os.getenv("LS_FROM_NAME", "sentiment")       # name của <Choices>
TO_NAME     = os.getenv("LS_TO_NAME", "text")              # name của <Text>
DATA_FIELD  = os.getenv("LS_DATA_FIELD", "comment_text")   # cột dữ liệu trong CSV/task
THRESH_AUTO = float(os.getenv("THRESH_AUTO", "0.80"))      # ngưỡng prelabel

# ===== PhoBERT loader (singleton) =====
_phobert = None
_tokenizer = None
def load_bert_model():
    global _phobert, _tokenizer
    if _phobert is None or _tokenizer is None:
        _phobert = AutoModel.from_pretrained(PHOBERT_PATH)
        _tokenizer = AutoTokenizer.from_pretrained(PHOBERT_PATH, use_fast=False)
        _phobert.eval()
        _phobert.to(DEVICE)
    return _phobert, _tokenizer

# ===== Chuẩn hoá & encode giống notebook =====
def standardize_text(s: str) -> str:
    if not isinstance(s, str): s = ""
    s = s.lower().strip()
    s = re.sub(r"[“”\"']", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s

def encode_texts(text_list, tokenizer, model, max_len=MAX_LEN, batch_size=BATCH_SIZE, device=DEVICE):
    texts = [standardize_text(t) for t in text_list]
    features = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
                add_special_tokens=True
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = out.last_hidden_state  # [B, T, H]

            mask = attention_mask.unsqueeze(-1).float()   # [B, T, 1]
            summed = (last_hidden * mask).sum(dim=1)      # [B, H]
            denom = mask.sum(dim=1).clamp_min(1.0)        # [B, 1]
            embbed = (summed / denom).float().cpu().numpy()

            embbed = np.nan_to_num(embbed, copy=False, posinf=1e9, neginf=-1e9)
            features.append(embbed)

            del input_ids, attention_mask, out, last_hidden, mask, summed, denom
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    X = np.concatenate(features, axis=0).astype(np.float32)
    return X

# ===== Pipeline predict =====
normalizer = Normalizer(norm='l2')  # stateless

def predict_sentiment(texts: List[str]):
    if isinstance(texts, str): texts = [texts]
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    clf = joblib.load(MODEL_PATH)

    phobert_model, tokenizer = load_bert_model()
    X_pred = encode_texts(texts, tokenizer, phobert_model)
    X_pred_norm = normalizer.transform(X_pred)

    probs = clf.predict_proba(X_pred_norm)
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    labels = [str(int(p)) for p in preds]   # → "0"/"1"/"2"
    return labels, confs, probs

# ===== FastAPI =====
class LSData(BaseModel):
    data: Dict

class PredictRequest(BaseModel):
    tasks: List[LSData]

app = FastAPI(title="Label Studio Sentiment Backend (PhoBERT + SGD)")

@app.get("/health")
def health():
    return {"status": "UP"}

@app.post("/setup")
async def setup(request: Request):
    try:
        _ = await request.json()
    except Exception:
        pass
    ok = os.path.exists(MODEL_PATH)
    return {
        "status": "ok" if ok else "model_not_found",
        "model_path": MODEL_PATH,
        "from_name": FROM_NAME,
        "to_name": TO_NAME,
        "data_field": DATA_FIELD,
        "model_version": "phobert-sgd-v1"
    }

@app.post("/predict")
def predict(req: PredictRequest):
    # Lấy text từ key 'comment_text'
    texts = [str(t.data.get(DATA_FIELD, "")) for t in req.tasks]
    labels, confs, probs = predict_sentiment(texts)

    predictions = []
    for lb, cf in zip(labels, confs):
        if float(cf) >= THRESH_AUTO:
            predictions.append({
                "result": [{
                    "from_name": FROM_NAME,
                    "to_name": TO_NAME,
                    "type": "choices",
                    "value": {"choices": [lb]}
                }],
                "score": float(cf),
                "model_version": "phobert-sgd-v1"
            })
        else:
            predictions.append({
                "result": [],
                "score": float(cf),
                "model_version": "phobert-sgd-v1"
            })
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9090)
    args = parser.parse_args()

    load_bert_model()  # load sớm để fail nhanh nếu thiếu
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    if not os.path.exists(LABEL_MAP_PATH):
        print(f"⚠️ LABEL_MAP_PATH not found at {LABEL_MAP_PATH} (sẽ dùng LABEL_NAME_MAP mặc định).")

    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
