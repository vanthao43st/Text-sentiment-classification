from flask import Flask, request, jsonify
import pickle
import torch
from transformers import AutoTokenizer, AutoModel
from underthesea import word_tokenize
import string
import re
import numpy as np
import os
import logging

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class SentimentPredictor:
    def __init__(self):
        self.clf = None
        self.tokenizer = None
        self.phobert_model = None
        self.label_map = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}
        self.stripped_punctuation = string.punctuation
        
    def load_models(self):
        """Load các model đã train"""
        try:
            # Load SVM classifier
            logger.info("Loading SVM classifier...")
            with open('./models/sentiment_classifier.pkl', 'rb') as f:
                self.clf = pickle.load(f)
            
            # Load PhoBERT model và tokenizer
            logger.info("Loading PhoBERT model...")
            if os.path.exists('./phobert_model'):
                # Load từ local nếu đã save
                self.phobert_model = AutoModel.from_pretrained('./phobert_model')
                self.tokenizer = AutoTokenizer.from_pretrained('./phobert_tokenizer', use_fast=False)
            else:
                # Load từ huggingface
                self.phobert_model = AutoModel.from_pretrained('vinai/phobert-base')
                self.tokenizer = AutoTokenizer.from_pretrained('vinai/phobert-base', use_fast=False)
            
            logger.info("✅ All models loaded successfully!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error loading models: {str(e)}")
            return False
    
    def standardize_text(self, text):
        text = text.lower()
        text = re.sub(rf"[{re.escape(self.stripped_punctuation)}]", "", text)
        return text
    
    def encode_texts(self, text_list, max_len=100):
        """Xử lý text và lấy features từ PhoBERT"""
        tokenized = []
        for line in text_list:
            line = self.standardize_text(line)
            line = word_tokenize(line, format="text")
            token_ids = self.tokenizer.encode(line)
            tokenized.append(token_ids[:max_len])

        # Padding
        padded = np.array([i + [1]*(max_len - len(i)) for i in tokenized])
        attention_mask = np.where(padded == 1, 0, 1)

        # Convert sang tensor
        input_ids = torch.tensor(padded).long()
        attention_mask = torch.tensor(attention_mask)

        with torch.no_grad():
            output = self.phobert_model(input_ids=input_ids, attention_mask=attention_mask)
            features = output[0][:, 0, :].numpy()

        return features
    
    def predict_sentiment(self, texts):
        """Dự đoán cảm xúc"""
        if isinstance(texts, str):
            texts = [texts]
            
        features = self.encode_texts(texts)
        probs = self.clf.predict_proba(features)
        preds = self.clf.predict(features)
        
        results = []
        for i, (pred, prob_array) in enumerate(zip(preds, probs)):
            max_prob = np.max(prob_array)
            result = {
                "text": texts[i],
                "predicted_label": int(pred),
                "sentiment": self.label_map[pred],
                "confidence": float(max_prob),
                "probabilities": {
                    "negative": float(prob_array[0]),
                    "neutral": float(prob_array[1]),
                    "positive": float(prob_array[2])
                }
            }
            results.append(result)
            
        return results

# Khởi tạo predictor
predictor = SentimentPredictor()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "message": "Sentiment Analysis API is running",
        "model_loaded": predictor.clf is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint chính để dự đoán cảm xúc"""
    try:
        # Kiểm tra model đã load chưa
        if predictor.clf is None:
            return jsonify({
                "error": "Model not loaded",
                "message": "Please check model files"
            }), 500
        
        # Lấy dữ liệu từ request
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                "error": "Invalid input",
                "message": "Please provide 'text' field in JSON body"
            }), 400
        
        text = data['text']
        if not text or not text.strip():
            return jsonify({
                "error": "Empty text",
                "message": "Text cannot be empty"
            }), 400
        
        # Dự đoán
        results = predictor.predict_sentiment(text)
        
        return jsonify({
            "success": True,
            "results": results[0] if len(results) == 1 else results
        })
        
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({
            "error": "Prediction failed",
            "message": str(e)
        }), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Endpoint để dự đoán nhiều text cùng lúc"""
    try:
        if predictor.clf is None:
            return jsonify({
                "error": "Model not loaded",
                "message": "Please check model files"
            }), 500
        
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({
                "error": "Invalid input",
                "message": "Please provide 'texts' field (array) in JSON body"
            }), 400
        
        texts = data['texts']
        if not isinstance(texts, list) or len(texts) == 0:
            return jsonify({
                "error": "Invalid texts",
                "message": "texts must be a non-empty array"
            }), 400
        
        # Dự đoán
        results = predictor.predict_sentiment(texts)
        
        return jsonify({
            "success": True,
            "results": results,
            "total_processed": len(results)
        })
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        return jsonify({
            "error": "Batch prediction failed",
            "message": str(e)
        }), 500

@app.route('/info', methods=['GET'])
def model_info():
    """Thông tin về model"""
    return jsonify({
        "model_info": {
            "classifier": "SVM with PhoBERT embeddings",
            "language": "Vietnamese",
            "labels": {
                "0": "Tiêu cực",
                "1": "Trung tính", 
                "2": "Tích cực"
            },
            "input_format": "Vietnamese text",
            "max_length": 100
        },
        "api_endpoints": {
            "/health": "Health check",
            "/predict": "Single text prediction",
            "/predict_batch": "Multiple texts prediction",
            "/info": "Model information"
        }
    })

if __name__ == '__main__':
    print("🚀 Starting Sentiment Analysis API...")
    
    # Load models
    if not predictor.load_models():
        print("❌ Failed to load models. Please check model files exist.")
        exit(1)
    
    print("✅ Models loaded successfully!")
    print("📡 API Server starting...")
    print("🔗 Endpoints:")
    print("   - GET  /health        - Health check")
    print("   - POST /predict       - Single prediction")
    print("   - POST /predict_batch - Batch prediction")
    print("   - GET  /info          - Model info")
    
    # Chạy Flask app
    app.run(host='0.0.0.0', port=5000, debug=False)