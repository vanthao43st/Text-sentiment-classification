import requests
import json

# Cấu hình API URL
API_URL = "http://localhost:5000"

def test_health():
    """Test health check"""
    print("🏥 Testing health check...")
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_single_prediction():
    """Test single text prediction"""
    print("🔮 Testing single prediction...")
    
    test_data = {
        "text": "Dịch vụ rất tuyệt vời, tôi rất hài lòng"
    }
    
    response = requests.post(
        f"{API_URL}/predict",
        headers={'Content-Type': 'application/json'},
        data=json.dumps(test_data)
    )
    
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    print()

def test_batch_prediction():
    """Test batch prediction"""
    print("📦 Testing batch prediction...")
    
    test_data = {
        "texts": [
            "Sản phẩm tuyệt vời",
            "Dịch vụ quá tệ",
            "Bình thường thôi",
            "Rất hài lòng với chất lượng",
            "Không có gì đặc biệt"
        ]
    }
    
    response = requests.post(
        f"{API_URL}/predict_batch",
        headers={'Content-Type': 'application/json'},
        data=json.dumps(test_data)
    )
    
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    print()

def test_model_info():
    """Test model info"""
    print("ℹ️ Testing model info...")
    response = requests.get(f"{API_URL}/info")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    print()

def test_error_cases():
    """Test error handling"""
    print("❌ Testing error cases...")
    
    # Test empty text
    print("Testing empty text...")
    response = requests.post(
        f"{API_URL}/predict",
        headers={'Content-Type': 'application/json'},
        data=json.dumps({"text": ""})
    )
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    
    # Test missing field
    print("\nTesting missing field...")
    response = requests.post(
        f"{API_URL}/predict",
        headers={'Content-Type': 'application/json'},
        data=json.dumps({"message": "test"})
    )
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

if __name__ == "__main__":
    print("🧪 Testing Sentiment Analysis API")
    print("=" * 50)
    
    try:
        test_health()
        test_single_prediction()
        test_batch_prediction()
        test_model_info()
        test_error_cases()
        
        print("✅ All tests completed!")
        
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running on http://localhost:5000")
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")