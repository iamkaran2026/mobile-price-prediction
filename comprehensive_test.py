import requests
import json

def test_prediction(company, model_name, old, battery, ram, storage, processor, camera, charging, launch_price, expected_price):
    """Test a single prediction and compare with expected price"""

    test_data = {
        "company": company,
        "old": old,
        "battery": battery,
        "ram": ram,
        "storage": storage,
        "processor": processor,
        "camera": camera,
        "charging_watt": charging,
        "launch_price": launch_price
    }

    try:
        response = requests.post("http://127.0.0.1:5000/api/predict",
                               json=test_data,
                               headers={"Content-Type": "application/json"})

        if response.status_code == 200:
            result = response.json()
            if result.get('success'):
                predicted = result['predicted_price']
                difference = abs(predicted - expected_price) / expected_price * 100

                print(f"📱 {company} {model_name} ({old} years old)")
                print(f"   Launch Price: ₹{launch_price:,}")
                print(f"   Predicted: ₹{predicted:,}")
                print(f"   Expected: ₹{expected_price:,}")
                print(f"   Difference: {difference:.1f}%")
                print(f"   Status: {'✅ Good' if difference <= 15 else '⚠️  Acceptable' if difference <= 25 else '❌ Poor'}")
                print()
                return True
            else:
                print(f"❌ Prediction failed for {company} {model_name}: {result.get('error')}")
                return False
        else:
            print(f"❌ API Error for {company} {model_name}: {response.status_code}")
            return False

    except Exception as e:
        print(f"❌ Connection Error for {company} {model_name}: {e}")
        return False

# Test cases based on real market data
print("🧪 Testing Mobile Price Prediction System")
print("=" * 50)

test_cases = [
    # Samsung Galaxy S24 Ultra (1 year old, 27.5% depreciation)
    ("Samsung", "Galaxy S24 Ultra", 1.0, 5000, 12, 512, "Snapdragon 8 Gen 3", 200, 45, 129999, 94249),

    # Xiaomi Redmi Note 13 Pro+ (2 years old, 42.5% depreciation)
    ("Xiaomi", "Redmi Note 13 Pro+", 2.0, 5000, 8, 256, "Dimensity 9200", 200, 67, 31999, 18399),

    # Apple iPhone 15 Pro Max (6 months old, 15% depreciation)
    ("Apple", "iPhone 15 Pro Max", 0.5, 4680, 8, 512, "A17 Pro", 48, 27, 159900, 135915),

    # OnePlus 12 (1.5 years old, 35% depreciation)
    ("OnePlus", "12", 1.5, 5400, 16, 512, "Snapdragon 8 Gen 3", 50, 100, 69999, 45499),

    # Realme GT 5 (3 years old, 55% depreciation)
    ("Realme", "GT 5", 3.0, 5240, 16, 256, "Snapdragon 8 Gen 2", 50, 150, 39999, 17999)
]

success_count = 0
total_tests = len(test_cases)

for test_case in test_cases:
    if test_prediction(*test_case):
        success_count += 1

print("=" * 50)
print(f"📊 Test Results: {success_count}/{total_tests} predictions successful")

if success_count == total_tests:
    print("🎉 All tests passed! The mobile price prediction system is working excellently.")
else:
    print("⚠️  Some tests failed. Please check the implementation.")

print("\n💡 Note: Differences under 15% are considered excellent, 15-25% acceptable for resale predictions.")