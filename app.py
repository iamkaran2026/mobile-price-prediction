from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model and preprocessing objects
model = joblib.load('model/mobile_price_model.pkl')
scaler = joblib.load('model/scaler.pkl')
le_company = joblib.load('model/label_encoder_company.pkl')

# Load feature list
with open('model/features.txt', 'r') as f:
    features = [line.strip() for line in f.readlines()]

# Company options for dropdown
companies = ['Samsung', 'Xiaomi', 'Realme', 'Vivo', 'Oppo', 'Apple', 'OnePlus', 'Motorola', 'Lava', 'Micromax']

# Processor options
processors = [
    'Snapdragon 8 Gen 3', 'Snapdragon 8 Gen 2', 'Snapdragon 8+ Gen 1', 'Snapdragon 888',
    'Snapdragon 870', 'Snapdragon 778G', 'Snapdragon 750G', 'Snapdragon 732G',
    'Snapdragon 720G', 'Snapdragon 695', 'Snapdragon 680', 'Snapdragon 662',
    'Helio G99', 'Helio G96', 'Helio G88', 'Helio G85',
    'Dimensity 9200', 'Dimensity 9000', 'A16 Bionic', 'A15 Bionic', 'A14 Bionic'
]

@app.route('/')
def home():
    return render_template('index.html', companies=companies, processors=processors)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        company = request.form['company']
        model_name = request.form['model']
        old = float(request.form['old'])
        battery = int(request.form['battery'])
        ram = int(request.form['ram'])
        storage = int(request.form['storage'])
        processor = request.form['processor']
        camera = int(request.form['camera'])
        charging_watt = int(request.form['charging_watt'])
        launch_price_inr = float(request.form['launch_price'])

        print(f"Received data: {company}, {model_name}, {old}, {battery}, {ram}, {storage}, {processor}, {camera}, {charging_watt}, {launch_price_inr}")

        # Create processor score mapping
        processor_scores = {
            'Snapdragon 8 Gen 3': 100, 'A16 Bionic': 100, 'Dimensity 9200': 98,
            'Snapdragon 8 Gen 2': 95, 'A15 Bionic': 95, 'Dimensity 9000': 95,
            'Snapdragon 8+ Gen 1': 90, 'A14 Bionic': 90,
            'Snapdragon 888': 85, 'Snapdragon 870': 80,
            'Helio G99': 75, 'Snapdragon 778G': 75,
            'Helio G96': 70, 'Snapdragon 750G': 70,
            'Snapdragon 732G': 65, 'Helio G88': 65,
            'Snapdragon 720G': 60, 'Helio G85': 60,
            'Snapdragon 695': 55, 'Snapdragon 680': 50,
            'Snapdragon 662': 45
        }

        processor_score = processor_scores.get(processor, 50)
        camera_score = camera  # Using main camera MP as score

        # Encode company
        company_encoded = le_company.transform([company])[0]

        print(f"Processor score: {processor_score}, Company encoded: {company_encoded}")

        # Prepare features
        input_features = np.array([[
            old, battery, ram, storage, processor_score, camera_score,
            charging_watt, company_encoded, launch_price_inr
        ]])

        # Scale features
        input_scaled = scaler.transform(input_features)

        # Make prediction
        prediction = model.predict(input_scaled)[0]

        print(f"Prediction: {prediction}")

        # Format prediction
        predicted_price = int(prediction)
        formatted_price = f"₹{predicted_price:,}"

        return render_template('result.html',
                             company=company,
                             model=model_name,
                             predicted_price=formatted_price,
                             raw_price=predicted_price)

    except Exception as e:
        print(f"Error: {str(e)}")
        return render_template('error.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()

        # Extract features
        company = data['company']
        old = float(data['old'])
        battery = int(data['battery'])
        ram = int(data['ram'])
        storage = int(data['storage'])
        processor = data['processor']
        camera = int(data['camera'])
        charging_watt = int(data['charging_watt'])
        launch_price_inr = float(data['launch_price'])

        # Process features (same as above)
        processor_scores = {
            'Snapdragon 8 Gen 3': 100, 'A16 Bionic': 100, 'Dimensity 9200': 98,
            'Snapdragon 8 Gen 2': 95, 'A15 Bionic': 95, 'Dimensity 9000': 95,
            'Snapdragon 8+ Gen 1': 90, 'A14 Bionic': 90,
            'Snapdragon 888': 85, 'Snapdragon 870': 80,
            'Helio G99': 75, 'Snapdragon 778G': 75,
            'Helio G96': 70, 'Snapdragon 750G': 70,
            'Snapdragon 732G': 65, 'Helio G88': 65,
            'Snapdragon 720G': 60, 'Helio G85': 60,
            'Snapdragon 695': 55, 'Snapdragon 680': 50,
            'Snapdragon 662': 45
        }

        processor_score = processor_scores.get(processor, 50)
        camera_score = camera
        company_encoded = le_company.transform([company])[0]

        input_features = np.array([[
            old, battery, ram, storage, processor_score, camera_score,
            charging_watt, company_encoded, launch_price_inr
        ]])

        input_scaled = scaler.transform(input_features)
        prediction = model.predict(input_scaled)[0]

        return jsonify({
            'predicted_price': int(prediction),
            'formatted_price': f"₹{int(prediction):,}",
            'success': True
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)