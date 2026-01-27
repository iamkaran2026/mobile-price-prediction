from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from pathlib import Path

from model.feature_utils import extract_camera_mp, map_processor_score

app = Flask(__name__)

PIPELINE_PATH = Path("model") / "price_pipeline.pkl"
DATA_PATH = Path("dataset") / "mobile_price_india_realistic.csv"


def load_pipeline():
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            "Model pipeline not found. Run: python model/train_model.py"
        )
    return joblib.load(PIPELINE_PATH)

price_pipeline = load_pipeline()

def load_catalog():
    if not DATA_PATH.exists():
        return [], [], {}
    df = pd.read_csv(DATA_PATH)
    companies = sorted(df["company"].dropna().unique().tolist())
    processors = sorted(df["processor"].dropna().unique().tolist())
    models_by_company = (
        df[["company", "model"]]
        .dropna()
        .groupby("company")["model"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )
    return companies, processors, models_by_company

companies, processors, models_by_company = load_catalog()

def to_int(val, default=0):
    try:
        return int(float(val))
    except Exception:
        return default

def to_float(val, default=0.0):
    try:
        return float(val)
    except Exception:
        return default

@app.route('/')
def home():
    return render_template('index.html', companies=companies, processors=processors)

@app.route('/api/models')
def api_models():
    company = request.args.get("company", "")
    models = models_by_company.get(company, [])
    return jsonify({"company": company, "models": models})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1) Collect form inputs
        company = request.form.get('company', '')
        model_name = request.form.get('model', '').strip() or "Unknown"
        old = to_float(request.form.get('old'))
        battery = to_int(request.form.get('battery'))
        ram = to_int(request.form.get('ram'))
        storage = to_int(request.form.get('storage'))
        processor = request.form.get('processor', '')
        camera_mp = extract_camera_mp(request.form.get('camera'))
        charging_watt = to_int(request.form.get('charging_watt'))
        launch_price_inr = to_float(request.form.get('launch_price'))

        # 2) Derived features
        processor_score = map_processor_score(processor)

        # 3) Build a single-row DataFrame in the exact schema expected by the pipeline
        #    numeric: old,battery,ram,storage,charging_watt,launch_price_inr,processor_score,camera_mp
        #    categorical: company,model,processor
        row = pd.DataFrame([{
            "old": old,
            "battery": battery,
            "ram": ram,
            "storage": storage,
            "charging_watt": charging_watt,
            "launch_price_inr": launch_price_inr,
            "processor_score": processor_score,
            "camera_mp": camera_mp,
            "company": company,
            "model": model_name,
            "processor": processor
        }])

        # 4) Predict
        pred = price_pipeline.predict(row)[0]
        predicted_price = int(round(pred))
        formatted_price = f"₹{predicted_price:,}"

        return render_template(
            'result.html',
            company=company,
            model=model_name,
            predicted_price=formatted_price,
            raw_price=predicted_price
        )

    except Exception as e:
        print(f"Error: {e}")
        return render_template('error.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json(force=True)

        company = data.get('company', '')
        model_name = str(data.get('model', '')).strip() or "Unknown"
        old = to_float(data.get('old'))
        battery = to_int(data.get('battery'))
        ram = to_int(data.get('ram'))
        storage = to_int(data.get('storage'))
        processor = data.get('processor', '')
        camera_mp = extract_camera_mp(data.get('camera'))
        charging_watt = to_int(data.get('charging_watt'))
        launch_price_inr = to_float(data.get('launch_price'))

        processor_score = map_processor_score(processor)

        row = pd.DataFrame([{
            "old": old,
            "battery": battery,
            "ram": ram,
            "storage": storage,
            "charging_watt": charging_watt,
            "launch_price_inr": launch_price_inr,
            "processor_score": processor_score,
            "camera_mp": camera_mp,
            "company": company,
            "model": model_name,
            "processor": processor
        }])

        pred = price_pipeline.predict(row)[0]

        return jsonify({
            "predicted_price": int(round(pred)),
            "formatted_price": f"₹{int(round(pred)):,}",
            "success": True
        })

    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 400

if __name__ == '__main__':
    # Set host/port as before
    app.run(debug=True, host='0.0.0.0', port=5000)
