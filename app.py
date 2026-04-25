from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__, static_folder='.', static_url_path='')
# Enable CORS so the static HTML file can access the API without domain conflicts
CORS(app)

@app.route('/')
def index():
    return app.send_static_file('index.html')

# Load the trained model and scaler
model = None
scaler = None
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("Successfully loaded model and scaler.")
except Exception as e:
    print(f"Warning: Could not load model.pkl or scaler.pkl. Please train the model first. Error: {e}")

# This list must precisely match the feature layout the model was trained on
FEATURE_COLUMNS = [
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount'
]

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Server model not trained/loaded.'}), 500

    data = request.json
    if not data:
        return jsonify({'error': 'No input data provided'}), 400

    amount = float(data.get('amount', 100.0))
    merchant = data.get('merchant', 'Groceries & Retail')
    location = data.get('location', 'Domestic - Known Device')

    # Reconstruct the exact dataframe structure expected by the model
    # Initialize all PCA features to 0.0 generally
    sample_data = np.zeros(len(FEATURE_COLUMNS))
    sample_df = pd.DataFrame([sample_data], columns=FEATURE_COLUMNS)

    # Scale the amount precisely as done during training
    scaled_amount = scaler.transform([[amount]])[0][0]
    sample_df['Amount'] = scaled_amount

    # Map realistic inputs to the hidden PCA variables (V1-V28) to simulate the model
    # In real life, the payment gateway captures hundreds of these variables
    is_suspicious = False
    
    # Simple rule engine to create "High Risk" data patterns
    if amount > 5000:
        is_suspicious = True
    if merchant in ['Crypto Exchange', 'Dark Web Services']:
        is_suspicious = True
    if location in ['International - High Risk Zone']:
        is_suspicious = True

    if is_suspicious:
        # Inject extreme outlier values typical of fraud in the creditcard dataset
        sample_df['V1'] = -5.0
        sample_df['V2'] = 4.0
        sample_df['V3'] = -7.0
        sample_df['V4'] = 5.0
        sample_df['V10'] = -6.0
        sample_df['V12'] = -8.0
        sample_df['V14'] = -9.0
        sample_df['V17'] = -5.0
    else:
        # Standard, normal transaction behavior
        sample_df['V1'] = 1.2
        sample_df['V2'] = 0.1
        sample_df['V3'] = 0.5
        sample_df['V4'] = 0.2

    try:
        prediction = int(model.predict(sample_df)[0])
        probability = float(model.predict_proba(sample_df)[0][1])
        
        return jsonify({
            'prediction': prediction,
            'probability': probability
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5003, debug=True)
