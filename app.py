from flask import Flask, request, send_file, render_template, send_from_directory
import os
import pandas as pd
import numpy as np
import zipfile
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import uuid
import joblib

app = Flask(__name__, static_folder='static')

# Load model and scaler once at startup
try:
    model = load_model('fdmws_model.h5')
    print("Model loaded successfully")

    scaler = joblib.load('scaler.pkl')
    print("Scaler loaded successfully")
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None

# Utility to read csv/xlsx
def read_input_file(filepath):
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith('.xlsx'):
        return pd.read_excel(filepath, header=0)  # Read with header
    else:
        raise ValueError("Unsupported file format")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/detailed-analysis')
def detailed_analysis():
    return render_template('detailed_analysis.html')

@app.route('/ml-flow-diagram')
def ml_flow_diagram():
    return render_template('ml_flow_diagram.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return "Error: Model or scaler not loaded properly. Please check the server logs.", 500

    file = request.files['file']

    # Create a unique folder for each upload
    upload_id = str(uuid.uuid4())
    upload_folder = f"uploads/{upload_id}"
    os.makedirs(upload_folder, exist_ok=True)
    
    filepath = os.path.join(upload_folder, file.filename)
    file.save(filepath)

    # If it's a zip file, extract
    if filepath.endswith('.zip'):
        with zipfile.ZipFile(filepath, 'r') as zip_ref:
            zip_ref.extractall(upload_folder)
        # find first csv or xlsx inside
        files = os.listdir(upload_folder)
        valid_files = [f for f in files if f.endswith('.csv') or f.endswith('.xlsx')]
        if not valid_files:
            return "No valid .csv or .xlsx file found inside the ZIP.", 400
        filepath = os.path.join(upload_folder, valid_files[0])

    # Read input file
    df = read_input_file(filepath)

    # Validate
    expected_features = 30
    if df.shape[1] != expected_features:
        return f"Expected {expected_features} features, but got {df.shape[1]} columns.", 400

    if df.isnull().values.any():
        return "Input file contains missing values. Please clean it and try again.", 400

    if df.shape[0] == 0:
        return "The uploaded file contains no rows for prediction.", 400

    # Get all columns for prediction and standardize
    X_user = df.values.astype(np.float32)
    X_user_scaled = scaler.transform(X_user)  # Standardize the input data
    
    # Print input data shape and first few values for debugging
    print(f"Input shape: {X_user_scaled.shape}")
    print(f"First row values: {X_user_scaled[0]}")

    # Predict probabilities
    pred_prob = model.predict(X_user_scaled, verbose=0)
    
    # Print detailed prediction information
    print("\nPrediction Details:")
    print(f"Raw probabilities: {pred_prob}")
    print(f"Mean probability: {np.mean(pred_prob):.4f}")
    print(f"Min probability: {np.min(pred_prob):.4f}")
    print(f"Max probability: {np.max(pred_prob):.4f}")
    
    # Create result tables
    results = []
    
    # Create a DataFrame for the results with contamination status based on probability
    result_df = pd.DataFrame({
        'Sample': range(1, len(pred_prob) + 1),
        'Probability': [f"{p[0]*100:.2f}%" for p in pred_prob],
        'Status': ['Contaminated' if p[0] > 0.5 else 'Not Contaminated' for p in pred_prob],
        'Confidence Level': [
            'High' if p[0] > 0.8 else 
            'Medium' if p[0] > 0.6 else 
            'Low' for p in pred_prob
        ]
    })

    # Convert DataFrame to HTML table
    results.append(result_df.to_html(classes='table-auto w-full', index=False))

    # Create summary statistics
    total_samples = len(pred_prob)
    contaminated = sum(p[0] > 0.5 for p in pred_prob)
    not_contaminated = total_samples - contaminated

    summary_df = pd.DataFrame({
        'Metric': ['Total Samples', 'Contaminated', 'Not Contaminated'],
        'Value': [total_samples, contaminated, not_contaminated]
    })

    # Convert summary to HTML table
    results.append(summary_df.to_html(classes='table-auto w-full', index=False))

    return render_template('results.html', tables=results)

if __name__ == '__main__':
    app.run(debug=True)