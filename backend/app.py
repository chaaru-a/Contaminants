from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from dotenv import load_dotenv
import os
import io
import csv
import uuid
import zipfile
import joblib
import numpy as np
import pandas as pd

# Load backend-specific environment variables
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
load_dotenv(os.path.join(BASE_DIR, '.env'))

BACKEND_URL = os.getenv('BACKEND_URL', 'http://localhost:5000')
FRONTEND_URL = os.getenv('FRONTEND_URL', 'http://localhost:3000')
PORT = int(os.getenv('PORT', 5000))

SUPABASE_URL = os.getenv('SUPABASE_URL', '')
SUPABASE_KEY = os.getenv('SUPABASE_KEY', '')

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": [FRONTEND_URL, "http://127.0.0.1:3000"]}})

# Initialize optional Supabase client
supabase_client = None
if (
    SUPABASE_URL
    and SUPABASE_KEY
    and 'your-project-id' not in SUPABASE_URL
    and 'your-supabase' not in SUPABASE_KEY
):
    try:
        from supabase import create_client
        supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
        print("Supabase client initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize Supabase client: {e}")

# Load model and scaler once at startup
MODEL_PATH = os.path.join(PROJECT_ROOT, 'fdmws_model.h5')
SCALER_PATH = os.path.join(PROJECT_ROOT, 'scaler.pkl')
UPLOADS_DIR = os.path.join(PROJECT_ROOT, 'uploads')

try:
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    print("Model loaded successfully")
    scaler = joblib.load(SCALER_PATH)
    print("Scaler loaded successfully")
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None


def read_input_file(filepath):
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith('.xlsx'):
        return pd.read_excel(filepath, header=0)
    else:
        raise ValueError("Unsupported file format")


@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'service': 'Contaminant Detection MWS Backend API',
        'status': 'ok',
        'frontend_url': FRONTEND_URL,
        'endpoints': ['/health', '/api/predict', '/api/export'],
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'backend_url': BACKEND_URL,
        'frontend_url': FRONTEND_URL,
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'supabase_configured': supabase_client is not None,
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Model or scaler not loaded properly. Please check server logs.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided.'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'Empty filename.'}), 400

    upload_id = str(uuid.uuid4())
    upload_folder = os.path.join(UPLOADS_DIR, upload_id)
    os.makedirs(upload_folder, exist_ok=True)

    filepath = os.path.join(upload_folder, file.filename)
    file.save(filepath)

    if filepath.endswith('.zip'):
        with zipfile.ZipFile(filepath, 'r') as zip_ref:
            zip_ref.extractall(upload_folder)
        valid_files = [f for f in os.listdir(upload_folder) if f.endswith('.csv') or f.endswith('.xlsx')]
        if not valid_files:
            return jsonify({'error': 'No valid .csv or .xlsx file found inside the ZIP.'}), 400
        filepath = os.path.join(upload_folder, valid_files[0])

    try:
        df = read_input_file(filepath)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    expected_features = 30
    if df.shape[1] != expected_features:
        return jsonify({'error': f'Expected {expected_features} features, but got {df.shape[1]} columns.'}), 400

    if df.isnull().values.any():
        return jsonify({'error': 'Input file contains missing values. Please clean it and try again.'}), 400

    if df.shape[0] == 0:
        return jsonify({'error': 'The uploaded file contains no rows for prediction.'}), 400

    X_user = df.values.astype(np.float32)
    X_user_scaled = scaler.transform(X_user)
    pred_prob = model.predict(X_user_scaled, verbose=0)

    records = [
        {
            'Sample': idx + 1,
            'Probability': f"{p[0] * 100:.2f}%",
            'Status': 'Contaminated' if p[0] > 0.5 else 'Not Contaminated',
            'Confidence Level': 'High' if p[0] > 0.8 else 'Medium' if p[0] > 0.6 else 'Low',
        }
        for idx, p in enumerate(pred_prob)
    ]

    result_df = pd.DataFrame(records)
    total_samples = len(pred_prob)
    contaminated = int(sum(p[0] > 0.5 for p in pred_prob))
    not_contaminated = total_samples - contaminated

    summary_df = pd.DataFrame({
        'Metric': ['Total Samples', 'Contaminated', 'Not Contaminated'],
        'Value': [total_samples, contaminated, not_contaminated],
    })

    tables_html = [
        result_df.to_html(classes='table-auto w-full', index=False),
        summary_df.to_html(classes='table-auto w-full', index=False),
    ]

    # Optionally persist prediction summary to Supabase
    if supabase_client is not None:
        try:
            supabase_client.table('predictions').insert({
                'upload_id': upload_id,
                'filename': file.filename,
                'total_samples': total_samples,
                'contaminated_count': contaminated,
                'not_contaminated_count': not_contaminated,
                'results': records,
            }).execute()
        except Exception as e:
            print(f"Warning: Failed to log prediction to Supabase: {e}")

    return jsonify({
        'upload_id': upload_id,
        'summary': {
            'total_samples': total_samples,
            'contaminated': contaminated,
            'not_contaminated': not_contaminated,
        },
        'results': records,
        'tables_html': tables_html,
    })


@app.route('/api/export', methods=['POST'])
def export_results():
    data = request.get_json(silent=True) or {}
    tables = data.get('tables', [])
    output = io.StringIO()
    writer = csv.writer(output)
    for table in tables:
        for row in table:
            writer.writerow(row)
        writer.writerow([])

    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=contaminant_detection_results.csv'},
    )


if __name__ == '__main__':
    print(f"Starting Backend API on {BACKEND_URL} (allowing Frontend {FRONTEND_URL})")
    app.run(host='0.0.0.0', port=PORT, debug=True, use_reloader=False)
