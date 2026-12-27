from flask import Flask, request, jsonify, Response, render_template, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import csv
import html
import io
import json
import os
import uuid
import zipfile
import numpy as np
import openpyxl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
load_dotenv(os.path.join(PROJECT_ROOT, 'backend', '.env'))

SUPABASE_URL = os.getenv('SUPABASE_URL', '')
SUPABASE_KEY = os.getenv('SUPABASE_KEY', '')

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_ROOT, 'templates'),
    static_folder=os.path.join(PROJECT_ROOT, 'static'),
)
CORS(app)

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
    except Exception as e:
        print(f"Warning: Could not initialize Supabase client: {e}")

# Load exported NumPy weights & scaler parameters
WEIGHTS_PATH = os.path.join(PROJECT_ROOT, 'model_weights.npz')
UPLOADS_DIR = '/tmp/uploads' if os.environ.get('VERCEL') else os.path.join(PROJECT_ROOT, 'uploads')

try:
    _npz = np.load(WEIGHTS_PATH)
    _meta = json.loads(str(_npz['meta_json']))
    model_weights = {k: _npz[k] for k in _npz.files}
except Exception as e:
    print(f"Error loading model weights: {e}")
    model_weights = None
    _meta = None


def predict_with_numpy(X_user):
    """Run StandardScaler + MLP forward pass using pure NumPy."""
    x = (X_user - model_weights['scaler_mean']) / model_weights['scaler_scale']
    for layer in _meta:
        idx = layer['idx']
        ltype = layer['type']
        if ltype == 'Dense':
            x = x @ model_weights[f'l{idx}_W'] + model_weights[f'l{idx}_b']
            if layer['activation'] == 'sigmoid':
                x = 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))
            elif layer['activation'] == 'relu':
                x = np.maximum(0.0, x)
        elif ltype == 'BatchNormalization':
            x = (
                model_weights[f'l{idx}_gamma']
                * (x - model_weights[f'l{idx}_mean'])
                / np.sqrt(model_weights[f'l{idx}_var'] + layer['epsilon'])
                + model_weights[f'l{idx}_beta']
            )
        elif ltype == 'PReLU':
            alpha = model_weights[f'l{idx}_alpha']
            x = np.where(x >= 0.0, x, alpha * x)
    return x


def read_input_rows(filepath):
    """Read CSV or XLSX into a list of numeric rows (excluding header)."""
    if filepath.endswith('.csv'):
        with open(filepath, 'r', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            return []
        data_rows = rows[1:]
    elif filepath.endswith('.xlsx'):
        wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
        ws = wb.active
        all_rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
        if len(all_rows) < 2:
            return []
        data_rows = all_rows[1:]
    else:
        raise ValueError("Unsupported file format")

    cleaned = []
    for r in data_rows:
        if any(v is None or str(v).strip() == '' for v in r):
            raise ValueError("Input file contains missing values. Please clean it and try again.")
        cleaned.append([float(v) for v in r])
    return cleaned


def build_html_table(headers, rows):
    """Render an HTML table matching pandas.DataFrame.to_html styling."""
    head_cells = ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)
    body_rows = ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(cell))}</td>' for cell in row) + '</tr>'
        for row in rows
    )
    return (
        '<table border="1" class="dataframe table-auto w-full">'
        f'<thead><tr style="text-align: right;">{head_cells}</tr></thead>'
        f'<tbody>{body_rows}</tbody>'
        '</table>'
    )


@app.route('/')
def home():
    return render_template('index.html', backend_url='', frontend_url='')


@app.route('/results')
def results():
    return render_template('results.html', backend_url='', frontend_url='', tables=None)


@app.route('/detailed-analysis')
def detailed_analysis():
    return render_template('detailed_analysis.html', backend_url='', frontend_url='')


@app.route('/ml-flow-diagram')
def ml_flow_diagram():
    return render_template('ml_flow_diagram.html', backend_url='', frontend_url='')


@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model_weights is not None,
        'scaler_loaded': model_weights is not None,
        'supabase_configured': supabase_client is not None,
        'runtime': 'vercel-numpy' if os.environ.get('VERCEL') else 'local-numpy',
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    if model_weights is None:
        return jsonify({'error': 'Model weights not loaded properly.'}), 500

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
        rows = read_input_rows(filepath)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    if not rows:
        return jsonify({'error': 'The uploaded file contains no rows for prediction.'}), 400

    expected_features = 30
    if len(rows[0]) != expected_features:
        return jsonify({'error': f'Expected {expected_features} features, but got {len(rows[0])} columns.'}), 400

    X_user = np.array(rows, dtype=np.float32)
    pred_prob = predict_with_numpy(X_user)

    records = [
        {
            'Sample': idx + 1,
            'Probability': f"{p[0] * 100:.2f}%",
            'Status': 'Contaminated' if p[0] > 0.5 else 'Not Contaminated',
            'Confidence Level': 'High' if p[0] > 0.8 else 'Medium' if p[0] > 0.6 else 'Low',
        }
        for idx, p in enumerate(pred_prob)
    ]

    total_samples = len(pred_prob)
    contaminated = int(sum(p[0] > 0.5 for p in pred_prob))
    not_contaminated = total_samples - contaminated

    result_table = build_html_table(
        ['Sample', 'Probability', 'Status', 'Confidence Level'],
        [[r['Sample'], r['Probability'], r['Status'], r['Confidence Level']] for r in records],
    )
    summary_table = build_html_table(
        ['Metric', 'Value'],
        [
            ['Total Samples', total_samples],
            ['Contaminated', contaminated],
            ['Not Contaminated', not_contaminated],
        ],
    )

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
        'tables_html': [result_table, summary_table],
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
