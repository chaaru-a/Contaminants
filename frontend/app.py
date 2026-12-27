from flask import Flask, render_template, send_from_directory, request, Response
from dotenv import load_dotenv
import os
import requests

# Load frontend-specific environment variables
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
load_dotenv(os.path.join(BASE_DIR, '.env'))

FRONTEND_URL = os.getenv('FRONTEND_URL', 'http://localhost:3000').strip().rstrip('/')
BACKEND_URL = os.getenv('BACKEND_URL', 'http://localhost:5000').strip().rstrip('/')
PORT = int(os.getenv('PORT', 3000))

TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
if not os.path.isdir(TEMPLATE_DIR):
    TEMPLATE_DIR = os.path.join(PROJECT_ROOT, 'templates')

STATIC_DIR = os.path.join(BASE_DIR, 'static')
if not os.path.isdir(STATIC_DIR):
    STATIC_DIR = os.path.join(PROJECT_ROOT, 'static')

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR,
)


@app.route('/')
def home():
    return render_template('index.html', backend_url='', frontend_url=FRONTEND_URL)


@app.route('/results')
def results():
    return render_template('results.html', backend_url='', frontend_url=FRONTEND_URL, tables=None)


@app.route('/detailed-analysis')
def detailed_analysis():
    return render_template('detailed_analysis.html', backend_url='', frontend_url=FRONTEND_URL)


@app.route('/ml-flow-diagram')
def ml_flow_diagram():
    return render_template('ml_flow_diagram.html', backend_url='', frontend_url=FRONTEND_URL)


@app.route('/api/<path:subpath>', methods=['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'])
def proxy_api(subpath):
    """Forward /api/* requests to the backend service so a single tunnel serves both UI and API."""
    target_url = f"{BACKEND_URL}/api/{subpath}"
    headers = {k: v for k, v in request.headers if k.lower() not in ('host', 'content-length')}
    try:
        resp = requests.request(
            method=request.method,
            url=target_url,
            headers=headers,
            params=request.args,
            data=request.get_data(),
            cookies=request.cookies,
            allow_redirects=False,
            timeout=120,
        )
    except requests.RequestException as e:
        return {'error': f'Backend unreachable at {BACKEND_URL}: {e}'}, 502

    excluded_headers = {'content-encoding', 'content-length', 'transfer-encoding', 'connection'}
    response_headers = [(k, v) for k, v in resp.raw.headers.items() if k.lower() not in excluded_headers]
    if resp.status_code >= 400 and 'application/json' not in resp.headers.get('content-type', ''):
        return {'error': f'Backend at {target_url} returned HTTP {resp.status_code}. Check BACKEND_URL in Vercel env vars.'}, resp.status_code
    return Response(resp.content, resp.status_code, response_headers)


@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)


if __name__ == '__main__':
    print(f"Starting Frontend Service on {FRONTEND_URL} (talking to Backend {BACKEND_URL})")
    app.run(host='0.0.0.0', port=PORT, debug=True, use_reloader=False)
