"""Lelap — versi Streamlit dengan tampilan yang sama dengan versi Flask.

Tampilan diambil langsung dari frontend/index.html (file yang disajikan backend/app.py),
sehingga cukup satu file yang diubah untuk kedua versi. Permintaan /api/* dari halaman
tersebut dijawab oleh Python lewat komponen Streamlit, memakai `predict_profile` yang
sama dengan REST API Flask.

Jalankan lokal :  streamlit run streamlit_app.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
MODELS = BACKEND / "models"
FRONTEND = ROOT / "frontend" / "index.html"

st.set_page_config(page_title="Lelap — Prediksi Kualitas Tidur & Kesiapan Fokus", page_icon="🌙", layout="wide")


# --------------------------------------------------------------------------- backend
def _import_backend():
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))  # agar `from train_model import ...` di app.py berfungsi
    spec = importlib.util.spec_from_file_location("lelap_backend", BACKEND / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # memuat model; melatih otomatis jika file model belum ada
    if module._artifact is None:
        raise RuntimeError("Model gagal dimuat.")
    return module


@st.cache_resource(show_spinner="Menyiapkan model (pertama kali bisa sekitar 1 menit)...")
def load_backend():
    try:
        return _import_backend()
    except ImportError:
        raise  # library kurang: latih ulang tidak membantu
    except Exception:
        # File model tidak cocok dengan versi library di server: simpan cadangan lalu latih ulang.
        model_file = MODELS / "sleep_quality_model.joblib"
        if model_file.exists():
            model_file.replace(model_file.with_suffix(".joblib.bak"))
        return _import_backend()


# --------------------------------------------------------------------------- jembatan HTML <-> Python
# Disisipkan ke index.html: `fetch('/api/...')` diteruskan ke Python, bukan ke server Flask.
BRIDGE = """
<style>body { min-height: 0 !important; }</style>
<script>
(() => {
  const send = (type, data) =>
    window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, '*');
  const reply = (body, ok = true) => ({ ok, json: async () => body });
  const pending = new Map();
  let nextId = Date.now();
  let ready;
  const firstRender = new Promise(resolve => { ready = resolve; });

  window.addEventListener('message', event => {
    if (event.data.type !== 'streamlit:render') return;
    const { meta, response } = event.data.args;
    ready(meta);
    if (response && pending.has(response.id)) {
      pending.get(response.id)(reply(response.body, response.ok));
      pending.delete(response.id);
    }
  });

  const realFetch = window.fetch.bind(window);
  window.fetch = async (url, options) => {
    const path = String(url);
    if (!path.startsWith('/api/')) return realFetch(url, options);
    const meta = await firstRender;
    if (path === '/api/health') {
      return reply({ status: 'ok', model_loaded: true,
                     best_model: meta.best_model, rows_after_cleaning: meta.rows_after_cleaning });
    }
    if (path === '/api/feature-importance') return reply(meta);
    return new Promise(resolve => {
      const id = ++nextId;
      pending.set(id, resolve);
      send('streamlit:setComponentValue',
           { value: { id, profile: JSON.parse(options.body) }, dataType: 'json' });
    });
  };

  document.addEventListener('DOMContentLoaded', () => {
    send('streamlit:componentReady', { apiVersion: 1 });

    // tinggi iframe mengikuti isi halaman, agar hanya ada satu scrollbar
    new ResizeObserver(() =>
      send('streamlit:setFrameHeight', { height: document.body.offsetHeight })
    ).observe(document.body);

    // warna latar halaman Streamlit mengikuti Mode Terang / Gelap
    const paint = () => {
      try {
        const app = window.parent.document.querySelector('.stApp');
        app.style.background = getComputedStyle(document.body).backgroundColor;
      } catch (e) {}
    };
    document.getElementById('themeToggle').addEventListener('click', () => setTimeout(paint, 350));
    setTimeout(paint, 500);
  });
})();
</script>
"""

# hilangkan header, padding, dan efek redup bawaan Streamlit
PAGE_CSS = """
<style>
  header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stStatusWidget"] { display: none !important; }
  [data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: 100% !important; }
  [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0 !important; }
  [data-testid="stElementContainer"] { opacity: 1 !important; }
  iframe { display: block; }
</style>
"""


@st.cache_resource(show_spinner=False)
def build_component(source_mtime):
    html = FRONTEND.read_text(encoding="utf-8").replace("<head>", "<head>" + BRIDGE, 1)
    folder = Path(tempfile.mkdtemp(prefix="lelap_ui_"))
    (folder / "index.html").write_text(html, encoding="utf-8")
    return components.declare_component("lelap_ui", path=str(folder))


# --------------------------------------------------------------------------- UI
st.html(PAGE_CSS)
backend = load_backend()
ui = build_component(FRONTEND.stat().st_mtime)

# kunci diurutkan seperti jsonify milik Flask, agar urutan parameter di tabel sama
meta = json.loads(json.dumps(
    {key: backend._metadata.get(key)
     for key in ("best_model", "all_models", "feature_importance", "rows_after_cleaning")},
    sort_keys=True,
))

response = None
request = st.session_state.get("lelap")
if request:
    try:
        response = {"id": request["id"], "ok": True, "body": backend.predict_profile(request["profile"])}
    except Exception as exc:
        response = {"id": request["id"], "ok": False, "body": {"error": str(exc)}}

ui(meta=meta, response=response, key="lelap", default=None)
