from flask import Flask, render_template, request, redirect, session, flash, send_from_directory, make_response
import sqlite3
import os
import json

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-12345'

# ---------------- CONFIG ----------------
os.environ["HF_HOME"] = "E:/hf_models"
os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("database.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            email    TEXT UNIQUE,
            password TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email    TEXT,
            analysis_type TEXT,
            disease       TEXT,
            triplet       TEXT,
            caption       TEXT,
            image_path    TEXT,
            comparison    TEXT,
            confidence    INTEGER DEFAULT 0,
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------------- HELPERS ----------------
def save_triplet(triplet):
    with open("outputs/triplet.txt", "w") as f:
        f.write(str(triplet))

def get_graph_json():
    try:
        from rdflib import Graph as RDFGraph
        g2 = RDFGraph()
        g2.parse("outputs/knowledge_graph.ttl", format="turtle")
        graph_nodes, graph_links, seen = [], [], set()
        for s, p, o in g2:
            s_id = str(s).split("/")[-1].replace("_", " ")
            o_id = str(o).split("/")[-1].replace("_", " ")
            p_label = str(p).split("/")[-1].replace("_", " ")
            if s_id not in seen:
                graph_nodes.append({"id": s_id, "type": "disease"})
                seen.add(s_id)
            if o_id not in seen:
                graph_nodes.append({"id": o_id, "type": "finding"})
                seen.add(o_id)
            graph_links.append({"source": s_id, "target": o_id, "relation": p_label})
        return json.dumps({"nodes": graph_nodes, "links": graph_links})
    except Exception:
        return None

def save_history(user_email, analysis_type, disease, triplet,
                 caption, image_path, comparison="", confidence=0):
    conn = sqlite3.connect("database.db")
    cur  = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO analysis_history
                (user_email, analysis_type, disease, triplet, caption,
                 image_path, comparison, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (user_email, analysis_type, disease, str(triplet),
              caption, image_path, comparison, confidence))
        conn.commit()
    except Exception:
        pass
    finally:
        conn.close()

# ── X-ray validation helper ──────────────────────────────────────────────────
XRAY_KEYWORDS = [
    "chest", "lung", "pulmonary", "cardiac", "heart", "rib", "thorax",
    "thoracic", "trachea", "mediastinum", "diaphragm", "pleural", "pleura",
    "effusion", "opacity", "consolidation", "infiltrate", "infiltration",
    "pneumonia", "pneumothorax", "atelectasis", "cardiomegaly", "edema",
    "x-ray", "xray", "radiograph", "ct scan", "mri", "scan", "imaging",
    "bilateral", "unilateral", "costophrenic", "hilar", "airspace",
    "interstitial", "nodule", "mass", "lesion", "density", "haziness"
]

def is_xray_image(caption: str) -> bool:
    """Return True if the VLM caption contains any radiology keyword."""
    caption_lower = caption.lower()
    return any(kw in caption_lower for kw in XRAY_KEYWORDS)

# ---------------- ROUTES ----------------

# ── Welcome ──────────────────────────────────────────────────────────────────
@app.route('/')
def welcome():
    return render_template('welcome.html')

# ── Features / Pipeline / About ──────────────────────────────────────────────
@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/pipeline')
def pipeline():
    return render_template('pipeline.html')

@app.route('/about')
def about():
    return render_template('about.html')

# ── Login ─────────────────────────────────────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form['email']
        password = request.form['password']
        conn = sqlite3.connect("database.db")
        cur  = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password))
        user = cur.fetchone()
        conn.close()
        if user:
            session['user'] = email
            return redirect('/dashboard')
        else:
            flash("Invalid email or password!", "error")
            return redirect('/login')
    return render_template('login.html')

# ── Register ──────────────────────────────────────────────────────────────────
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email    = request.form['email']
        password = request.form['password']
        conn = sqlite3.connect("database.db")
        cur  = conn.cursor()
        try:
            cur.execute("INSERT INTO users (email, password) VALUES (?, ?)",
                        (email, password))
            conn.commit()
            flash("Registration successful! Please login.", "success")
            return redirect('/login')
        except sqlite3.IntegrityError:
            flash("Email already exists!", "error")
            return redirect('/register')
        finally:
            conn.close()
    return render_template('register.html')

# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    if 'user' not in session:
        return redirect('/login')

    if request.method == 'POST':
        action = request.form.get('action')

        # ── Single Analysis ───────────────────────────────────────────────────
        if action == "single":
            if 'image' not in request.files or request.files['image'].filename == '':
                flash("Please upload an image!", "error")
                return redirect('/dashboard')

            image         = request.files['image']
            pasted_report = request.form.get('report', '').strip()
            image_path    = os.path.join("uploads", image.filename)
            image.save(image_path)

            report_text = pasted_report
            if 'report_file' in request.files:
                rf = request.files['report_file']
                if rf.filename and rf.filename.endswith('.txt'):
                    report_text += "\n\n" + rf.read().decode('utf-8')

            try:
                from scripts.step1_image_caption     import generate_caption
                from scripts.step2_triplet_extraction import extract_triplet
                from scripts.step3_build_graph        import build_graph
                from scripts.step4_query_graph        import query_graph

                # Step 1 — generate caption
                caption = generate_caption(image_path)

                # ── X-ray validation ─────────────────────────────────────────
                if not is_xray_image(caption):
                    flash(
                        "Invalid image uploaded. Please upload a chest X-ray, "
                        "CT scan, or MRI. The uploaded image does not appear to "
                        "be a medical scan.",
                        "error"
                    )
                    return redirect('/dashboard')
                # ─────────────────────────────────────────────────────────────

                # Step 2 — extract triplets
                triplet = extract_triplet(caption, report_text)
                save_triplet(triplet)

                # Step 3 — build knowledge graph
                build_graph()

                # Step 4 — disease reasoning
                disease, query_text, confidence = query_graph()
                graph_json = get_graph_json()

                save_history(session['user'], "Single", disease,
                             triplet, caption, image_path, confidence=confidence)

                reasoning = f"""
                <strong>Visual Finding (Step 1):</strong><br>{caption}<br><br>
                <strong>Extracted Triplets (Step 2):</strong><br>
                <pre style='font-size:12px;background:#f8fafc;color:#1e293b;padding:8px;
                border-radius:8px;white-space:pre-wrap'>{triplet}</pre>
                <strong>Knowledge Graph Query (Step 4):</strong><br>
                <pre style='font-size:12px;background:#f8fafc;color:#1e293b;padding:8px;
                border-radius:8px;white-space:pre-wrap'>{query_text}</pre>
                """

            except Exception as e:
                import traceback
                disease    = "Pipeline Error"
                confidence = 0
                graph_json = None
                reasoning  = f"<pre style='color:red;font-size:12px'>{traceback.format_exc()}</pre>"

            return render_template("dashboard.html",
                                   disease=disease, confidence=confidence,
                                   reasoning=reasoning, image_path=image_path,
                                   graph_json=graph_json, analysis_type="single")

        # ── Temporal Analysis ─────────────────────────────────────────────────
        elif action == "temporal":
            prev_image = request.files.get('prev_image')
            curr_image = request.files.get('curr_image')

            if not prev_image or not curr_image \
               or prev_image.filename == '' or curr_image.filename == '':
                flash("Please upload both Previous and Current images!", "error")
                return render_template("dashboard.html",
                                       analysis_type=None, open_temporal=True)

            prev_path = os.path.join("uploads", "prev_" + prev_image.filename)
            curr_path = os.path.join("uploads", "curr_" + curr_image.filename)
            prev_image.save(prev_path)
            curr_image.save(curr_path)

            prev_report = request.form.get('prev_report', '').strip()
            if 'prev_report_file' in request.files:
                pf = request.files['prev_report_file']
                if pf.filename and pf.filename.endswith('.txt'):
                    prev_report += "\n\n" + pf.read().decode('utf-8')

            curr_report = request.form.get('curr_report', '').strip()
            if 'curr_report_file' in request.files:
                cf = request.files['curr_report_file']
                if cf.filename and cf.filename.endswith('.txt'):
                    curr_report += "\n\n" + cf.read().decode('utf-8')

            try:
                from scripts.step1_image_caption     import generate_caption
                from scripts.step2_triplet_extraction import extract_triplet
                from scripts.step3_build_graph        import build_graph
                from scripts.step4_query_graph        import query_graph, llm_compare_progression

                # Step 1 — captions for both visits
                prev_caption = generate_caption(prev_path)
                curr_caption = generate_caption(curr_path)

                # ── X-ray validation (both images) ───────────────────────────
                if not is_xray_image(prev_caption):
                    flash(
                        "Invalid Previous Visit image. Please upload a chest "
                        "X-ray, CT scan, or MRI.",
                        "error"
                    )
                    return render_template("dashboard.html",
                                           analysis_type=None, open_temporal=True)

                if not is_xray_image(curr_caption):
                    flash(
                        "Invalid Current Visit image. Please upload a chest "
                        "X-ray, CT scan, or MRI.",
                        "error"
                    )
                    return render_template("dashboard.html",
                                           analysis_type=None, open_temporal=True)
                # ─────────────────────────────────────────────────────────────

                # Previous visit pipeline
                prev_triplet = extract_triplet(prev_caption, prev_report)
                save_triplet(prev_triplet)
                build_graph()
                prev_disease, prev_text, prev_conf = query_graph()

                # Current visit pipeline
                curr_triplet = extract_triplet(curr_caption, curr_report)
                save_triplet(curr_triplet)
                build_graph()
                curr_disease, curr_text, curr_conf = query_graph()

                graph_json = get_graph_json()

                # Temporal comparison — dedicated 3rd LLM call
                progression, reason = llm_compare_progression(
                    prev_triplet, curr_triplet, prev_disease, curr_disease)

                if progression == "Worsened":
                    comparison       = "Condition has Worsened"
                    comparison_color = "#f87171"
                elif progression == "Improved":
                    comparison       = "Condition has Improved"
                    comparison_color = "#4ade80"
                else:
                    comparison       = "Stable — No Significant Change"
                    comparison_color = "#fbbf24"

                session['temporal_report'] = {
                    'prev_disease': prev_disease, 'prev_conf': prev_conf,
                    'prev_caption': prev_caption, 'prev_triplet': prev_triplet,
                    'curr_disease': curr_disease, 'curr_conf': curr_conf,
                    'curr_caption': curr_caption, 'curr_triplet': curr_triplet,
                    'comparison': comparison, 'reason': reason,
                    'curr_path': curr_path, 'user_email': session['user'],
                }

                save_history(session['user'], "Temporal", curr_disease,
                             curr_triplet, curr_caption, curr_path,
                             comparison, curr_conf)

                reasoning = f"""
                <div class='mb-4'>
                    <strong>Previous Visit:</strong><br>
                    <span style='color:rgba(255,255,255,.5)'>Disease:</span> {prev_disease}
                    <span style='font-size:11px;color:rgba(255,255,255,.3);margin-left:8px'>(confidence: {prev_conf}%)</span><br>
                    <span style='color:rgba(255,255,255,.5)'>Caption:</span> {prev_caption}<br>
                    <span style='color:rgba(255,255,255,.5)'>Triplets:</span>
                    <pre style='font-size:11px;background:rgba(6,182,212,.07);color:rgba(255,255,255,.72);padding:8px;
                                border-radius:6px;white-space:pre-wrap;margin-top:4px'>{prev_triplet}</pre>
                </div>
                <div class='mb-4'>
                    <strong>Current Visit:</strong><br>
                    <span style='color:rgba(255,255,255,.5)'>Disease:</span> {curr_disease}
                    <span style='font-size:11px;color:rgba(255,255,255,.3);margin-left:8px'>(confidence: {curr_conf}%)</span><br>
                    <span style='color:rgba(255,255,255,.5)'>Caption:</span> {curr_caption}<br>
                    <span style='color:rgba(255,255,255,.5)'>Triplets:</span>
                    <pre style='font-size:11px;background:rgba(6,182,212,.07);color:rgba(255,255,255,.72);padding:8px;
                                border-radius:6px;white-space:pre-wrap;margin-top:4px'>{curr_triplet}</pre>
                </div>
                <div style='margin-top:16px;padding:16px 18px;border:1px solid rgba(6,182,212,.15);background:rgba(6,182,212,.04)'>
                    <strong>Temporal Comparison Result:</strong><br>
                    <span style='font-size:20px;font-weight:700;color:{comparison_color}'>{comparison}</span><br>
                    <span style='font-size:13px;color:rgba(255,255,255,.45);margin-top:6px;display:block'>
                        <strong>Reason:</strong> {reason}
                    </span>
                </div>
                """

            except Exception as e:
                import traceback
                curr_disease = "Temporal Analysis Error"
                curr_path    = ""
                curr_conf    = 0
                graph_json   = None
                reasoning    = f"<pre style='color:red;font-size:12px'>{traceback.format_exc()}</pre>"

            return render_template("dashboard.html",
                                   disease=curr_disease, confidence=curr_conf,
                                   reasoning=reasoning, image_path=curr_path,
                                   graph_json=graph_json,
                                   analysis_type="temporal", open_temporal=True)

    # GET — load history
    conn = sqlite3.connect("database.db")
    cur  = conn.cursor()
    cur.execute("""
        SELECT id, analysis_type, disease, triplet, image_path,
               comparison, confidence, created_at
        FROM analysis_history
        WHERE user_email = ?
        ORDER BY created_at DESC LIMIT 20
    """, (session['user'],))
    history = cur.fetchall()
    conn.close()
    return render_template('dashboard.html', history=history)

# ── PDF Download ──────────────────────────────────────────────────────────────
@app.route('/download-temporal-report')
def download_temporal_report():
    if 'user' not in session:
        return redirect('/login')
    data = session.get('temporal_report')
    if not data:
        flash("No temporal report available to download.", "error")
        return redirect('/dashboard')

    from datetime import datetime
    now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    comp = data.get('comparison', '')

    if 'Worsened' in comp:
        rc, rb, rl = '#dc2626', '#fef2f2', '#fca5a5'
    elif 'Improved' in comp:
        rc, rb, rl = '#16a34a', '#f0fdf4', '#86efac'
    else:
        rc, rb, rl = '#d97706', '#fffbeb', '#fcd34d'

    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Temporal Analysis Report</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:'Segoe UI',Arial,sans-serif;background:#fff;color:#1f2937;
     padding:40px;font-size:14px;line-height:1.7}}
.header{{border-bottom:3px solid #0f766e;padding-bottom:20px;margin-bottom:30px}}
.header h1{{font-size:26px;color:#0f766e;font-weight:700}}
.header p{{color:#6b7280;font-size:13px;margin-top:4px}}
.meta{{display:flex;gap:40px;margin-bottom:30px;background:#f9fafb;
       border:1px solid #e5e7eb;border-radius:10px;padding:16px 20px;font-size:13px}}
.meta div span{{font-weight:600;color:#374151}}
.section{{margin-bottom:24px;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden}}
.section-header{{background:#f3f4f6;padding:10px 18px;font-weight:700;font-size:13px;
                 color:#374151;text-transform:uppercase;letter-spacing:.05em}}
.section-body{{padding:16px 18px}}
.disease-badge{{display:inline-block;background:#ccfbf1;color:#0f766e;font-weight:700;
               font-size:15px;padding:6px 14px;border-radius:8px;margin-bottom:10px}}
.triplets{{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;
           padding:10px 14px;font-family:monospace;font-size:12px;
           white-space:pre-wrap;color:#374151;margin-top:8px}}
.result-box{{border:2px solid {rl};background:{rb};border-radius:12px;
             padding:20px 24px;margin-bottom:30px}}
.result-label{{font-size:11px;font-weight:700;text-transform:uppercase;
               letter-spacing:.08em;color:#6b7280;margin-bottom:6px}}
.result-value{{font-size:22px;font-weight:800;color:{rc};margin-bottom:10px}}
.reason-text{{font-size:13px;color:#374151;border-top:1px solid {rl};
              padding-top:10px;margin-top:4px}}
.footer{{border-top:1px solid #e5e7eb;padding-top:16px;margin-top:10px;
         font-size:11px;color:#9ca3af;text-align:center}}
@media print{{button{{display:none!important}}}}
</style></head><body>
<div class="header">
  <h1>Medical KG — Temporal Analysis Report</h1>
  <p>Disease–Symptom–Image Reasoning &nbsp;|&nbsp; {now}</p>
  <p>Patient / User: {data.get('user_email','—')}</p>
</div>
<div class="meta">
  <div><span>Report Type:</span> Temporal Progression</div>
  <div><span>Current Disease:</span> {data.get('curr_disease','—')}</div>
  <div><span>Confidence:</span> {data.get('curr_conf',0)}%</div>
</div>
<div class="result-box">
  <div class="result-label">Temporal Comparison Result</div>
  <div class="result-value">{comp}</div>
  <div class="reason-text"><strong>Reason:</strong> {data.get('reason','—')}</div>
</div>
<div class="section">
  <div class="section-header">Previous Visit</div>
  <div class="section-body">
    <div class="disease-badge">{data.get('prev_disease','—')}</div>
    <div style="font-style:italic;color:#4b5563;margin-bottom:6px">{data.get('prev_caption','—')}</div>
    <strong style="font-size:12px;color:#6b7280">Knowledge Triplets:</strong>
    <div class="triplets">{data.get('prev_triplet','—')}</div>
  </div>
</div>
<div class="section">
  <div class="section-header">Current Visit</div>
  <div class="section-body">
    <div class="disease-badge">{data.get('curr_disease','—')}</div>
    <div style="font-style:italic;color:#4b5563;margin-bottom:6px">{data.get('curr_caption','—')}</div>
    <strong style="font-size:12px;color:#6b7280">Knowledge Triplets:</strong>
    <div class="triplets">{data.get('curr_triplet','—')}</div>
  </div>
</div>
<div class="footer">
  Academic prototype — not for clinical diagnosis or treatment decisions.
</div>
<br>
<div style="text-align:center">
  <button onclick="window.print()"
          style="background:#0f766e;color:#fff;border:none;padding:12px 32px;
                 border-radius:8px;font-size:15px;font-weight:600;cursor:pointer">
    Save as PDF
  </button>
</div>
</body></html>"""

    response = make_response(html)
    response.headers['Content-Type'] = 'text/html; charset=utf-8'
    return response

# ── Logout ────────────────────────────────────────────────────────────────────
@app.route('/logout')
def logout():
    session.pop('user', None)
    session.pop('temporal_report', None)
    return redirect('/')

if __name__ == '__main__':
    app.run(debug=True)