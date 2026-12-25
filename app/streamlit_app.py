"""Cloud resume explorer. Keep document data in the active session only."""
import base64
import csv
import io
import sys
from html import escape
import os
import json
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
from pathlib import Path
from time import perf_counter


import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
SVM = "Calibrated SVM"
TUNED = "Fine-tuned MiniLM"
FROZEN = "Frozen MiniLM"
VIEW_VERSION = 6
sys.path.insert(0, str(ROOT))
st.set_page_config(page_title="Folio · Resume lab", page_icon="📄", layout="wide")
st.html(APP / "style.css")
st.html("""
<div class="nav">
  <div class="brand">
    <span class="mark" aria-hidden="true"></span>Folio <small>Resume classification lab</small>
  </div>
  <span class="local">Cloud demo</span>
</div>
""")


@st.cache_resource(show_spinner="Preparing the three CPU models…")
def load(svm_timestamp):
    from src.demo import models
    return models()


pipe, pairs = load((ROOT / "models/svm.joblib").stat().st_mtime_ns)
from src.demo import SAMPLES, DEMO, sample_result
from src.explain import explain_svm, contribution_percentages, highlight
from src.predict_nn import predict_document, term_deltas
from src.document_nn import EmptyDocument
from src.preprocess import clean
from src.pdf import PDFReadError, extract


def pretty(label):
    return label if label in ("HR", "BPO") else label.replace("-", " ").title()


def benchmark():
    path = ROOT / "reports/metrics.csv"
    if not path.exists():
        return
    with path.open(encoding="utf-8") as file:
        scores = list(csv.DictReader(file))
    with st.container(key="benchmark"):
        st.subheader("Cloud model benchmark", anchor=False)
        html = '<div class="bench head"><span>Model</span>'
        html += "".join(f"<span>{escape(row[''])}</span>" for row in scores) + "</div>"
        for name, label, style in [("Classical", SVM, "classic"), (TUNED, TUNED, "mini"),
                                    ("MiniLM", FROZEN, "frozen")]:
            html += f'<div class="bench {style}"><span class="model"><i class="dot"></i>{label}</span>'
            html += "".join(f"<span>{float(row[name]):.2%}</span>" for row in scores) + "</div>"
        st.html(f"<div>{html}</div>")
        st.caption("All three models were evaluated on 492 English resumes. Top 3 counts a match in any of the first three predictions.")


def landing():
    image = base64.b64encode((APP / "cover.svg").read_bytes()).decode()
    st.html(f"""
    <div class="hero">
      <div><div class="kicker">3 models &nbsp; / &nbsp; 24 categories</div>
      <h1>Explore a resume</h1>
      <p>Compare predictions from two models and see which words shaped each result.</p></div>
      <img alt="" src="data:image/svg+xml;base64,{image}">
    </div>""")
    with st.container(key="start"):
        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Upload a resume", anchor=False)
            upload = st.file_uploader("Resume PDF", type=["pdf"], label_visibility="collapsed",
                                      key=f"upload_{st.session_state.get('version', 0)}")
        with right:
            st.subheader("Try a sample", anchor=False)
            choice = st.selectbox("Synthetic example", list(SAMPLES), label_visibility="collapsed")
            if st.button("Analyze sample", type="primary", icon=":material/arrow_forward:",
                         width="stretch", key="sample"):
                return choice, None
        st.caption("Synthetic examples use precomputed MiniLM results. Uploads are processed on the cloud server. Use anonymized PDFs only, up to 10 pages and 10 MB.")
    if upload:
        return upload.name, upload.getvalue()
    benchmark()


def score(data, variant, bar):
    text = data["text"]
    if data.get("sample"):
        data["neural"][variant] = sample_result(data["sample"], variant, pipe)
        return
    model, bundle = pairs[variant]
    def encoded(done, total):
        bar.progress(50 + int(49 * done / total), text=f"{variant} · Window {done} of {total}")
    try:
        pred = predict_document(model, bundle, text, encoded)
    except EmptyDocument:
        return "No readable words found. Try a clearer scan or a text-based PDF."
    data["predictions"][variant] = pred
    data["neural"][variant] = ((variant, pipe.classes_, (pred[0], None, None)), len(pred[1].spans))
    bar.progress(100, text="Preparing comparison…")


def explain_upload(data, variant):
    model, bundle = pairs[variant]
    prediction = data["predictions"][variant]
    progress = st.progress(0, text="Checking word contributions…")
    def tick(done, total):
        progress.progress(done/total, text=f"Checking term removals · {done} of {total}")
    weights = contribution_percentages(term_deltas(model, bundle, prediction, tick))
    words = prediction[1].text.split()
    html = highlight(words, [weights[w] for w in words])
    data["neural"][variant] = ((variant, pipe.classes_, (prediction[0], weights, html)), len(prediction[1].spans))
    progress.empty()


def analyze(name, content, variant):
    start = perf_counter()
    with st.container(key="loading"):
        st.subheader("Analyzing resume", anchor=False)
        st.text(name)
        bar = st.progress(0, text="Opening PDF…")
        pages = scanned = 0

        def page(index, total, ocr):
            nonlocal pages, scanned
            pages = total
            scanned += int(ocr)
            stage = "Recognizing scanned text" if ocr else "Reading PDF"
            bar.progress(int(20 * (index-1) / total), text=f"{stage} · Page {index} of {total}")

        with st.spinner("Preparing the comparison…", show_time=True):
            sample = SAMPLES[name] if content is None else None
            if sample:
                raw = json.loads((DEMO/(sample+".json")).read_text(encoding="utf-8"))["text"]
                pages = 1
            else:
                try:
                    raw = extract(content, on_page=page)
                except PDFReadError as exc:
                    return str(exc)
            text = clean(raw)
            if not text:
                return "No readable text found. Try a clearer scan or a text-based PDF."
            if len(raw) > 40000:
                return "This demo accepts up to 40,000 extracted characters. Choose a shorter PDF."
            bar.progress(40, text="Running the calibrated SVM…")
            # The SVM filters contacts itself so ASP.NET and VB.NET survive.
            # Keep only the original MiniLM cleaning path in session text.
            data = {
                "classic": (SVM, pipe.classes_, explain_svm(pipe, raw)),
                "view_version": VIEW_VERSION, "text": text, "neural": {}, "predictions": {}, "sample":sample,
                "name": name, "pages": pages, "scanned": scanned, "words": len(text.split()),
            }
            if error := score(data, variant, bar):
                return error
            data["elapsed"] = perf_counter() - start
            st.session_state.result = data


def export_scores(models):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Model", "Rank", "Category", "Probability"])
    for title, labels, (p, _, _) in models:
        for rank, i in enumerate(p.argsort()[::-1], 1):
            writer.writerow([title, rank, labels[i], p[i]])
    return stream.getvalue()


def ranking(title, labels, result, limit):
    p = result[0]
    style = "classic" if title == SVM else "mini"
    desc = "TF-IDF · Calibrated SVM" if style == "classic" else title
    with st.container(key=style):
        color = "frozen" if title == FROZEN else style
        html = f'<div class="{color}"><div class="model"><i class="dot"></i>{desc}</div>'
        html += f'<div class="winner">{pretty(labels[p.argmax()])}<strong>{p.max():.2%}</strong></div>'
        html += f'<div class="track"><div class="fill" style="width:{p.max():.5%}"></div></div>'
        for index in p.argsort()[::-1][1:limit]:
            html += f"""<div class="line"><span>{pretty(labels[index])}</span>
                        <b>{p[index]:.2%}</b></div>
                        <div class="track"><div class="fill" style="width:{p[index]:.5%}"></div></div>"""
        st.html(html + "</div>")


def explain(title, result, query, direction, expanded):
    import pandas as pd
    _, weights, html = result
    classic = title == SVM
    st.subheader(title, anchor=False)
    st.caption("Each word’s share of the predicted category’s SVM margin before calibration. Repeated words split their share across highlights."
               if classic else "We remove every occurrence of each term across all windows. Its share reflects the change in the predicted category’s probability.")
    rows = [(w, v) for w, v in weights.items() if query in w.casefold() and
            (direction == "All" or (direction == "Supports" and v > 0) or
             (direction == "Opposes" and v < 0))]
    rows.sort(key=lambda row: abs(row[1]), reverse=True)
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["Term", "Weight"]), hide_index=True,
                     column_config={"Weight": st.column_config.NumberColumn("Contribution", format="%+.2f%%")},
                     height=260, width="stretch")
    elif classic and not weights:
        st.info("No words matched the SVM vocabulary. The displayed probabilities use only the model’s intercepts and calibration.")
    else:
        st.info("No matching terms. Try a different search or filter.")
    st.caption("Normalized words" if classic else "Full cleaned resume · All windows included")
    with st.container(height="content" if expanded else 340, border=True):
        st.html(html)


def results(data, variant):
    if variant not in data["neural"]:
        start = perf_counter()
        bar = st.progress(0, text=f"Switching to {variant}…")
        error = score(data, variant, bar)
        bar.empty()
        if error:
            st.error(error)
            return
        data["elapsed"] += perf_counter() - start
    comparison, data["windows"] = data["neural"][variant]
    models = data["models"] = [data["classic"], comparison]
    labels = [names[result[0].argmax()] for _, names, result in models]
    heading, download, reset = st.columns([2.5, 1, 1], vertical_alignment="center")
    heading.title("Model comparison", anchor=False)
    download.download_button("Export scores", export_scores(models), "category_scores.csv",
                             "text/csv", icon=":material/download:", on_click="ignore", width="stretch")
    if reset.button("New resume", icon=":material/add:", type="primary", key="reset", width="stretch"):
        del st.session_state.result
        st.session_state.version = st.session_state.get("version", 0) + 1
        st.rerun()
    ocr = f" · {data['scanned']} scanned" if data["scanned"] else ""
    st.html(f"""<div class="file"><strong>{escape(data['name'])}</strong>
    {data['pages']} page{'s' if data['pages'] != 1 else ''}{ocr} &nbsp; · &nbsp; {data['words']:,} words
    &nbsp; · &nbsp; {data['windows']} MiniLM window{'s' if data['windows'] != 1 else ''}
    &nbsp; · &nbsp; {data['elapsed']:.1f} s total</div>""")
    status, options = st.columns([2, 1], vertical_alignment="center")
    if labels[0] == labels[1]:
        status.html(f'<div class="agree">Both models predict {pretty(labels[0])}</div>')
    else:
        status.html('<div class="disagree">The models predict different categories</div>')
    limit = options.segmented_control("Show categories", [3, 5, 10, 24], default=5,
                                      format_func=lambda n: f"Top {n}" if n < 24 else "All",
                                      label_visibility="collapsed", key="limit") or 5
    for col, model in zip(st.columns(2), models):
        with col:
            ranking(*model, limit)
    st.caption("Bars show class probabilities. The two models can differ in how confident they are.")
    st.divider()
    st.header("Word contributions", anchor=False)
    if data["sample"]:
        st.caption("Synthetic example · MiniLM results and explanations were precomputed with the cloud models.")
    elif comparison[2][1] is None:
        st.caption("Predictions are ready. Explaining MiniLM takes additional time for longer documents.")
        if st.button("Calculate MiniLM word contributions", key="compute", type="primary"):
            explain_upload(data, variant)
            st.rerun()
    search, filters = st.columns([1.3, 1], vertical_alignment="center")
    query = search.text_input("Search terms", placeholder="Search both tables…", icon=":material/search:",
                              label_visibility="collapsed", key="search").strip().casefold()
    direction = filters.segmented_control("Contribution", ["All", "Supports", "Opposes"], default="All",
                                          label_visibility="collapsed", key="direction") or "All"
    st.caption("Each table shows relative influence. Ignoring signs, the full table totals 100% before rounding. Filtering keeps the original percentages.")
    st.caption("Green (+) supports the prediction. Orange (−) opposes it. Hover over a word for its percentage.")
    expanded = st.toggle("Expand resume text", key="expand_text")
    for col, (title, _, result) in zip(st.columns(2), models):
        with col:
            if result[1] is None:
                st.subheader(title, anchor=False)
                st.caption("Full cleaned text · Calculate MiniLM contributions to add highlights.")
                with st.container(height="content" if expanded else 340, border=True):
                    st.text(data["text"])
            else:
                explain(title, result, query, direction, expanded)


if "result" in st.session_state and st.session_state.result.get("view_version") != VIEW_VERSION:
    del st.session_state.result
    st.session_state.version = st.session_state.get("version", 0) + 1

variant = st.radio("Compare the calibrated SVM with", [TUNED, FROZEN], horizontal=True,
                   key="neural_choice", help="Fine-tuned MiniLM adapts the encoder to resumes. Frozen MiniLM keeps the original encoder and trains only a classifier.")
if "result" in st.session_state:
    results(st.session_state.result, variant)
else:
    if message := st.session_state.pop("problem", None):
        st.error(message)
    space = st.empty()
    with space.container():
        request = landing()
    if request:
        space.empty()
        with space.container():
            error = analyze(*request, variant)
        if error:
            st.session_state.problem = error
            st.session_state.version = st.session_state.get("version", 0) + 1
        st.rerun()
st.caption("For document exploration only. Never use these results to make hiring decisions.")
