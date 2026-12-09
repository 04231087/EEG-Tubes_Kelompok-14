"""EEG Eye-State Intelligent Monitoring — Dashboard Streamlit (Kelompok 14)

Pipeline: UCI EEG Eye State -> preprocessing -> GA (seleksi channel) -> PSO (hyperparameter)
          -> LSTM -> Fuzzy Mamdani.
Semua angka dibaca dari folder `artifacts/` (isi ZIP hasil notebook Colab).
"""
import glob
import html
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from fuzzy import IN_MF, OUT_MF, OUT_NAMES, RULES, U, fuzzy_infer, rolling_ratio
from pipeline import FEATURES, FS, TARGET, load_json, predict, split_segments

BASE = Path(__file__).parent
KEY_FILES = ["final_config.json", "model_A_baseline.json", "final_model.keras", "eeg_eye_state.csv"]


def find_artifacts():
    """Cari folder hasil notebook di mana pun dalam repo: artifacts/, root, subfolder, atau di dalam file .zip."""
    if os.environ.get("EEG_ARTIFACTS"):
        return Path(os.environ["EEG_ARTIFACTS"]), "EEG_ARTIFACTS"
    for cand in [BASE / "artifacts", BASE]:
        if any((cand / k).exists() for k in KEY_FILES):
            return cand, "folder"
    skip = (".git", ".venv", "venv", "__pycache__", "site-packages")
    for k in KEY_FILES:
        hits = sorted((p for p in BASE.rglob(k) if not any(s in p.parts for s in skip)), key=lambda p: len(p.parts))
        if hits:
            return hits[0].parent, "folder"
    import tempfile
    import zipfile
    for z in sorted(BASE.rglob("*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                if any(n.endswith(tuple(KEY_FILES)) for n in zf.namelist()):
                    dest = Path(tempfile.gettempdir()) / f"eeg_art_{z.stem}"
                    if not dest.exists():
                        zf.extractall(dest)
                    for k in KEY_FILES:
                        hits = sorted(dest.rglob(k), key=lambda p: len(p.parts))
                        if hits:
                            return hits[0].parent, f"zip: {z.relative_to(BASE)}"
        except zipfile.BadZipFile:
            continue
    return BASE / "artifacts", "tidak ditemukan"


ART, ART_SRC = find_artifacts()
STATE_COLOR = {"Awake": "#10b981", "Transition": "#f59e0b", "Drowsiness Indication": "#ef4444"}
STATE_ICON = {"Awake": "😊", "Transition": "😐", "Drowsiness Indication": "😴"}
PALETTE = ["#0f766e", "#6366f1", "#f59e0b", "#ef4444", "#0ea5e9", "#a855f7"]
MODEL_FILES = {
    "A Baseline LSTM": "model_A_baseline.json",
    "B GA + LSTM": "model_B_ga.json",
    "C PSO + LSTM": "model_C_pso.json",
    "D GA + PSO + LSTM": "model_D_ga_pso.json",
}
# posisi elektroda Emotiv (sistem 10-20, tampak atas, hidung di atas)
ELECTRODES = {"AF3": (-.27, .78), "AF4": (.27, .78), "F7": (-.68, .52), "F8": (.68, .52), "F3": (-.36, .5),
              "F4": (.36, .5), "FC5": (-.58, .22), "FC6": (.58, .22), "T7": (-.88, 0), "T8": (.88, 0),
              "P7": (-.68, -.52), "P8": (.68, -.52), "O1": (-.27, -.84), "O2": (.27, -.84)}

st.set_page_config(page_title="EEG Eye-State Monitoring", page_icon="🧠", layout="wide")

# ----------------------------------------------------------------- gaya visual
pio.templates["eeg"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1e293b"),
    colorway=PALETTE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"), yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
    title=dict(font=dict(size=15, color="#0f172a")), margin=dict(l=10, r=10, t=48, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12), legend=dict(bgcolor="rgba(0,0,0,0)")))
pio.templates.default = "plotly_white+eeg"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Inter', 'Segoe UI', sans-serif; }
.block-container { padding-top: 2.8rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.02em; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #134e4a 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] [data-baseweb="radio"] div:first-child { border-color: #5eead4 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 12px; }
.hero { background: linear-gradient(120deg, #0f766e 0%, #0e7490 45%, #4f46e5 100%); color: #fff;
        border-radius: 18px; padding: 26px 30px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(15,118,110,.25); }
.hero h1 { color: #fff; font-size: 2rem; font-weight: 800; margin: 0 0 6px 0; padding: 0; }
.hero p { color: rgba(255,255,255,.88); margin: 0; font-size: 1rem; }
.hero .tag { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
             padding: 3px 10px; border-radius: 999px; font-size: .78rem; margin-right: 6px; margin-bottom: 10px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 6px 0 18px; }
.kpi { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 16px 18px;
       box-shadow: 0 1px 3px rgba(15,23,42,.06); position: relative; overflow: hidden; }
.kpi:before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--c, #0f766e); }
.kpi .lbl { font-size: .78rem; color: #64748b; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
.kpi .val { font-size: 1.75rem; font-weight: 800; color: #0f172a; margin-top: 4px; line-height: 1.15; }
.kpi .sub { font-size: .82rem; color: #64748b; margin-top: 4px; }
.sec { display: flex; align-items: baseline; gap: 10px; margin: 22px 0 6px; }
.sec .t { font-size: 1.2rem; font-weight: 700; color: #0f172a; }
.sec span { color: #64748b; font-size: .9rem; }
.pipe { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 14px; }
.pipe .step { background: #f0fdfa; border: 1px solid #99f6e4; color: #115e59; padding: 8px 14px; border-radius: 12px;
              font-weight: 600; font-size: .88rem; }
.pipe .arr { color: #94a3b8; font-weight: 700; }
.status { border-radius: 16px; padding: 18px 20px; color: #fff; box-shadow: 0 6px 18px rgba(0,0,0,.12); }
.status .s1 { font-size: .8rem; opacity: .9; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.status .s2 { font-size: 1.6rem; font-weight: 800; margin-top: 2px; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600; color: #fff; }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; }
.foot { color: #94a3b8; font-size: .8rem; text-align: center; margin-top: 30px; }
</style>
""", unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def hero(title, subtitle, tags=()):
    t = "".join(f"<span class='tag'>{esc(x)}</span>" for x in tags)
    st.markdown(f"<div class='hero'>{t}<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>", unsafe_allow_html=True)


def kpis(items):
    """items: list of (label, value, sub, color)."""
    cards = "".join(f"<div class='kpi' style='--c:{c}'><div class='lbl'>{esc(l)}</div><div class='val'>{esc(v)}</div>"
                    f"<div class='sub'>{esc(s)}</div></div>" for l, v, s, c in items)
    st.markdown(f"<div class='kpis'>{cards}</div>", unsafe_allow_html=True)


def section(title, subtitle=""):
    st.markdown(f"<div class='sec'><div class='t'>{esc(title)}</div><span>{esc(subtitle)}</span></div>", unsafe_allow_html=True)


def status_card(status, score):
    c = STATE_COLOR[status]
    st.markdown(f"<div class='status' style='background:linear-gradient(135deg,{c},{c}cc)'>"
                f"<div class='s1'>Status saat ini</div><div class='s2'>{STATE_ICON[status]} {esc(status)}</div>"
                f"<div class='s1' style='margin-top:6px'>Skor fuzzy {score:.1f} / 100</div></div>", unsafe_allow_html=True)


def gauge(score, height=230):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=float(score), number=dict(suffix=" / 100", font=dict(size=24)),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=1), bar=dict(color="#0f172a", thickness=0.25),
                   steps=[dict(range=[0, 35], color="#d1fae5"), dict(range=[35, 65], color="#fef3c7"),
                          dict(range=[65, 100], color="#fee2e2")])))
    fig.update_layout(height=height, margin=dict(l=40, r=40, t=30, b=20))
    return fig


def head_map(selected):
    """Peta kulit kepala tampak atas: channel terpilih diberi warna."""
    th = np.linspace(0, 2 * np.pi, 200)
    fig = go.Figure()
    fig.add_scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#94a3b8", width=2), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[-.12, 0, .12], y=[.99, 1.13, .99], mode="lines", line=dict(color="#94a3b8", width=2), hoverinfo="skip", showlegend=False)
    for side in (-1, 1):
        fig.add_scatter(x=[side * 1.0, side * 1.07, side * 1.07, side * 1.0], y=[.15, .1, -.1, -.15], mode="lines",
                        line=dict(color="#94a3b8", width=2), hoverinfo="skip", showlegend=False)
    for on, name, color in [(True, "Dipakai model", "#0f766e"), (False, "Dieliminasi", "#cbd5e1")]:
        ch = [c for c in FEATURES if (c in selected) == on]
        fig.add_scatter(x=[ELECTRODES[c][0] for c in ch], y=[ELECTRODES[c][1] for c in ch], mode="markers+text",
                        text=ch, textposition="middle center", name=name,
                        textfont=dict(color="white" if on else "#475569", size=11),
                        marker=dict(size=40, color=color, line=dict(color="white", width=2)),
                        hovertemplate="%{text}<extra>" + name + "</extra>")
    fig.update_layout(height=380, showlegend=True, legend=dict(orientation="h", y=-0.04, x=0.5, xanchor="center"),
                      xaxis=dict(visible=False, range=[-1.25, 1.25]),
                      yaxis=dict(visible=False, range=[-1.2, 1.25], scaleanchor="x"), margin=dict(l=0, r=0, t=10, b=0))
    return fig


# ----------------------------------------------------------------- loaders
@st.cache_data
def J(name):
    return load_json(ART / name)


@st.cache_data
def runs(pattern):
    return [load_json(p) for p in sorted(glob.glob(str(ART / pattern)))]


@st.cache_data
def dataset():
    p = ART / "eeg_eye_state.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource
def model():
    p = ART / "final_model.keras"
    if not p.exists():
        return None
    from tensorflow import keras  # import lambat -> hanya saat dibutuhkan
    return keras.models.load_model(p)


def metric_stats(res):
    out = {}
    for k in ["accuracy", "precision", "recall", "f1"]:
        v = [r[k] for r in res]
        out[k] = (float(np.mean(v)), float(np.std(v)))
    return out


def need(*files):
    missing = [f for f in files if not (ART / f).exists()]
    if missing:
        st.warning("File berikut belum ada di folder `artifacts/`: " + ", ".join(f"`{m}`" for m in missing)
                   + ". Salin isi ZIP hasil notebook ke folder tersebut.")
        return False
    return True


# ----------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🧠 EEG Eye-State")
st.sidebar.caption("Kelompok 14 · GA + PSO + LSTM + Fuzzy")
PAGES = ["🏠 Ringkasan", "📡 Monitoring", "🎛️ Simulator Fuzzy", "📊 Perbandingan Model", "🧬 Optimasi GA & PSO", "🔍 EDA"]
page = st.sidebar.radio("Halaman", PAGES, label_visibility="collapsed").split(" ", 1)[1]
cfg = J("final_config.json")
info = J("run_info.json") or {}
SPLIT = dict(mode=info.get("split_mode", "kronologis"), n_blocks=info.get("n_blocks", 10))
st.sidebar.markdown("---")
with st.sidebar.expander("Status artefak", expanded=ART_SRC == "tidak ditemukan"):
    try:
        st.caption(f"Folder dibaca: `{ART.relative_to(BASE) if ART.is_relative_to(BASE) else ART}` ({ART_SRC})")
    except Exception:
        st.caption(f"Folder dibaca: `{ART}`")
    if ART_SRC == "tidak ditemukan":
        top = sorted(p.name + ("/" if p.is_dir() else "") for p in BASE.iterdir() if not p.name.startswith("."))
        st.caption("Isi repo yang terlihat oleh app: " + ", ".join(top))
    for f in ["final_model.keras", "final_config.json", "preprocessor.json", "eeg_eye_state.csv",
              *MODEL_FILES.values(), "model_E_fuzzy.json"]:
        st.write(("✅ " if (ART / f).exists() else "❌ ") + f)
st.sidebar.caption("⚠️ Untuk riset/edukasi, bukan alat diagnosis medis.")


# ================================================================= RINGKASAN
if page == "Ringkasan":
    hero("EEG Eye-State Intelligent Monitoring",
         "Deteksi mata terbuka/tertutup dari sinyal EEG 14 channel, lalu diterjemahkan menjadi status kewaspadaan.",
         ["Dataset UCI EEG Eye State", "Kelompok 14"])
    st.markdown("<div class='pipe'>" + "<span class='arr'>→</span>".join(
        f"<span class='step'>{s}</span>" for s in
        ["📥 Data EEG", "🧹 Preprocessing", "🧬 GA · seleksi channel", "🐝 PSO · hyperparameter", "🔁 LSTM", "🎛️ Fuzzy Mamdani"])
        + "</div>", unsafe_allow_html=True)

    res = {k: J(v) for k, v in MODEL_FILES.items() if J(v)}
    items = []
    if cfg:
        items += [("Channel terpilih", f"{len(cfg['features'])} / 14", "hasil seleksi GA", "#0f766e"),
                  ("Jendela · unit LSTM", f"{cfg['seq_len']} · {cfg['units']}", "hasil optimasi PSO", "#6366f1"),
                  ("Dropout · learning rate", f"{cfg['dropout']} · {cfg['lr']:.1e}", "hasil optimasi PSO", "#0ea5e9")]
    if res:
        best = max(res, key=lambda k: metric_stats(res[k])["f1"][0])
        items.append(("F1 test terbaik", f"{metric_stats(res[best])['f1'][0]:.4f}", best, "#f59e0b"))
    if items:
        kpis(items)
    if res:
        if info:
            st.caption(f"Run: MODE={info.get('mode')} · {info.get('n_runs')} seed · split {info.get('split_mode')} · "
                       f"TensorFlow {info.get('tf_version')} · {info.get('finished_at', '')}")
        n_runs = {len(v) for v in res.values()}
        if info.get("mode") == "QUICK" or n_runs == {1}:
            st.warning("Hasil model hanya berisi **1 seed** — kemungkinan dari `MODE=\"QUICK\"`. "
                       "Jalankan ulang notebook dengan `MODE=\"FULL\"` untuk angka laporan.")

    c1, c2 = st.columns([1, 1.15])
    if cfg:
        with c1:
            section("Channel EEG", "posisi elektroda, tampak atas")
            st.plotly_chart(head_map(set(cfg["features"])), width="stretch")
    df = dataset()
    with c2:
        if df is not None:
            parts = {k: pd.concat(v) for k, v in split_segments(df, **SPLIT).items()}
            section(f"Split {SPLIT['mode']} 70 / 15 / 15", "proporsi mata tertutup per split")
            sp = pd.DataFrame([{"Split": k, "Sampel": len(v), "Mata tertutup": v[TARGET].mean()} for k, v in parts.items()])
            fig = go.Figure()
            fig.add_bar(x=sp.Split, y=sp["Mata tertutup"], marker_color=["#0f766e", "#0ea5e9", "#f59e0b"],
                        text=[f"{x:.1%}" for x in sp["Mata tertutup"]], textposition="outside",
                        customdata=sp.Sampel, hovertemplate="%{x}: %{y:.1%} dari %{customdata:,} sampel<extra></extra>")
            fig.update_layout(height=330, yaxis=dict(tickformat=".0%", range=[0, max(.7, sp["Mata tertutup"].max() + .1)]))
            st.plotly_chart(fig, width="stretch")
            r_tr, r_te = parts["train"][TARGET].mean(), parts["test"][TARGET].mean()
            if abs(r_tr - r_te) > 0.2:
                st.info(f"Proporsi mata tertutup di test ({r_te:.1%}) jauh berbeda dari train ({r_tr:.1%}); "
                        "ini menjelaskan mengapa metrik test jauh di bawah metrik validasi.")
        elif res:
            section("F1 test per model")
            f1 = pd.DataFrame({"Model": list(res), "F1": [metric_stats(v)["f1"][0] for v in res.values()]})
            fig = px.bar(f1, x="F1", y="Model", orientation="h", text_auto=".3f", color="Model",
                         color_discrete_sequence=PALETTE)
            fig.update_layout(height=330, showlegend=False, yaxis_title=None)
            st.plotly_chart(fig, width="stretch")


# ================================================================= MONITORING
elif page == "Monitoring":
    hero("Monitoring Eye-State", "LSTM memprediksi peluang mata tertutup; fuzzy mengubahnya menjadi status kewaspadaan.",
         ["Playback rekaman", "Model final GA + PSO + LSTM"])
    if not need("final_model.keras", "final_config.json", "preprocessor.json"):
        st.stop()
    prep = J("preprocessor.json")
    src = st.segmented_control("Sumber data", ["Split test dataset", "Seluruh dataset", "Upload CSV"],
                               default="Split test dataset") or "Split test dataset"
    df = None
    if src == "Upload CSV":
        st.caption("CSV berisi 14 kolom channel: " + ", ".join(FEATURES) + f" (kolom `{TARGET}` opsional).")
        up = st.file_uploader("Pilih file CSV", type="csv")
        if up:
            df = pd.read_csv(up)
            if df.shape[1] in (14, 15) and not set(FEATURES).issubset(df.columns):
                df.columns = (FEATURES + [TARGET])[:df.shape[1]]
            if not set(FEATURES).issubset(df.columns):
                st.error("Kolom channel tidak lengkap."); st.stop()
    else:
        full = dataset()
        if full is None:
            need("eeg_eye_state.csv"); st.stop()
        df = split_segments(full, **SPLIT)["test"] if src == "Split test dataset" else [full]
    if df is None:
        st.stop()

    window = st.sidebar.slider("Jendela closed_ratio (sampel)", 32, 512, 128, 32,
                               help="128 sampel ≈ 1 detik (128 Hz), sama seperti notebook.")

    @st.cache_data(show_spinner="Menjalankan LSTM…")
    def run(df_, w):
        out = predict(model(), df_, prep, cfg)
        out["closed_ratio"] = rolling_ratio(out["pred"].values, w)
        out["score"], out["status"] = fuzzy_infer(out["p_closed"].values, out["closed_ratio"].values)
        return out

    out = run(df, window)
    out["t_sec"] = np.arange(len(out)) / FS

    cpos, cplay = st.columns([5, 1])
    pos = cpos.slider("Posisi waktu (detik)", 0.0, float(out["t_sec"].iloc[-1]), float(out["t_sec"].iloc[-1]), 1 / FS)
    cplay.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    play = cplay.button("▶ Putar", width="stretch")
    live = st.empty()

    def render(i):
        r = out.iloc[i]
        with live.container():
            a, b, c = st.columns([1.1, 1.3, 2.1])
            with a:
                status_card(r.status, r.score)
                kpis([("p_closed", f"{r.p_closed:.3f}", "peluang mata tertutup", "#6366f1"),
                      ("closed_ratio", f"{r.closed_ratio:.3f}", f"rasio {window} sampel terakhir", "#0ea5e9")])
            b.plotly_chart(gauge(r.score, 270), width="stretch", key=f"g_{i}")
            lo = max(0, i - 10 * FS)
            seg = out.iloc[lo:i + 1]
            fig = go.Figure()
            for s, (y0, y1) in {"Awake": (0, 35), "Transition": (35, 65), "Drowsiness Indication": (65, 100)}.items():
                fig.add_hrect(y0=y0, y1=y1, fillcolor=STATE_COLOR[s], opacity=0.08, line_width=0)
            fig.add_scatter(x=seg.t_sec, y=seg.score, name="Skor fuzzy", line=dict(color="#0f172a", width=2.5))
            fig.add_scatter(x=seg.t_sec, y=seg.p_closed * 100, name="p_closed ×100", line=dict(color="#6366f1", width=1))
            if "y" in seg:
                fig.add_scatter(x=seg.t_sec, y=seg.y * 100, name="Label asli", line=dict(color="#94a3b8", dash="dot", width=1))
            fig.update_layout(height=300, yaxis_range=[0, 100], xaxis_title="detik", title="10 detik terakhir",
                              legend=dict(orientation="h", y=-0.3))
            c.plotly_chart(fig, width="stretch", key=f"live_{i}")

    i0 = min(int(np.searchsorted(out["t_sec"].values, pos)), len(out) - 1)
    if play:
        for i in range(i0, len(out), FS // 4):
            render(i); time.sleep(0.15)
    else:
        render(i0)

    section("Ringkasan seluruh rekaman")
    c1, c2 = st.columns([2.2, 1])
    fig = go.Figure()
    for s in OUT_NAMES:
        d = out[out.status == s]
        fig.add_scatter(x=d.t_sec, y=d.score, mode="markers", name=s, marker=dict(size=4, color=STATE_COLOR[s]))
    fig.update_layout(height=320, xaxis_title="detik", yaxis_title="skor fuzzy", legend=dict(orientation="h", y=-0.25))
    c1.plotly_chart(fig, width="stretch")
    dist = out["status"].value_counts().reindex(OUT_NAMES, fill_value=0)
    fig = go.Figure(go.Pie(labels=dist.index, values=dist.values, hole=.62,
                           marker=dict(colors=[STATE_COLOR[s] for s in dist.index])))
    fig.update_layout(height=320, showlegend=True, legend=dict(orientation="h", y=-0.1),
                      annotations=[dict(text=f"{len(out):,}<br>langkah", showarrow=False, font=dict(size=14))])
    c2.plotly_chart(fig, width="stretch")
    if "y" in out:
        from sklearn.metrics import accuracy_score, f1_score
        kpis([("Akurasi LSTM", f"{accuracy_score(out.y, out.pred):.3f}", "terhadap label asli", "#0f766e"),
              ("F1 kelas tertutup", f"{f1_score(out.y, out.pred, zero_division=0):.3f}", "terhadap label asli", "#6366f1"),
              ("Mata tertutup (asli)", f"{out.y.mean():.1%}", "dari seluruh langkah", "#f59e0b")])
        st.dataframe(out.groupby("status")["y"].agg(["count", "mean"]).rename(
            columns={"count": "jumlah", "mean": "rasio closed asli"}).reindex(OUT_NAMES), width="stretch")
    st.download_button("⬇ Unduh hasil (CSV)", out.to_csv(index=False), "hasil_monitoring.csv", "text/csv")


# ================================================================= FUZZY
elif page == "Simulator Fuzzy":
    hero("Simulator Fuzzy Mamdani", "Geser input untuk melihat aturan yang aktif, agregasi output, dan skor centroid.",
         ["AND = min", "agregasi = max", "defuzzifikasi = centroid"])
    c = st.columns(2)
    p = c[0].slider("p_closed (probabilitas LSTM)", 0.0, 1.0, 0.5, 0.01)
    r = c[1].slider("closed_ratio (±1 detik terakhir)", 0.0, 1.0, 0.5, 0.01)
    score, label, det = fuzzy_infer(p, r, return_details=True)
    a, b = st.columns([1, 1.4])
    with a:
        status_card(label[0], score[0])
    b.plotly_chart(gauge(score[0], 250), width="stretch")

    c1, c2 = st.columns(2)
    xx = np.linspace(0, 1, 201)
    fig = go.Figure()
    for (name, f), col in zip(IN_MF.items(), ["#10b981", "#f59e0b", "#ef4444"]):
        fig.add_scatter(x=xx, y=f(xx), name=name, line=dict(color=col, width=2.5))
    fig.add_vline(x=p, line_dash="dash", line_color="#0f172a", annotation_text="p_closed", annotation_position="top left")
    fig.add_vline(x=r, line_dash="dot", line_color="#6366f1", annotation_text="closed_ratio", annotation_position="bottom right")
    fig.update_layout(title="Fungsi keanggotaan input", height=320, legend=dict(orientation="h", y=-0.2))
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    for name, mf in OUT_MF.items():
        fig.add_scatter(x=U, y=mf, name=name, line=dict(color=STATE_COLOR[name], width=1.5))
    fig.add_scatter(x=U, y=det["aggregated"][0], fill="tozeroy", name="Agregasi",
                    line=dict(color="#0f172a", width=2), fillcolor="rgba(15,23,42,.18)")
    fig.add_vline(x=score[0], line_dash="dash", annotation_text=f"centroid {score[0]:.1f}")
    fig.update_layout(title="Output & agregasi", height=320, legend=dict(orientation="h", y=-0.2))
    c2.plotly_chart(fig, width="stretch")

    section("Basis aturan", "9 aturan, kekuatan = min(μ input)")
    st.dataframe(pd.DataFrame([{"IF p_closed": a_, "AND closed_ratio": b_, "THEN": o, "Kekuatan": float(w)}
                               for (a_, b_, o), w in zip(RULES, det["rule_strength"][0])]),
                 column_config={"Kekuatan": st.column_config.ProgressColumn("Kekuatan", min_value=0, max_value=1, format="%.3f")},
                 hide_index=True, width="stretch")
    resE = J("model_E_fuzzy.json")
    if resE:
        section("Model E pada data test", "dari notebook")
        d = pd.DataFrame({"Status": OUT_NAMES,
                          "Jumlah": [resE["state_distribution"].get(s, 0) for s in OUT_NAMES],
                          "Rasio closed asli": [resE["true_closed_ratio_per_state"].get(s) for s in OUT_NAMES]})
        fig = go.Figure(go.Bar(x=d.Jumlah, y=d.Status, orientation="h", marker_color=[STATE_COLOR[s] for s in d.Status],
                               text=[f"{j:,} sampel · tertutup asli {r_:.1%}" if r_ is not None else f"{j:,}"
                                     for j, r_ in zip(d.Jumlah, d["Rasio closed asli"])], textposition="auto"))
        fig.update_layout(height=230, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")


# ================================================================= MODEL
elif page == "Perbandingan Model":
    hero("Perbandingan Model A–E", "Metrik kelas mata tertutup pada data test yang sama.",
         ["A Baseline", "B GA", "C PSO", "D GA + PSO", "E + Fuzzy"])
    res = {k: J(v) for k, v in MODEL_FILES.items() if J(v)}
    if not res:
        need(*MODEL_FILES.values()); st.stop()
    rows = []
    for name, rr in res.items():
        s = metric_stats(rr)
        rows.append({"Model": name, "n seed": len(rr), **{k: m for k, (m, sd) in s.items()},
                     **{k + " std": sd for k, (m, sd) in s.items()},
                     "val F1": float(np.mean([x.get("val_f1", np.nan) for x in rr]))})
    if "D GA + PSO + LSTM" in res:
        e = dict(rows[-1]); e["Model"] = "E GA + PSO + LSTM + Fuzzy*"; rows.append(e)
    tbl = pd.DataFrame(rows)
    best = tbl.iloc[:4].sort_values("f1", ascending=False).iloc[0]
    kpis([("F1 terbaik", f"{best.f1:.4f}", best.Model, "#0f766e"),
          ("Accuracy terbaik", f"{tbl.accuracy.max():.4f}", tbl.loc[tbl.accuracy.idxmax(), "Model"], "#6366f1"),
          ("Recall terbaik", f"{tbl.recall.max():.4f}", tbl.loc[tbl.recall.idxmax(), "Model"], "#f59e0b"),
          ("Seed per model", f"{int(tbl['n seed'].max())}", "jumlah ulangan", "#0ea5e9")])

    metric = st.segmented_control("Metrik", ["f1", "accuracy", "precision", "recall"], default="f1") or "f1"
    c1, c2 = st.columns([1.3, 1])
    sub = tbl.iloc[:4]
    fig = go.Figure(go.Bar(x=sub[metric], y=sub.Model, orientation="h", error_x=dict(array=sub[metric + " std"]),
                           marker_color=PALETTE[:4], text=[f"{v:.4f}" for v in sub[metric]], textposition="inside",
                           insidetextanchor="start", textfont=dict(color="white")))
    fig.update_layout(title=f"{metric} test (mean ± std)", height=340, yaxis=dict(autorange="reversed"))
    c1.plotly_chart(fig, width="stretch")
    rad = go.Figure()
    for (_, rw), col in zip(sub.iterrows(), PALETTE):
        rad.add_scatterpolar(r=[rw.accuracy, rw.precision, rw.recall, rw.f1, rw.accuracy],
                             theta=["Accuracy", "Precision", "Recall", "F1", "Accuracy"], name=rw.Model,
                             line=dict(color=col), fill="toself", opacity=.35)
    rad.update_layout(title="Profil metrik", height=340, polar=dict(radialaxis=dict(range=[0, 1])),
                      legend=dict(orientation="h", y=-0.15))
    c2.plotly_chart(rad, width="stretch")

    st.dataframe(tbl[["Model", "n seed", "accuracy", "precision", "recall", "f1", "val F1"]],
                 column_config={k: st.column_config.ProgressColumn(k, min_value=0, max_value=1, format="%.4f")
                                for k in ["accuracy", "precision", "recall", "f1", "val F1"]},
                 hide_index=True, width="stretch")
    st.caption("*Fuzzy tidak mengubah prediksi biner LSTM, sehingga metrik E = D; fuzzy menambah status interpretatif.")

    pick = st.selectbox("Detail model (seed 0)", list(res), index=len(res) - 1)
    r0 = res[pick][0]
    c3, c4, c5 = st.columns(3)
    if "confusion_matrix" in r0:
        cm = np.array(r0["confusion_matrix"])
        c3.plotly_chart(px.imshow(cm, text_auto=True, x=["open", "closed"], y=["open", "closed"],
                                  labels=dict(x="prediksi", y="aktual"), color_continuous_scale="Teal",
                                  title="Confusion matrix").update_layout(height=300, coloraxis_showscale=False),
                        width="stretch")
    h = r0.get("history")
    if h:
        c4.plotly_chart(px.line(pd.DataFrame({"train": h["loss"], "val": h["val_loss"]}), title="Loss", markers=True)
                        .update_layout(height=300, xaxis_title="epoch", legend_title=None), width="stretch")
        c5.plotly_chart(px.line(pd.DataFrame({"train": h["accuracy"], "val": h["val_accuracy"]}), title="Accuracy",
                                markers=True).update_layout(height=300, xaxis_title="epoch", legend_title=None),
                        width="stretch")


# ================================================================= GA & PSO
elif page == "Optimasi GA & PSO":
    hero("Optimasi GA & PSO", "GA memilih channel, PSO mencari hyperparameter LSTM.",
         ["GA: kromosom 14 bit", "PSO: seq_len · units · dropout · lr"])
    ga = runs("ga_run_*.json")
    t1, t2 = st.tabs(["🧬 Genetic Algorithm", "🐝 Particle Swarm Optimization"])
    with t1:
        if not ga:
            need("ga_run_0.json")
        else:
            best = max(ga, key=lambda r: r["best_fitness"])
            fits = [r["best_fitness"] for r in ga]
            kpis([("Fitness terbaik", f"{best['best_fitness']:.4f}", f"seed {best['seed']}", "#0f766e"),
                  ("Rata-rata ± std", f"{np.mean(fits):.4f}", f"± {np.std(fits):.4f} dari {len(ga)} run", "#6366f1"),
                  ("Channel run terbaik", f"{sum(best['best_chromosome'])} / 14", "fitness = F1 val − α·n/14", "#f59e0b")])
            H = pd.concat([pd.DataFrame(r["history"]).assign(seed=f"seed {r['seed']}") for r in ga])
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.line(H, x="gen", y="best", color="seed", markers=True, title="Best fitness per generasi")
                            .update_layout(height=340, legend_title=None), width="stretch")
            c2.plotly_chart(px.line(H, x="gen", y="mean", color="seed", markers=True, title="Mean fitness populasi")
                            .update_layout(height=340, legend_title=None), width="stretch")
            freq = np.sum([r["best_chromosome"] for r in ga], axis=0)
            c3, c4 = st.columns([1, 1.3])
            with c3:
                section("Channel run terbaik")
                st.plotly_chart(head_map({FEATURES[i] for i, b in enumerate(best["best_chromosome"]) if b}), width="stretch")
            fq = pd.DataFrame({"Channel": FEATURES, "Dipilih": freq,
                               "Run terbaik": ["terpilih" if b else "dieliminasi" for b in best["best_chromosome"]]})
            c4.plotly_chart(px.bar(fq.sort_values("Dipilih"), x="Dipilih", y="Channel", orientation="h", color="Run terbaik",
                                   color_discrete_map={"terpilih": "#0f766e", "dieliminasi": "#cbd5e1"},
                                   title=f"Berapa kali tiap channel terpilih ({len(ga)} run)")
                            .update_layout(height=420, legend_title=None), width="stretch")
            st.dataframe(pd.DataFrame([{"seed": r["seed"], "best fitness": round(r["best_fitness"], 4),
                                        "n fitur": sum(r["best_chromosome"]),
                                        "kromosom": "".join(map(str, r["best_chromosome"])),
                                        "evaluasi unik": r.get("n_evals", "–"),
                                        "waktu (s)": round(r["time_sec"], 1) if "time_sec" in r else "–"} for r in ga]),
                         hide_index=True, width="stretch")
    with t2:
        for tag, title in [("C", "Model C — PSO, 14 channel"), ("D", "Model D — PSO pada channel GA")]:
            pr = runs(f"pso_{tag}_run_*.json")
            section(title)
            if not pr:
                need(f"pso_{tag}_run_0.json"); continue
            b_ = max(pr, key=lambda r: r["best_fitness"])["best_params"]
            kpis([("seq_len", b_["seq_len"], "panjang jendela", "#0f766e"), ("units", b_["units"], "neuron LSTM", "#6366f1"),
                  ("dropout", b_["dropout"], "laju dropout", "#0ea5e9"), ("learning rate", f"{b_['lr']:.1e}", "Adam", "#f59e0b")])
            H = pd.concat([pd.DataFrame(r["history"]).assign(seed=f"seed {r['seed']}") for r in pr])
            c1, c2 = st.columns([3, 2])
            c1.plotly_chart(px.line(H, x="iter", y="gbest", color="seed", markers=True, title="Global best per iterasi")
                            .update_layout(height=300, legend_title=None), width="stretch", key=f"pso_{tag}")
            c2.dataframe(pd.DataFrame([{"seed": r["seed"], "fitness": round(r["best_fitness"], 4), **r["best_params"]}
                                       for r in pr]), hide_index=True, width="stretch")


# ================================================================= EDA
elif page == "EDA":
    hero("Eksplorasi Data", "Sinyal EEG 14 channel dengan label mata terbuka/tertutup.", ["UCI EEG Eye State"])
    df = dataset()
    if df is None:
        need("eeg_eye_state.csv"); st.stop()
    kpis([("Sampel", f"{len(df):,}", "baris data", "#0f766e"), ("Durasi", f"{len(df) / FS:.0f} detik", "≈128 Hz", "#6366f1"),
          ("Channel", "14", "headset Emotiv EPOC", "#0ea5e9"), ("Mata tertutup", f"{df[TARGET].mean():.1%}", "seluruh data", "#f59e0b")])
    ch = st.multiselect("Channel", FEATURES, default=["O1", "O2", "P7", "P8"])
    a, b = st.slider("Rentang sampel", 0, len(df), (0, min(3000, len(df))), 100)
    seg = df.iloc[a:b]
    if ch:
        clip_med = seg[ch].clip(seg[ch].quantile(.01), seg[ch].quantile(.99), axis=1)
        t = np.arange(a, b) / FS
        fig = go.Figure()
        closed = seg[TARGET].values.astype(bool)
        if closed.any():
            edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
            for s0, s1 in zip(edges[::2], edges[1::2]):
                fig.add_vrect(x0=t[s0], x1=t[min(s1, len(t) - 1)], fillcolor="#f59e0b", opacity=0.12, line_width=0)
        for c_, col in zip(ch, PALETTE * 3):
            fig.add_scatter(x=t, y=clip_med[c_], name=c_, line=dict(width=1.2, color=col))
        fig.update_layout(height=400, title="Sinyal EEG · area oranye = mata tertutup", xaxis_title="detik",
                          yaxis_title="µV", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    section("Statistik deskriptif")
    st.dataframe(df.describe().T.round(2), width="stretch")
    imgs = [img for img in ["eda_boxplot.png", "eda_corr.png", "eda_target.png"] if (ART / img).exists()]
    if imgs:
        section("Grafik dari notebook")
        for img in imgs:
            st.image(str(ART / img), caption=img)

st.markdown("<div class='foot'>EEG Eye-State Intelligent Monitoring · Kelompok 14 · "
            "GA + PSO + LSTM + Fuzzy Mamdani</div>", unsafe_allow_html=True)
