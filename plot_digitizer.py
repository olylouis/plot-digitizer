"""Plot Digitizer - a single-page Streamlit app for extracting x-y data from an image of a graph.

Workflow
  1. Upload an image (png, jpg, gif, tiff, ...).
  2. Calibrate: click three reference points (origin, a point on the x-axis, a point on the y-axis)
     and enter their known data values.  Calibration is a full affine fit through those three
     points, so scans that are rotated (or slightly skewed) are handled automatically.
  3. Digitize: pick a dataset and click on the data points.  Points are drawn on the image.
  4. Download everything as a CSV (row 1 = dataset names, row 2 = axis labels, then x/y values).

Requirements (requirements.txt): streamlit, pillow, numpy, pandas, streamlit-image-coordinates
"""

import csv
import html
import inspect
import io
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", layout="wide")

PALETTE = ["#ff2a1a", "#2f6bff", "#39d353", "#ff8a00", "#9b5cff", "#ffd400", "#a0522d", "#9ca3af"]
PALETTE_EMOJI = ["🔴", "🔵", "🟢", "🟠", "🟣", "🟡", "🟤", "⚪"]  # same order as PALETTE
CAL_NAMES = ["Point 1: origin / reference", "Point 2: on the x-axis", "Point 3: on the y-axis"]
CAL_SHORT = ["O", "X", "Y"]
DISP_W = 1400  # width (px) the image is rendered at; the browser scales it to the column


# --------------------------------------------------------------------------- image handling
@st.cache_data(show_spinner=False)
def load_image(data: bytes) -> Image.Image:
    """Open any common image type (colour or greyscale) and return an RGB image."""
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)  # first frame only for multi-frame gif/tiff
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(im, dtype=float)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / (hi - lo if hi > lo else 1.0) * 255
        im = Image.fromarray(arr.astype(np.uint8), "L")
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def render_view(im, datasets, cal, zoom, panx, pany, disp_w):
    """Crop (zoom/pan), resize, and overlay markers. Returns the PIL image and the crop box."""
    W, H = im.size
    w, h = W / zoom, H / zoom
    left, top = panx * (W - w), pany * (H - h)
    l, t = int(round(left)), int(round(top))
    r, b = min(W, max(l + 1, int(round(left + w)))), min(H, max(t + 1, int(round(top + h))))
    crop = im.crop((l, t, r, b))
    sx = disp_w / (r - l)
    disp_h = max(1, int(round((b - t) * sx)))
    resample = Image.Resampling.LANCZOS if sx < 1 else Image.Resampling.BICUBIC
    view = crop.resize((disp_w, disp_h), resample)
    sy = disp_h / (b - t)
    draw = ImageDraw.Draw(view)

    def to_view(p):
        return (p[0] - l) * sx, (p[1] - t) * sy

    for d in datasets:
        for p in d["pts"]:
            x, y = to_view(p)
            if -10 <= x <= disp_w + 10 and -10 <= y <= disp_h + 10:
                draw.ellipse([x - 9, y - 9, x + 9, y + 9], fill="white")
                draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=d["color"], outline="#111111", width=2)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # reticle ticks
                    draw.line([x + dx * 10, y + dy * 10, x + dx * 15, y + dy * 15], fill="#111111", width=3)
                    draw.line([x + dx * 10, y + dy * 10, x + dx * 15, y + dy * 15], fill=d["color"], width=1)
    for i, p in enumerate(cal):
        if p is not None:
            x, y = to_view(p)
            draw.line([x - 12, y, x + 12, y], fill="magenta", width=2)
            draw.line([x, y - 12, x, y + 12], fill="magenta", width=2)
            draw.text((x + 8, y + 6), CAL_SHORT[i], fill="magenta")
    return view, (l, t, r, b)


# --------------------------------------------------------------------------- state helpers
def add_dataset(name=None):
    ss = st.session_state
    i = ss.next_id
    ss.next_id += 1
    ss.datasets.append({"id": i, "name": name or f"Dataset {i}",
                        "color": PALETTE[(i - 1) % len(PALETTE)],
                        "emoji": PALETTE_EMOJI[(i - 1) % len(PALETTE)], "pts": []})
    ss.active_id = i


def reset_all():
    ss = st.session_state
    ss.datasets, ss.next_id, ss.cal, ss.ver, ss.last_click = [], 1, [None] * 3, 0, None
    add_dataset()
    ss.active_id = None  # the user must pick a dataset before clicking points


def active_ds():
    """The dataset currently selected in the switch, or None if nothing is selected yet."""
    for d in st.session_state.datasets:
        if d["id"] == st.session_state.get("active_id"):
            return d
    return None


def cb_add():
    add_dataset(st.session_state.get("new_name", "").strip() or None)
    st.session_state.new_name = ""


def cb_delete():
    ss = st.session_state
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]
    if not ss.datasets:
        add_dataset()
    ss.active_id = None  # force the user to choose again
    ss.ver += 1


def cb_undo():
    """Undo the most recent click: a calibration point while calibrating, else a data point."""
    ss = st.session_state
    if any(p is None for p in ss.cal):
        for i in (2, 1, 0):
            if ss.cal[i] is not None:
                ss.cal[i] = None
                break
        return
    d = active_ds()
    if d and d["pts"]:
        d["pts"].pop()
        ss.ver += 1


def cb_clear():
    if active_ds():
        active_ds()["pts"] = []
    st.session_state.ver += 1


def cb_reset_cal():
    st.session_state.cal = [None] * 3


# --------------------------------------------------------------------------- calibration math
def get_transform():
    """Affine pixel<->data transform from the 3 calibration points. Returns (transform, error)."""
    ss = st.session_state
    if any(p is None for p in ss.cal):
        return None, "Calibration incomplete."
    x0, y0, x1, y1 = ss.cx0, ss.cy0, ss.cx1, ss.cy1
    logx, logy = ss.logx, ss.logy
    if (logx and (x0 <= 0 or x1 <= 0)) or (logy and (y0 <= 0 or y1 <= 0)):
        return None, "Logarithmic axes need positive reference values."
    u0, u1 = (math.log10(x0), math.log10(x1)) if logx else (x0, x1)
    v0, v1 = (math.log10(y0), math.log10(y1)) if logy else (y0, y1)
    if u1 == u0 or v1 == v0:
        return None, "The two reference values on each axis must be different."
    p0, p1, p2 = (np.array(p, float) for p in ss.cal)
    c0, c1 = (p1 - p0) / (u1 - u0), (p2 - p0) / (v1 - v0)
    M = np.column_stack([c0, c1])  # pixel offset = M @ (uv - uv0); handles rotation/skew
    if abs(np.linalg.det(M)) <= 1e-9 * np.linalg.norm(c0) * np.linalg.norm(c1) or \
            np.linalg.norm(c0) == 0 or np.linalg.norm(c1) == 0:
        return None, "The three calibration points are collinear or coincide - redo calibration."
    Minv = np.linalg.inv(M)
    uv0 = np.array([u0, v0])

    def to_data(px, py):
        u, v = Minv @ (np.array([px, py], float) - p0) + uv0
        return (10.0 ** u if logx else u), (10.0 ** v if logy else v)

    def to_pixel(x, y):
        if not (np.isfinite(x) and np.isfinite(y)) or (logx and x <= 0) or (logy and y <= 0):
            return None
        uv = np.array([math.log10(x) if logx else x, math.log10(y) if logy else y])
        p = p0 + M @ (uv - uv0)
        return float(p[0]), float(p[1])

    return SimpleNamespace(to_data=to_data, to_pixel=to_pixel), None


def build_csv(datasets, tf, xl, yl):
    cols = [[tf.to_data(*p) for p in d["pts"]] for d in datasets]
    n = max((len(c) for c in cols), default=0)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([v for d in datasets for v in (d["name"] or f"Dataset {d['id']}", "")])
    w.writerow([xl, yl] * len(datasets))
    for i in range(n):
        row = []
        for c in cols:
            row += [f"{c[i][0]:.8g}", f"{c[i][1]:.8g}"] if i < len(c) else ["", ""]
        w.writerow(row)
    return out.getvalue()


# --------------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo+Black&family=Barlow:wght@400;500;600;700&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Barlow', sans-serif; }

/* fiery sunburst backdrop */
.stApp { background:
    repeating-conic-gradient(from 0deg at 50% 30%, rgba(255,214,120,.16) 0deg 3deg, transparent 3deg 8deg),
    radial-gradient(ellipse at 50% 30%, #fff1c0 0%, #ffb347 7%, #ff6a1a 22%, #c4260f 45%, #4a0e07 72%, #0d0302 100%);
  background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

/* dark glass panel holding the app */
.block-container { max-width: 1600px; margin-top: 1rem; margin-bottom: 1rem;
    padding: 1.5rem 2rem 3rem !important; background: rgba(12,4,3,.86); border-radius: 22px;
    border: 2px solid #ff6a1a; box-shadow: 0 0 45px rgba(255,106,26,.55), inset 0 0 60px rgba(0,0,0,.6); }

/* text on the dark panel */
.stApp [data-testid="stMarkdownContainer"] *, .stApp label, .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stMetricLabel"] *, .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stCaptionContainer"] *, .stApp summary *, .stApp [data-testid="stCheckbox"] * { color: #ffe9d2; }

/* hero banner: glowing core + rays, chrome lettering */
.hero { background:
        repeating-conic-gradient(from 0deg at 50% 120%, rgba(255,214,120,.20) 0deg 4deg, transparent 4deg 9deg),
        radial-gradient(ellipse at 50% 120%, #fff1c0 0%, #ff9a2e 18%, #d8340f 45%, #1c0604 85%);
        border: 3px solid #c9ccd1; border-radius: 18px; padding: 1.1rem 1.8rem; margin-bottom: .9rem;
        box-shadow: 0 0 28px rgba(255,106,26,.6), inset 0 0 30px rgba(0,0,0,.55); overflow: hidden; }
.hero h1 { margin: 0; padding: 0; line-height: 1.05; font-family: 'Archivo Black', sans-serif;
           font-size: 3rem; letter-spacing: 2px; text-transform: uppercase; }
.chrome { display: inline-block; font-family: 'Archivo Black', sans-serif;
          background: linear-gradient(180deg, #ffffff 0%, #d3d6db 38%, #6c717b 52%, #e9ebef 68%, #9aa0a8 100%);
          -webkit-background-clip: text; background-clip: text;
          color: transparent !important; -webkit-text-fill-color: transparent !important;
          filter: drop-shadow(2px 3px 0 #000); }
.redword { display: inline-block; font-family: 'Archivo Black', sans-serif; text-transform: lowercase;
           color: #ff2a1a !important; -webkit-text-stroke: 1px #5a0a04; text-shadow: 2px 3px 0 #000;
           letter-spacing: 1px; }
.hero p { color: #ffd79a !important; margin: .4rem 0 0; font-family: 'Barlow Condensed', sans-serif;
          font-size: 1.2rem; font-weight: 600; letter-spacing: 2px; text-transform: uppercase;
          text-shadow: 1px 1px 0 #000; }
.stamp { float: right; font-family: 'Archivo Black', sans-serif; border: 3px solid #ff2a1a;
         color: #ff2a1a !important; padding: .1rem .7rem; border-radius: 6px; transform: rotate(6deg);
         font-size: 1rem; background: rgba(0,0,0,.65); letter-spacing: 2px; }

/* mission progress chips */
.steps { display: flex; gap: .6rem; flex-wrap: wrap; margin: .2rem 0 1rem; }
.step { padding: .25rem 1rem; border-radius: 6px; background: rgba(255,255,255,.06);
        border: 2px solid rgba(255,255,255,.2); font-family: 'Barlow Condensed', sans-serif;
        font-size: 1rem; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;
        color: #b99a86 !important; }
.step.done { background: rgba(57,255,20,.10); border-color: #39ff14; color: #39ff14 !important;
             box-shadow: 0 0 12px rgba(57,255,20,.45); }
.step.now { background: linear-gradient(180deg, #ff8a1f, #d8260f); border-color: #ffd79a;
            color: #fff !important; box-shadow: 0 0 16px rgba(255,106,26,.9); }
.pill { display: inline-block; padding: .15rem .8rem; margin: 0 .4rem .4rem 0; border-radius: 6px;
        border: 2px solid; font-family: 'Barlow Condensed', sans-serif; font-size: .95rem; font-weight: 700;
        letter-spacing: 1px; background: rgba(255,255,255,.05); }
.pill.active { background: rgba(255,255,255,.18); box-shadow: 0 0 12px rgba(255,255,255,.25); }

/* dataset switch (radio styled as coloured tabs) */
.switch-title { font-family: 'Barlow Condensed', sans-serif; font-size: 1.05rem; font-weight: 700;
                letter-spacing: 2px; text-transform: uppercase; color: #ffd79a !important; margin-bottom: .2rem; }
.st-key-active_id [role="radiogroup"] { gap: .6rem; flex-wrap: wrap; }
.st-key-active_id [role="radiogroup"] > label { border: 3px solid #8a3414; border-radius: 10px;
        padding: .35rem 1rem; background: rgba(255,255,255,.05); cursor: pointer; margin: 0; }
.st-key-active_id [role="radiogroup"] > label > div:first-child { display: none; }
.st-key-active_id [role="radiogroup"] > label:has(input:checked) * { color: #111 !important; font-weight: 800; }
.st-key-active_id [role="radiogroup"] > label:hover { filter: brightness(1.25); }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1d0806, #0a0303);
        border-right: 3px solid #ff6a1a; box-shadow: 0 0 26px rgba(255,106,26,.5); }
.stApp [data-testid="stExpander"] { background: rgba(255,106,26,.06); border: 2px solid #7a2a12; border-radius: 12px; }
.stApp [data-testid="stVerticalBlockBorderWrapper"] { border-color: #7a2a12; }

/* inputs */
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="textarea"] { background: #1f0d09 !important; border-radius: 8px !important;
        border-color: #8a3414 !important; }
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] * { color: #fff1de !important; }
.stApp ::placeholder { color: #a8806a !important; }
.stApp [data-baseweb="slider"] [role="slider"] { background: #ff6a1a !important; border: 2px solid #ffd79a; }
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid^="stTickBar"] { color: #ffb347 !important; }
.stApp [data-testid="stFileUploaderDropzone"] { background: rgba(255,106,26,.08); border: 2px dashed #ff6a1a;
        border-radius: 12px; }

/* buttons: hot orange-red; download = brushed chrome */
.stApp [data-testid="stBaseButton-secondary"], .stApp button[kind="secondary"] {
    background: linear-gradient(180deg, #ff8a1f, #d8260f); border: 1px solid #ffd79a; border-radius: 8px;
    font-weight: 700; box-shadow: 0 0 12px rgba(255,106,26,.55); }
.stApp [data-testid="stBaseButton-secondary"] *, .stApp button[kind="secondary"] * { color: #fff !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp button[kind="secondary"]:hover {
    filter: brightness(1.15); box-shadow: 0 0 20px rgba(255,160,60,.95); border-color: #fff; }
.stApp .stDownloadButton button { background: linear-gradient(180deg, #ffffff 0%, #c9ccd1 45%, #8d939c 55%, #e6e8ec 100%);
    border: 2px solid #111; border-radius: 8px; font-weight: 800; box-shadow: 0 0 14px rgba(255,255,255,.35); }
.stApp .stDownloadButton button * { color: #111 !important; }

/* readouts */
[data-testid="stMetric"] { background: rgba(255,106,26,.10); border: 2px solid #ff6a1a; border-radius: 10px;
        padding: .5rem .9rem; box-shadow: 0 0 14px rgba(255,106,26,.35); }
.stApp [data-testid="stAlert"] { background: rgba(255,106,26,.14) !important; border: 2px solid #ff6a1a;
        border-radius: 10px; box-shadow: 0 0 16px rgba(255,106,26,.4); }
.stApp [data-testid="stAlert"] * { color: #ffe9d2 !important; }
.stApp [data-testid="stAlertContainer"] { background: transparent !important; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border: 2px solid #ff6a1a; border-radius: 10px;
        overflow: hidden; box-shadow: 0 0 14px rgba(255,106,26,.4); }
.stApp iframe { border: 3px solid #c9ccd1; border-radius: 12px; box-shadow: 0 0 24px rgba(255,106,26,.6);
        background: #fff; }
.stApp iframe[height="0"] { border: 0 !important; box-shadow: none !important; }
/* flashing "calibrate first" banner */
@keyframes flash { 0%, 100% { opacity: 1; box-shadow: 0 0 8px rgba(255,212,0,.4); }
                   50% { opacity: .5; box-shadow: 0 0 32px rgba(255,212,0,.95); } }
.flash { animation: flash 1.2s ease-in-out infinite; border: 3px solid #ffd400; background: rgba(255,212,0,.14);
         border-radius: 12px; padding: .8rem 1.1rem; margin: .4rem 0 .8rem; font-size: 1.1rem; font-weight: 600; }
.flash, .flash * { color: #fff1b8 !important; }
.flash b { color: #ffd400 !important; }

/* big, easy undo button */
.st-key-undo_btn button { min-height: 3.2rem; font-size: 1.2rem; font-weight: 800 !important; width: 100%; }
.st-key-undo_btn button:disabled { opacity: .35; }
.st-key-imgwrap { display: flex; justify-content: center; }
[data-testid="stPopoverBody"] { background: #1d0806 !important; border: 2px solid #ff6a1a !important; }
[data-testid="stPopoverBody"] * { color: #ffe9d2; }
.stApp [data-baseweb="tab-list"] { gap: .6rem; }
.stApp [data-baseweb="tab"] * { color: #ffd79a !important; font-weight: 700; }
</style>
"""


UNDO_JS = """
<script>
// Ctrl+Z / Cmd+Z -> click the sidebar "Undo" button.
// Streamlit has no keyboard-shortcut API, so we attach a keydown listener to the parent page
// and to every same-origin iframe (the image component takes focus after you click on it).
(function () {
  const top = window.parent;
  function handler(e) {
    if (!(e.ctrlKey || e.metaKey) || e.shiftKey || e.key.toLowerCase() !== 'z') return;
    const t = e.target, tag = (t.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || t.isContentEditable) return;  // keep normal text undo
    e.preventDefault();
    const btn = Array.from(top.document.querySelectorAll('button'))
                     .find(b => b.innerText.toLowerCase().includes('undo'));
    if (btn) btn.click();
  }
  function bind(doc) {
    if (!doc || doc.__undoBound) return;
    doc.__undoBound = true;
    doc.addEventListener('keydown', handler);
  }
  function bindAll() {
    bind(top.document);
    top.document.querySelectorAll('iframe').forEach(f => {
      try { bind(f.contentDocument); } catch (err) {}
    });
  }
  bindAll();
  setInterval(bindAll, 1000);  // iframes get recreated on reruns
})();
</script>
"""


def steps_html(states):
    labels = ["Upload intel", "Calibrate gadget", "Capture data", "Extract files"]
    chips = []
    for i, (lab, s) in enumerate(zip(labels, states), 1):
        mark = "✓" if s == "done" else str(i)
        chips.append(f"<span class='step {s}'>{mark} &nbsp;{lab}</span>")
    return "<div class='steps'>" + "".join(chips) + "</div>"


def click_image(img, key):
    """Show the image full-width (centred in the page) and return the click, across library versions."""
    params = inspect.signature(streamlit_image_coordinates).parameters
    kwargs = {}
    if "use_container_width" in params:
        kwargs["use_container_width"] = True
    elif "use_column_width" in params:
        kwargs["use_column_width"] = "always"
    return streamlit_image_coordinates(img, key=key, **kwargs)


def make_figure(datasets, tf, xl, yl, logx, logy, title, connect):
    """Matplotlib figure of the digitized data (same dataset colours and axis scales as the app)."""
    from matplotlib.figure import Figure  # imported here so a missing matplotlib can't break the whole app
    fig = Figure(figsize=(8, 5.5), dpi=100)
    ax = fig.subplots()
    plotted = False
    for d in datasets:
        if not d["pts"]:
            continue
        xy = np.array([tf.to_data(*p) for p in d["pts"]], dtype=float)
        ax.plot(xy[:, 0], xy[:, 1], marker="o", markersize=6, markeredgecolor="black",
                linestyle="-" if connect else "none", linewidth=1.5, color=d["color"], label=d["name"])
        plotted = True
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    if title:
        ax.set_title(title)
    if plotted:
        ax.legend()
    fig.tight_layout()
    return fig, plotted


# --------------------------------------------------------------------------- UI
ss = st.session_state
st.markdown(CSS, unsafe_allow_html=True)
components.html(UNDO_JS, height=0)
st.markdown("<div class='hero'><span class='stamp'>TOP SECRET</span>"
            "<h1><span class='chrome'>Plot</span> <span class='redword'>digitizer</span></h1>"
            "<p>Steal the numbers hiding inside any graph &nbsp;·&nbsp; Calibrate &nbsp;·&nbsp; Click &nbsp;·&nbsp; Extract</p></div>",
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🕶️ Intel (image)")
    up = st.file_uploader("Upload a graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"],
                          label_visibility="collapsed",
                          help="PNG, JPG, GIF, TIFF (and BMP/WebP). Colour or greyscale.")

if up is None:
    st.markdown(steps_html(["now", "", "", ""]), unsafe_allow_html=True)
    cols = st.columns(3)
    cards = [("🎯 1 · Calibrate the gadget", "Click the origin, a point on the x-axis and a point on the y-axis, then "
                                           "type their known values. Rotated scans and log axes are supported."),
             ("🛰️ 2 · Capture the data", "Pick a dataset in the coloured switch, then click along its curve. "
                                        "Zoom in for precision; undo or edit points any time."),
             ("📁 3 · Extract the files", "Preview your graph, then download a CSV plus the graph as an image or PDF.")]
    for col, (title, body) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(body)
    st.info("👈 Slip an image into the sidebar to begin the mission.")
    st.stop()

file_bytes = up.getvalue()
file_key = f"{up.name}-{len(file_bytes)}"
if ss.get("file_key") != file_key:
    ss.file_key = file_key
    reset_all()
    st.toast("First, calibrate: click the ORIGIN, then the X-AXIS, then the Y-AXIS.", icon="🎯")
try:
    im = load_image(file_bytes)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read that image: {e}")
    st.stop()

# ---- sidebar part 1: axes & calibration (always available)
with st.sidebar:
    with st.expander("📐 Axes & calibration (gadget setup)", expanded=True):
        c1, c2 = st.columns(2)
        xlabel = c1.text_input("x label", "x", key="xlabel", help="Name of the x quantity (goes in the CSV)") or "x"
        ylabel = c2.text_input("y label", "y", key="ylabel", help="Name of the y quantity (goes in the CSV)") or "y"
        c1, c2 = st.columns(2)
        c1.checkbox("x log scale", key="logx", help="Tick if the x-axis of your graph is logarithmic")
        c2.checkbox("y log scale", key="logy", help="Tick if the y-axis of your graph is logarithmic")
        st.caption("Click 3 points on the image in order, then enter their data values. "
                   "Pick points on the axes — rotation is corrected automatically.")
        c1, c2 = st.columns(2)
        c1.number_input("Point 1 · x", value=0.0, format="%g", key="cx0", help="x value at the origin point")
        c2.number_input("Point 1 · y", value=0.0, format="%g", key="cy0", help="y value at the origin point")
        c1, c2 = st.columns(2)
        c1.number_input("Point 2 · x", value=1.0, format="%g", key="cx1", help="x value of the point on the x-axis")
        c2.number_input("Point 3 · y", value=1.0, format="%g", key="cy1", help="y value of the point on the y-axis")
        for i, p in enumerate(ss.cal):
            st.write(("✅ " if p else "⬜ ") + CAL_NAMES[i] + (f" — ({p[0]:.0f}, {p[1]:.0f}) px" if p else ""))
        st.button("↺ Redo calibration", on_click=cb_reset_cal)

tf, tf_err = get_transform()
locked = tf is None  # dataset tools stay greyed out until calibration is done

# ---- sidebar part 2: datasets (locked until calibrated)
with st.sidebar:
    with st.expander("🗂️ Datasets (case files)", expanded=True):
        with st.container(key="ds_side"):
            st.text_input("New dataset name", key="new_name", placeholder="e.g. Control group", disabled=locked)
            st.button("➕ Add dataset", on_click=cb_add, disabled=locked)
            ds = active_ds()
            if ds is None:
                st.caption("Pick a dataset in the switch at the top of the page to rename or delete it.")
            else:
                ds["name"] = st.text_input("Rename active dataset", value=ds["name"], key=f"name_{ds['id']}")
            c1, c2 = st.columns(2)
            c1.button("Clear points", on_click=cb_clear, help="Remove all points of the active dataset",
                      disabled=locked or ds is None)
            c2.button("🗑 Delete", on_click=cb_delete, help="Delete the active dataset",
                      disabled=locked or ds is None)

if locked:  # fade everything dataset-related so it is obvious calibration comes first
    st.markdown("<style>.st-key-ds_lock, .st-key-ds_side { opacity: .28; pointer-events: none; "
                "filter: grayscale(.8); }</style>", unsafe_allow_html=True)

total_pts = sum(len(d["pts"]) for d in ss.datasets)
calibrating = any(p is None for p in ss.cal)

# ---- progress chips
st.markdown(steps_html([
    "done",
    "done" if tf else "now",
    ("done" if total_pts else "now") if tf else "",
    "now" if total_pts else "",
]), unsafe_allow_html=True)

# ---- top bar: dataset switch (top-left) | undo | help
bar_l, bar_m, bar_r = st.columns([6, 1.5, 1.4], vertical_alignment="bottom", gap="medium")
with bar_l:
    st.markdown("<div class='switch-title'>Active dataset — choose one before placing points</div>",
                unsafe_allow_html=True,
                help="Each dataset has its own colour. Points you click are added to the dataset selected here. "
                     "Locked until the origin, x-axis and y-axis points are set.")
    by_id = {d["id"]: d for d in ss.datasets}
    with st.container(key="ds_lock"):
        st.radio("Active dataset", list(by_id), index=None, horizontal=True, key="active_id",
                 label_visibility="collapsed", disabled=locked,
                 format_func=lambda i: f"{by_id[i]['emoji']}  {by_id[i]['name']}  ·  {len(by_id[i]['pts'])}")
ds = active_ds()
st.markdown("<style>" + "".join(
    f".st-key-active_id [role='radiogroup'] > label:nth-child({n}) {{ border-color: {d['color']} !important; }}"
    f".st-key-active_id [role='radiogroup'] > label:nth-child({n}):has(input:checked) "
    f"{{ background: {d['color']} !important; box-shadow: 0 0 14px {d['color']}; }}"
    for n, d in enumerate(ss.datasets, 1)) + "</style>", unsafe_allow_html=True)

with bar_m:
    can_undo = any(p is not None for p in ss.cal) if calibrating else bool(ds and ds["pts"])
    st.button("↩ Undo", key="undo_btn", on_click=cb_undo, disabled=not can_undo, type="secondary",
              help="Removes your last click (a calibration point while calibrating, otherwise a data point). "
                   "Shortcut: Ctrl+Z / Cmd+Z.")
with bar_r:
    with st.popover("❓ How it works", help="Step-by-step instructions"):
        st.markdown(
            "**1 · Upload** a graph image in the sidebar.\n\n"
            "**2 · Calibrate (do this first!)** Click the **origin**, then a point on the **x-axis**, then a point on "
            "the **y-axis**. Type the real values of those points in the sidebar, and tick *log scale* if an axis is "
            "logarithmic. Rotated scans are fine — pick points that lie on the actual axes.\n\n"
            "**3 · Choose a dataset** with the coloured switch (top-left). Add more datasets in the sidebar.\n\n"
            "**4 · Click the data points** on the image. Each point is drawn in its dataset's colour. "
            "Use **Undo** (or Ctrl+Z) to remove the last click, and zoom/pan to click precisely.\n\n"
            "**5 · Check & export** in the tabs under the image: edit the points table, preview the graph, then "
            "download the **CSV**, and the graph as an **image (PNG) or PDF**.")

# ---- zoom controls (next to the image so precise clicking is easy)
z1, z2, z3 = st.columns(3)
zoom = z1.slider("🔍 Zoom", 1.0, 10.0, 1.0, 0.25, help="Magnify the image to place points more precisely")
panx = z2.slider("Pan ↔", 0.0, 1.0, 0.5, 0.01, disabled=zoom == 1.0, help="Move the zoomed view left/right")
pany = z3.slider("Pan ↕", 0.0, 1.0, 0.5, 0.01, disabled=zoom == 1.0, help="Move the zoomed view up/down")

# ---- instructions banner
if calibrating:
    nxt = ss.cal.index(None)
    st.markdown(
        f"<div class='flash'>⚠️ <b>FIRST, CALIBRATE!</b> Before choosing a dataset, click the <b>origin</b>, then a point on the "
        f"<b>x-axis</b>, then a point on the <b>y-axis</b>. &nbsp;→ Now click: <b>{CAL_NAMES[nxt]}</b> ({nxt + 1}/3)</div>",
        unsafe_allow_html=True)
elif tf is None:
    st.warning(tf_err)
elif ds is None:
    st.warning("**Calibration done!** Now select a dataset in the coloured switch (top-left) before clicking any points.")
else:
    st.success(f"**🕵️ Mission live:** click to add points to **{ds['name']}** {ds['emoji']}.")

# ---- the image: large and centred
view, (l, t, r, b) = render_view(im, ss.datasets, ss.cal, zoom, panx, pany, DISP_W)
with st.container(key="imgwrap"):
    click = click_image(view, key=f"img_{ss.file_key}")
if click:
    sig = (click.get("x"), click.get("y"), click.get("unix_time"))
    if sig != ss.last_click:
        ss.last_click = sig
        px = l + click["x"] / click["width"] * (r - l)
        py = t + click["y"] / click["height"] * (b - t)
        if calibrating:
            ss.cal[ss.cal.index(None)] = (px, py)
            st.rerun()
        elif tf is not None and ds is not None:
            ds["pts"].append((px, py))
            ss.ver += 1
            st.rerun()

# ---- tabs under the image
tab_pts, tab_prev = st.tabs(["📋 Points table (live, editable)", "👁️ Preview & download"])

with tab_pts:
    if tf is None:
        st.caption("Finish calibration to see and edit data values.")
    elif ds is None:
        st.caption("Select a dataset in the switch to see and edit its points.")
    else:
        st.markdown(f"##### {ds['emoji']} {ds['name']} — {len(ds['pts'])} points")
        df = pd.DataFrame([tf.to_data(*p) for p in ds["pts"]], columns=["x", "y"], dtype=float)
        edited = st.data_editor(
            df, num_rows="dynamic", hide_index=True,
            key=f"ed_{ds['id']}_{ss.ver}",
            column_config={"x": st.column_config.NumberColumn(xlabel, format="%.6g"),
                           "y": st.column_config.NumberColumn(ylabel, format="%.6g")},
        )
        new = edited.dropna(subset=["x", "y"])
        if len(new) != len(df) or not np.allclose(new.values.astype(float), df.values, rtol=1e-9, atol=0):
            pts = [tf.to_pixel(float(x), float(y)) for x, y in new.values]
            ds["pts"] = [p for p in pts if p is not None]
            ss.ver += 1
            st.rerun()  # marks on the image update from the edited table
    if tf is not None:
        st.download_button("⬇️ Download CSV (all datasets)", build_csv(ss.datasets, tf, xlabel, ylabel),
                           file_name="digitized_data.csv", mime="text/csv", key="dl_csv_table")

with tab_prev:
    if tf is None:
        st.caption("Finish calibration, then add some points to preview your graph.")
    else:
        pc1, pc2 = st.columns([3, 1])
        gtitle = pc1.text_input("Graph title (optional)", key="gtitle")
        connect = pc2.checkbox("Connect points", value=True, key="connect")
        try:
            fig, plotted = make_figure(ss.datasets, tf, xlabel, ylabel, ss.logx, ss.logy, gtitle, connect)
            if plotted:
                st.pyplot(fig)
            else:
                st.info("No points yet — pick a dataset and click on the graph. A preview will appear here.")
        except Exception as e:  # noqa: BLE001  (a preview problem must never take the app down)
            fig, plotted = None, False
            st.warning(f"Preview unavailable: {e}")

        st.markdown("##### Download")
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Data**")
            st.download_button("⬇️ Download CSV", build_csv(ss.datasets, tf, xlabel, ylabel),
                               file_name="digitized_data.csv", mime="text/csv", key="dl_csv_prev")
        with d2:
            st.markdown("**Graph**")
            fmt = st.radio("Graph file type", ["Image (PNG)", "PDF"], horizontal=True, key="graph_fmt",
                           label_visibility="collapsed")
            if plotted and fig is not None:
                try:
                    buf = io.BytesIO()
                    if fmt.startswith("Image"):
                        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
                        name, mime = "digitized_graph.png", "image/png"
                    else:
                        fig.savefig(buf, format="pdf", bbox_inches="tight")
                        name, mime = "digitized_graph.pdf", "application/pdf"
                    st.download_button(f"⬇️ Download graph ({'PNG' if fmt.startswith('Image') else 'PDF'})",
                                       buf.getvalue(), file_name=name, mime=mime, key="dl_graph")
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Could not create that file: {e}")
            else:
                st.caption("Add points to enable the graph download.")

