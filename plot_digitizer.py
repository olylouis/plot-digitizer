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

PALETTE = ["#ff2e93", "#00b7ff", "#39d353", "#ff8a00", "#9b5cff",
           "#ffd400", "#ff3b30", "#00c2a8", "#2f6bff", "#c026d3"]
CAL_NAMES = ["Point 1: origin / reference", "Point 2: on the x-axis", "Point 3: on the y-axis"]
CAL_SHORT = ["O", "X", "Y"]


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
                        "color": PALETTE[(i - 1) % len(PALETTE)], "pts": []})
    ss.active_id = i


def reset_all():
    ss = st.session_state
    ss.datasets, ss.next_id, ss.cal, ss.ver, ss.last_click = [], 1, [None] * 3, 0, None
    add_dataset()


def active_ds():
    for d in st.session_state.datasets:
        if d["id"] == st.session_state.active_id:
            return d
    return st.session_state.datasets[0]


def cb_add():
    add_dataset(st.session_state.get("new_name", "").strip() or None)
    st.session_state.new_name = ""


def cb_delete():
    ss = st.session_state
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]
    if not ss.datasets:
        add_dataset()
    ss.active_id = ss.datasets[-1]["id"]
    ss.ver += 1


def cb_undo():
    d = active_ds()
    if d["pts"]:
        d["pts"].pop()
    st.session_state.ver += 1


def cb_clear():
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
@import url('https://fonts.googleapis.com/css2?family=Bungee&family=Fredoka:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Fredoka', sans-serif; }
.stApp { background:
    radial-gradient(rgba(255,255,255,.07) 1.5px, transparent 1.5px) 0 0 / 26px 26px,
    radial-gradient(circle at 15% 0%, #4a1fb8 0%, #1d1058 45%, #0b0626 100%);
  background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; max-width: 1600px; }
footer { visibility: hidden; }

/* text on the dark background */
.stApp [data-testid="stMarkdownContainer"] *, .stApp label, .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stMetricLabel"] *, .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stCaptionContainer"] *, .stApp summary *, .stApp [data-testid="stCheckbox"] * { color: #f4f1ff; }

/* hero banner */
.hero { background: repeating-linear-gradient(45deg, rgba(255,255,255,.08) 0 14px, transparent 14px 28px),
        linear-gradient(120deg, #ff2e93 0%, #ff8a00 55%, #ffd400 100%);
        border: 4px solid #111; border-radius: 20px; padding: 1.1rem 1.8rem; margin-bottom: .9rem;
        box-shadow: 8px 8px 0 #000; overflow: hidden; }
.hero h1 { font-family: 'Bungee', cursive; color: #1b1340 !important; margin: 0; padding: 0;
           font-size: 2.2rem; letter-spacing: 1px; text-shadow: 3px 3px 0 #fff; }
.hero p { color: #1b1340 !important; margin: .3rem 0 0; font-size: 1.05rem; font-weight: 600; }
.stamp { float: right; font-family: 'Bungee', cursive; border: 4px solid #e11d48; color: #e11d48 !important;
         padding: .1rem .7rem; border-radius: 8px; transform: rotate(6deg); font-size: 1.1rem;
         background: rgba(255,255,255,.55); }

/* mission progress chips */
.steps { display: flex; gap: .6rem; flex-wrap: wrap; margin: .2rem 0 1rem; }
.step { padding: .3rem 1rem; border-radius: 999px; background: rgba(255,255,255,.1);
        border: 2px solid rgba(255,255,255,.35); font-size: .9rem; font-weight: 600; color: #cfc6ff !important; }
.step.done { background: #39d353; border-color: #111; color: #0b2a12 !important; box-shadow: 3px 3px 0 #000; }
.step.now { background: #ffd400; border-color: #111; color: #1b1340 !important; box-shadow: 3px 3px 0 #000;
            transform: rotate(-2deg); }
.pill { display: inline-block; padding: .2rem .8rem; margin: 0 .4rem .4rem 0; border-radius: 999px;
        border: 3px solid; font-size: .85rem; font-weight: 600; background: rgba(255,255,255,.06); }
.pill.active { background: rgba(255,255,255,.22); box-shadow: 3px 3px 0 #000; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #2a1470, #14093f); border-right: 4px solid #ff2e93; }
.stApp [data-testid="stExpander"] { background: rgba(255,255,255,.06); border: 2px solid #ff2e93; border-radius: 14px; }

/* inputs */
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="textarea"] { background: #2b1b78 !important; border-radius: 10px !important;
        border-color: #6f55ff !important; }
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] * { color: #fff !important; }
.stApp ::placeholder { color: #b9aef5 !important; }
.stApp [data-baseweb="slider"] [role="slider"] { background: #ff2e93 !important; border: 2px solid #fff; }
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid^="stTickBar"] { color: #ffd400 !important; }
.stApp [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.08); border: 2px dashed #00e0c6;
        border-radius: 14px; }

/* buttons */
.stApp [data-testid="stBaseButton-secondary"], .stApp button[kind="secondary"] {
    background: #ff2e93; border: 2px solid #fff; border-radius: 12px; font-weight: 600; box-shadow: 3px 3px 0 #000; }
.stApp [data-testid="stBaseButton-secondary"] *, .stApp button[kind="secondary"] * { color: #fff !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp button[kind="secondary"]:hover {
    transform: translate(-1px, -1px); box-shadow: 5px 5px 0 #000; border-color: #ffd400; }
.stApp .stDownloadButton button { background: linear-gradient(120deg, #00e0c6, #00a8ff); border: 3px solid #111;
    border-radius: 14px; font-weight: 700; box-shadow: 4px 4px 0 #000; }
.stApp .stDownloadButton button * { color: #10113a !important; }

/* readouts */
[data-testid="stMetric"] { background: rgba(0,224,198,.12); border: 2px solid #00e0c6; border-radius: 14px;
        padding: .5rem .9rem; box-shadow: 3px 3px 0 #000; }
.stApp [data-testid="stAlert"] { background: #fff176 !important; border: 3px solid #111; border-radius: 14px;
        box-shadow: 4px 4px 0 #111; }
.stApp [data-testid="stAlert"] * { color: #1b1340 !important; }
.stApp [data-testid="stAlertContainer"] { background: transparent !important; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border: 3px solid #ff2e93; border-radius: 12px;
        overflow: hidden; box-shadow: 4px 4px 0 #000; }
.stApp iframe { border: 3px solid #00e0c6; border-radius: 14px; box-shadow: 6px 6px 0 #000; background: #fff; }
.stApp iframe[height="0"] { border: 0 !important; box-shadow: none !important; }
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
                     .find(b => b.innerText.includes('Undo'));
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


# --------------------------------------------------------------------------- UI
ss = st.session_state
st.markdown(CSS, unsafe_allow_html=True)
components.html(UNDO_JS, height=0)
st.markdown("<div class='hero'><span class='stamp'>TOP SECRET</span><h1>🕵️ Spy Graph Digitizer</h1>"
            "<p>Your mission: steal the numbers hiding inside any graph. Calibrate, click, extract.</p></div>",
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🕶️ Intel (image)")
    up = st.file_uploader("Upload a graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"],
                          label_visibility="collapsed")

if up is None:
    st.markdown(steps_html(["now", "", "", ""]), unsafe_allow_html=True)
    cols = st.columns(3)
    cards = [("🎯 1 · Calibrate the gadget", "Click the origin, a point on the x-axis and a point on the y-axis, then type "
                               "their known values. Rotated scans and log axes are supported."),
             ("🛰️ 2 · Capture the data", "Add one or more named datasets and click along each curve. "
                              "Zoom in for precision; undo or edit points any time."),
             ("📁 3 · Extract the files", "Download a tidy CSV with dataset names, axis labels and every x/y value.")]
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
try:
    im = load_image(file_bytes)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read that image: {e}")
    st.stop()

with st.sidebar:
    with st.expander("📐 Axes & calibration (gadget setup)", expanded=True):
        c1, c2 = st.columns(2)
        xlabel = c1.text_input("x label", "x", key="xlabel") or "x"
        ylabel = c2.text_input("y label", "y", key="ylabel") or "y"
        c1, c2 = st.columns(2)
        c1.checkbox("x log scale", key="logx")
        c2.checkbox("y log scale", key="logy")
        st.caption("Click 3 points on the image in order, then enter their data values. "
                   "Pick points on the axes — rotation is corrected automatically.")
        c1, c2 = st.columns(2)
        c1.number_input("Point 1 · x", value=0.0, format="%g", key="cx0")
        c2.number_input("Point 1 · y", value=0.0, format="%g", key="cy0")
        c1, c2 = st.columns(2)
        c1.number_input("Point 2 · x", value=1.0, format="%g", key="cx1", help="Point on the x-axis")
        c2.number_input("Point 3 · y", value=1.0, format="%g", key="cy1", help="Point on the y-axis")
        for i, p in enumerate(ss.cal):
            st.write(("✅ " if p else "⬜ ") + CAL_NAMES[i] + (f" — ({p[0]:.0f}, {p[1]:.0f}) px" if p else ""))
        st.button("↺ Redo calibration", on_click=cb_reset_cal)

    with st.expander("🗂️ Datasets (case files)", expanded=True):
        st.text_input("New dataset name", key="new_name", placeholder="e.g. Control group")
        st.button("➕ Add dataset", on_click=cb_add)
        ids = [d["id"] for d in ss.datasets]
        if ss.get("active_id") not in ids:
            ss.active_id = ids[0]
        lookup = {d["id"]: d for d in ss.datasets}
        st.selectbox("Active dataset (clicks go here)", ids, key="active_id",
                     format_func=lambda i: f"{lookup[i]['name']} ({len(lookup[i]['pts'])} pts)")
        ds = active_ds()
        ds["name"] = st.text_input("Rename active dataset", value=ds["name"], key=f"name_{ds['id']}")
        c1, c2, c3 = st.columns(3)
        c1.button("↩ Undo", on_click=cb_undo, help="Remove last point of the active dataset")
        c2.button("Clear", on_click=cb_clear, help="Remove all points of the active dataset")
        c3.button("🗑 Delete", on_click=cb_delete, help="Delete the active dataset")

    with st.expander("🔍 View & zoom", expanded=True):
        zoom = st.slider("Zoom", 1.0, 10.0, 1.0, 0.25)
        panx = st.slider("Pan left ↔ right", 0.0, 1.0, 0.5, 0.01, disabled=zoom == 1.0)
        pany = st.slider("Pan up ↔ down", 0.0, 1.0, 0.5, 0.01, disabled=zoom == 1.0)
        disp_w = st.slider("Display width (px)", 500, 1500, 900, 50)

tf, tf_err = get_transform()
ds = active_ds()
total_pts = sum(len(d["pts"]) for d in ss.datasets)

# ---- progress chips
st.markdown(steps_html([
    "done",
    "done" if tf else "now",
    ("done" if total_pts else "now") if tf else "",
    "now" if total_pts else "",
]), unsafe_allow_html=True)

left, right = st.columns([2.2, 1], gap="large")

with left:
    if any(p is None for p in ss.cal):
        nxt = ss.cal.index(None)
        st.info(f"**🎯 Calibrating gadget:** click **{CAL_NAMES[nxt]}** on the image ({nxt + 1}/3). "
                "Zoom in from the sidebar for precision.")
    elif tf is None:
        st.warning(tf_err)
    else:
        st.success(f"**🕵️ Mission live:** click to add points to **{ds['name']}**.")

    view, (l, t, r, b) = render_view(im, ss.datasets, ss.cal, zoom, panx, pany, disp_w)
    click = streamlit_image_coordinates(view, key=f"img_{ss.file_key}")
    if click:
        sig = (click.get("x"), click.get("y"), click.get("unix_time"))
        if sig != ss.last_click:
            ss.last_click = sig
            px = l + click["x"] / click["width"] * (r - l)
            py = t + click["y"] / click["height"] * (b - t)
            if any(p is None for p in ss.cal):
                ss.cal[ss.cal.index(None)] = (px, py)
                st.rerun()
            elif tf is not None:
                ds["pts"].append((px, py))
                ss.ver += 1
                st.rerun()

with right:
    m1, m2 = st.columns(2)
    m1.metric("Points (active)", len(ds["pts"]))
    m2.metric("Points (all)", total_pts)
    st.markdown("".join(
        f"<span class='pill{' active' if d['id'] == ds['id'] else ''}' style='border-color:{d['color']}'>"
        f"<span style='color:{d['color']}'>●</span> {html.escape(d['name'])} · {len(d['pts'])}</span>"
        for d in ss.datasets), unsafe_allow_html=True)

    st.markdown(f"##### Points — {ds['name']}")
    if tf is None:
        st.caption("Finish calibration to see and edit data values.")
    else:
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

        csv_text = build_csv(ss.datasets, tf, xlabel, ylabel)
        st.download_button("⬇️ Download CSV (mission files)", csv_text, file_name="digitized_data.csv",
                           mime="text/csv")
        with st.expander("Preview full CSV"):
            st.code(csv_text, language="text")
