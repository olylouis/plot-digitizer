"""Plot Digitizer - a single-page Streamlit app for extracting x-y data from an image of a graph.

Workflow
  1. Upload an image (png, jpg, gif, tiff, ...), colour or greyscale.
  2. Calibrate: click two points along the x-axis, then two points along the y-axis, and enter the data
     value at each.  A line is drawn through each pair; the origin is placed automatically where the two
     lines cross.  Because the axes are defined by lines (not by the screen's horizontal/vertical),
     rotated or slanted scans work.  Linear and logarithmic axes (incl. semi-log) are supported.
  3. Pick a dataset (it stays selected until you pick another) and click its data points.
  4. Edit / reorder points in the table, preview the graph, and download the CSV (row 1 = dataset names,
     row 2 = axis labels, then x/y values) plus the graph as PNG or PDF.

Requirements (requirements.txt): streamlit, pillow, numpy, pandas, matplotlib,
streamlit-image-coordinates, streamlit-sortables (optional: drag-and-drop reordering)
"""

import csv
import inspect
import io
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

try:  # optional: drag-and-drop reordering; a button-based fallback is used if unavailable
    from streamlit_sortables import sort_items
    HAS_SORT = True
except Exception:  # noqa: BLE001
    HAS_SORT = False

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")

PALETTE = ["#ef4444", "#3b82f6", "#22c55e", "#f97316", "#a855f7", "#eab308", "#a16207", "#6b7280"]
PALETTE_EMOJI = ["🔴", "🔵", "🟢", "🟠", "🟣", "🟡", "🟤", "⚪"]  # same order as PALETTE
CAL_NAMES = ["X-axis · first point", "X-axis · second point", "Y-axis · first point", "Y-axis · second point"]
CAL_SHORT = ["X1", "X2", "Y1", "Y2"]
AXIS_COLORS = ["#06b6d4", "#d946ef"]  # x-axis line, y-axis line
DISP_W = 1400  # width (px) the image is rendered at; the browser scales it to the page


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


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def _dashed(draw, p, q, color, width=2, dash=12):
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    if length < 1:
        return
    for i in range(0, int(length // dash) + 1, 2):
        a, b = i * dash / length, min((i + 1) * dash / length, 1.0)
        draw.line([p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a,
                   p[0] + (q[0] - p[0]) * b, p[1] + (q[1] - p[1]) * b], fill=color, width=width)


def axis_intersection(cal):
    """Where the x-axis line (through X1,X2) meets the y-axis line (through Y1,Y2).

    Returns (origin_pixel, s, t) with origin = X1 + s*(X2-X1) = Y1 + t*(Y2-Y1), or None if undefined.
    """
    if any(p is None for p in cal):
        return None
    X1, X2, Y1, Y2 = (np.array(p, float) for p in cal)
    d1, d2 = X2 - X1, Y2 - Y1
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    A = np.column_stack([d1, -d2])
    if n1 == 0 or n2 == 0 or abs(np.linalg.det(A)) <= 1e-9 * n1 * n2:
        return None  # coincident points or parallel axes
    s, t = np.linalg.solve(A, Y1 - X1)
    return X1 + s * d1, float(s), float(t)


def render_view(im, datasets, cal, active_id, zoom, panx, pany, disp_w):
    """Crop (zoom/pan), resize, and overlay calibration lines and points. Returns image and crop box."""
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
    font = _font(18)

    def to_view(p):
        return (float(p[0]) - l) * sx, (float(p[1]) - t) * sy

    # calibration lines: solid between the two clicked points, dashed out to the origin
    inter = axis_intersection(cal)
    for k, (i, j) in enumerate(((0, 1), (2, 3))):
        if cal[i] is not None and cal[j] is not None:
            a, c = to_view(cal[i]), to_view(cal[j])
            draw.line([a, c], fill="white", width=7)
            draw.line([a, c], fill=AXIS_COLORS[k], width=3)
            if inter is not None:
                O, param = to_view(inter[0]), inter[1 + k]
                if param < 0:
                    _dashed(draw, a, O, AXIS_COLORS[k])
                elif param > 1:
                    _dashed(draw, c, O, AXIS_COLORS[k])
    if inter is not None:
        ox, oy = to_view(inter[0])
        draw.ellipse([ox - 10, oy - 10, ox + 10, oy + 10], fill="white", outline="#111111", width=3)
        draw.ellipse([ox - 3, oy - 3, ox + 3, oy + 3], fill="#111111")
        draw.text((ox + 14, oy + 8), "Origin", fill="#111111", font=font, stroke_width=3, stroke_fill="white")

    # data points (numbered for the active dataset so the order is easy to see)
    for d in datasets:
        for n, p in enumerate(d["pts"], 1):
            x, y = to_view(p)
            if -20 <= x <= disp_w + 20 and -20 <= y <= disp_h + 20:
                draw.ellipse([x - 9, y - 9, x + 9, y + 9], fill="white")
                draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=d["color"], outline="#111111", width=2)
                if d["id"] == active_id:
                    draw.text((x + 11, y - 24), str(n), fill="#111111", font=font, stroke_width=3, stroke_fill="white")

    # calibration points
    for i, p in enumerate(cal):
        if p is not None:
            x, y = to_view(p)
            col = AXIS_COLORS[i // 2]
            draw.line([x - 12, y, x + 12, y], fill="white", width=6)
            draw.line([x, y - 12, x, y + 12], fill="white", width=6)
            draw.line([x - 12, y, x + 12, y], fill=col, width=3)
            draw.line([x, y - 12, x, y + 12], fill=col, width=3)
            draw.text((x + 10, y + 8), CAL_SHORT[i], fill=col, font=font, stroke_width=3, stroke_fill="white")
    return view, (l, t, r, b)


def click_image(img, key):
    """Show the image full-width and return the click, across streamlit-image-coordinates versions."""
    params = inspect.signature(streamlit_image_coordinates).parameters
    kwargs = {}
    if "use_container_width" in params:
        kwargs["use_container_width"] = True
    elif "use_column_width" in params:
        kwargs["use_column_width"] = "always"
    return streamlit_image_coordinates(img, key=key, **kwargs)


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
    """Forget all calibration and datasets (used for a new image / start over)."""
    ss = st.session_state
    ss.datasets, ss.next_id, ss.cal, ss.ver, ss.last_click = [], 1, [None] * 4, 0, None
    add_dataset()
    ss.active_id = None  # the user picks a dataset once, then it stays selected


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
    ss.active_id = ss.datasets[-1]["id"]
    ss.ver += 1


def cb_undo():
    """Undo the most recent click: a calibration point while calibrating, else a data point."""
    ss = st.session_state
    if any(p is None for p in ss.cal):
        for i in (3, 2, 1, 0):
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
    """Redo calibration only: the image, datasets and their points are kept."""
    st.session_state.cal = [None] * 4


def cb_start_over():
    ss = st.session_state
    ss.img_bytes, ss.file_key = None, None
    ss.uploader_n = ss.get("uploader_n", 0) + 1  # new key -> empties the uploader
    reset_all()


def cb_move(delta):
    """Fallback reordering: swap the chosen point with its neighbour."""
    ss = st.session_state
    d = active_ds()
    if not d:
        return
    i = ss.get("move_pt", 1) - 1
    j = i + delta
    if 0 <= i < len(d["pts"]) and 0 <= j < len(d["pts"]):
        d["pts"][i], d["pts"][j] = d["pts"][j], d["pts"][i]
        ss.move_pt = j + 1
        ss.ver += 1


def cb_add_point():
    """Append a point typed in as data values (x, y) to the active dataset."""
    ss = st.session_state
    d = active_ds()
    tf, _ = get_transform()
    ss.pt_msg = ""
    if d is None or tf is None:
        ss.pt_msg = "Select a dataset and finish calibration first."
        return
    p = tf.to_pixel(float(ss.np_x), float(ss.np_y))
    if p is None:
        ss.pt_msg = "That value can't be placed (log axes need positive numbers)."
        return
    d["pts"].append(p)
    ss.ver += 1


def cb_delete_point():
    """Delete the numbered point chosen in the popover from the active dataset."""
    ss = st.session_state
    d = active_ds()
    if d and d["pts"]:
        i = int(ss.get("del_pt", 1)) - 1
        if 0 <= i < len(d["pts"]):
            d["pts"].pop(i)
            ss.ver += 1


# --------------------------------------------------------------------------- calibration math
def get_transform():
    """Affine pixel<->data transform from the two axis lines. Returns (transform, error_message).

    x-axis line: pixels X1,X2 carry the x-values xa,xb.  y-axis line: pixels Y1,Y2 carry ya,yb.
    The origin is the crossing of the two lines; its data values follow from the axis scales.
    """
    ss = st.session_state
    if any(p is None for p in ss.cal):
        return None, "Calibration incomplete."
    xa, xb, ya, yb = ss.cxa, ss.cxb, ss.cya, ss.cyb
    logx, logy = ss.logx, ss.logy
    if (logx and (xa <= 0 or xb <= 0)) or (logy and (ya <= 0 or yb <= 0)):
        return None, "Logarithmic axes need positive values at the calibration points."
    ua, ub = (math.log10(xa), math.log10(xb)) if logx else (xa, xb)
    va, vb = (math.log10(ya), math.log10(yb)) if logy else (ya, yb)
    if ua == ub or va == vb:
        return None, "The two values entered for each axis must be different."
    inter = axis_intersection(ss.cal)
    if inter is None:
        return None, "The two axis lines are parallel (or two points coincide) - redo the calibration."
    O, s, t = inter
    u0, v0 = ua + s * (ub - ua), va + t * (vb - va)  # data coordinates of the origin
    X1, X2, Y1, Y2 = (np.array(p, float) for p in ss.cal)
    M = np.column_stack([(X2 - X1) / (ub - ua), (Y2 - Y1) / (vb - va)])  # pixels per data unit
    Minv = np.linalg.inv(M)
    uv0 = np.array([u0, v0])

    def to_data(px, py):
        u, v = Minv @ (np.array([px, py], float) - O) + uv0
        return (10.0 ** u if logx else u), (10.0 ** v if logy else v)

    def to_pixel(x, y):
        if not (np.isfinite(x) and np.isfinite(y)) or (logx and x <= 0) or (logy and y <= 0):
            return None
        uv = np.array([math.log10(x) if logx else x, math.log10(y) if logy else y])
        p = O + M @ (uv - uv0)
        return float(p[0]), float(p[1])

    return SimpleNamespace(to_data=to_data, to_pixel=to_pixel, origin=O), None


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


def make_figure(datasets, tf, xl, yl, logx, logy, title, connect, snap=True):
    """Matplotlib figure of the digitized data (same dataset colours and axis scales as the app)."""
    from matplotlib.figure import Figure  # imported here so a missing matplotlib can't break the whole app
    fig = Figure(figsize=(8, 5.5), dpi=100)
    ax = fig.subplots()
    plotted = False
    all_xy = []
    for d in datasets:
        if not d["pts"]:
            continue
        xy = np.array([tf.to_data(*p) for p in d["pts"]], dtype=float)
        all_xy.append(xy)
        ax.plot(xy[:, 0], xy[:, 1], marker="o", markersize=6, markeredgecolor="black", clip_on=False,
                linestyle="-" if connect else "none", linewidth=1.5, color=d["color"], label=d["name"])
        plotted = True
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    if snap and plotted:
        # start each axis exactly at the smallest data value (so the first points sit ON the axis line);
        # keep a little blank space at the far end. Matplotlib's default pads both ends by 5%.
        pts = np.vstack(all_xy)
        for k, (log, setlim) in enumerate(((logx, ax.set_xlim), (logy, ax.set_ylim))):
            lo, hi = float(np.nanmin(pts[:, k])), float(np.nanmax(pts[:, k]))
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                continue
            setlim(lo, hi * (hi / lo) ** 0.05 if log and lo > 0 else hi + 0.05 * (hi - lo))
    if title:
        ax.set_title(title)
    if plotted:
        ax.legend()
    fig.tight_layout()
    return fig, plotted


# --------------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root { --purple: #6c47ff; --purple-2: #8a6dff; --card: #151030; --field: #14102b;
        --line: rgba(255,255,255,.13); --text: #f3f0ff; --muted: #b4acd6; }
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }

/* page: deep purple with a warm glow in the top-right corner */
.stApp { background:
    radial-gradient(ellipse 75% 55% at 12% 0%, rgba(96,44,205,.75) 0%, transparent 65%),
    radial-gradient(ellipse 55% 45% at 100% 0%, rgba(240,170,150,.50) 0%, transparent 65%),
    linear-gradient(180deg, #190b3b 0%, #0c0722 45%, #070413 100%);
  background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 1500px; padding-top: 1.4rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #0d0824; border-right: 1px solid var(--line); }

/* text */
.stApp [data-testid="stMarkdownContainer"] *, .stApp label, .stApp [data-testid="stWidgetLabel"] *,
.stApp summary *, .stApp [data-testid="stCheckbox"] *, .stApp [data-testid="stHeading"] *,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricLabel"] * { color: var(--text); }
.stApp [data-testid="stCaptionContainer"] * { color: var(--muted); }

/* title block, with the step navigation underneath */
.site-title { font-family: 'Playfair Display', Georgia, serif; font-weight: 700; color: #fff;
        font-size: clamp(2.6rem, 5.5vw, 4.2rem); line-height: 1.04; letter-spacing: -.01em; }
.site-sub { font-size: 1.08rem; color: var(--muted); margin-top: .45rem; letter-spacing: .01em; }
.stApp [data-testid="stHeading"] * { font-family: 'Playfair Display', Georgia, serif; }
.nav { display: flex; gap: 2.2rem; align-items: center; flex-wrap: wrap; margin: .9rem 0 .3rem;
        padding: .7rem 0; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.nav-item { font-weight: 500; font-size: 1.02rem; letter-spacing: .02em; opacity: .6; padding-bottom: 3px;
        border-bottom: 2px solid transparent; }
.nav-item.done { opacity: 1; }
.nav-item.now { opacity: 1; border-bottom-color: var(--purple-2); font-weight: 600; }
.section-label { font-size: .78rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;
        color: var(--muted); margin: .7rem 0 .35rem; }

/* landing hero */
.hero { text-align: center; padding: 2.4rem 1rem 1.4rem; }
.hero p { font-size: 1.25rem; color: #d9d3f5 !important; margin: 0 0 1.6rem; }
.cta { display: inline-block; background: var(--purple); color: #fff !important; padding: .75rem 1.4rem;
       border-radius: 10px; font-weight: 600; }

/* cards */
[class*="st-key-card_"] { background: var(--card); border: 1px solid var(--line) !important; border-radius: 14px; }

/* buttons: all the same size; dark outlined = secondary, purple = primary */
.stApp .stButton > button, .stApp .stDownloadButton > button, .stApp [data-testid="stPopover"] button {
    width: 100%; min-height: 2.8rem; border-radius: 10px; font-weight: 600;
    background: #1b1636; border: 1px solid var(--line); }
.stApp .stButton > button *, .stApp .stDownloadButton > button *, .stApp [data-testid="stPopover"] button * { color: #fff !important; }
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover, .stApp [data-testid="stPopover"] button:hover {
    border-color: var(--purple-2); background: #241d4a; }
.stApp [data-testid="stBaseButton-primary"], .stApp button[kind="primary"] {
    background: var(--purple) !important; border: 0 !important; }
.stApp [data-testid="stBaseButton-primary"]:hover, .stApp button[kind="primary"]:hover { background: var(--purple-2) !important; }
.stApp button:disabled { opacity: .4; }

/* inputs */
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="textarea"] { background: var(--field) !important; border-color: var(--line) !important;
        border-radius: 10px !important; min-height: 2.8rem; }
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] * { color: #ffffff !important; }
.stApp ::placeholder { color: #8f86b8 !important; }
.stApp [data-testid="stNumberInput"] button { background: transparent !important; border: 0; min-height: 0; width: auto; }
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid^="stTickBar"] { color: #c7b8ff !important; }
.stApp [data-baseweb="slider"] [role="slider"] { background: var(--purple) !important; }
.stApp [data-testid="stFileUploaderDropzone"] { background: var(--field); border: 1px dashed var(--purple-2); border-radius: 12px; }
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul { background: #171233 !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: #f3f0ff !important; }
[data-baseweb="popover"] li:hover { background: rgba(108,71,255,.35) !important; }
[data-testid="stPopoverBody"] { background: #171233 !important; border: 1px solid var(--line) !important; border-radius: 14px !important; }
[data-testid="stPopoverBody"] * { color: var(--text); }

/* tabs, alerts, tables, image frame */
.stApp [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--line); }
.stApp [data-baseweb="tab"] * { color: var(--muted) !important; font-weight: 600; }
.stApp [data-baseweb="tab"][aria-selected="true"] * { color: #fff !important; }
.stApp [data-baseweb="tab-highlight"] { background: var(--purple-2) !important; }
.stApp [data-testid="stAlert"] { background: rgba(108,71,255,.15) !important; border: 1px solid rgba(138,109,255,.5);
        border-radius: 12px; }
.stApp [data-testid="stAlert"] * { color: #ece8ff !important; }
.stApp [data-testid="stAlertContainer"] { background: transparent !important; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
.st-key-imgwrap { display: flex; justify-content: center; background: #0f0a26; border: 1px solid var(--line);
        border-radius: 14px; padding: .6rem; }
.stApp iframe { border-radius: 10px; }
</style>
"""

UNDO_JS = """
<script>
// Ctrl+Z / Cmd+Z -> click the "Undo" button.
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
    """Top navigation: Upload / Calibrate / Digitize / Export, highlighted by progress."""
    labels = ["Upload", "Calibrate", "Digitize", "Export"]
    items = []
    for lab, s in zip(labels, states):
        mark = "✓ " if s == "done" else ""
        items.append(f"<span class='nav-item {s}'>{mark}{lab}</span>")
    return "<div class='nav'>" + "".join(items) + "</div>"


HOW_TO = (
    "**1 · Upload** a graph image in the sidebar.\n\n"
    "**2 · Calibrate (do this first).** Click two points along the **x-axis**, then two points along the "
    "**y-axis**. Lines are drawn through them and the **origin** is placed where they cross, so tilted scans "
    "work. Type the real axis value at each point in the sidebar, and tick *log scale* for logarithmic axes.\n\n"
    "**3 · Choose a dataset** from the dropdown. It stays selected until you pick another one. "
    "Use **Add dataset** for more lines.\n\n"
    "**4 · Click the data points.** Use **Undo** (or Ctrl+Z) to remove the last click, and zoom to click precisely.\n\n"
    "**5 · Check & export.** Edit, add, delete or drag points in the table tab, preview the graph, "
    "then download the **CSV** and the graph as **PNG or PDF**."
)

# --------------------------------------------------------------------------- app
ss = st.session_state
ss.setdefault("uploader_n", 0)
ss.setdefault("img_bytes", None)
st.markdown(CSS, unsafe_allow_html=True)
components.html(UNDO_JS, height=0)

# ---- sidebar: upload
with st.sidebar:
    st.header("Setup")
    st.subheader("1 · Image")
    up = st.file_uploader("Upload a graph image", type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"],
                          label_visibility="collapsed", key=f"uploader_{ss.uploader_n}",
                          help="PNG, JPG, GIF, TIFF (and BMP/WebP). Colour or greyscale.")

# the image is kept in session state, so it can never disappear because of a widget reset
if up is not None:
    data = up.getvalue()
    new_key = f"{up.name}-{len(data)}"
    if ss.get("file_key") != new_key:
        ss.file_key, ss.img_bytes = new_key, data
        reset_all()
        st.toast("First, calibrate: click two points on the x-axis, then two on the y-axis.", icon="🎯")

# ---- top bar: brand | progress navigation | help
title_col, help_col = st.columns([6, 1.5], vertical_alignment="center")
title_col.markdown("<div class='site-title'>Plot Digitizer</div>"
                   "<div class='site-sub'>Extract x–y data from any graph image</div>", unsafe_allow_html=True)
with help_col:
    with st.popover("❓ How it works"):
        st.markdown(HOW_TO)
nav_slot = st.empty()  # the step navigation sits directly below the title

if ss.img_bytes is None:
    nav_slot.markdown(steps_html(["now", "", "", ""]), unsafe_allow_html=True)
    st.markdown("<div class='hero'>"
                "<p>Upload a picture of a chart, calibrate the axes, click the points,<br>and download a clean CSV.</p>"
                "<span class='cta'>← Upload an image in the sidebar</span></div>", unsafe_allow_html=True)
    cols = st.columns(3)
    cards = [("1 · Calibrate", "Click two points on the x-axis and two on the y-axis. Tilted scans and log axes work."),
             ("2 · Digitize", "Pick a dataset, then click along its curve. Zoom, undo and edit any time."),
             ("3 · Export", "Preview the graph and download a CSV, plus the graph as PNG or PDF.")]
    for n, (col, (title, body)) in enumerate(zip(cols, cards)):
        with col.container(border=True, key=f"card_{n}"):
            st.markdown(f"**{title}**")
            st.caption(body)
    st.stop()

try:
    im = load_image(ss.img_bytes)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read that image: {e}")
    st.stop()

# ---- sidebar: axes and calibration
with st.sidebar:
    st.subheader("2 · Axes")
    c1, c2 = st.columns(2)
    xlabel = c1.text_input("x label", "x", key="xlabel", help="Name of the x quantity (used in the CSV)") or "x"
    ylabel = c2.text_input("y label", "y", key="ylabel", help="Name of the y quantity (used in the CSV)") or "y"
    c1, c2 = st.columns(2)
    c1.checkbox("x log scale", key="logx", help="Tick if the x-axis is logarithmic")
    c2.checkbox("y log scale", key="logy", help="Tick if the y-axis is logarithmic")

    st.subheader("3 · Calibration")
    st.caption("Click two points on the x-axis, then two on the y-axis (use labelled tick marks), "
               "and enter the value at each point.")
    c1, c2 = st.columns(2)
    c1.number_input("x at X1", value=0.0, format="%g", key="cxa", help="x value at the first x-axis point")
    c2.number_input("x at X2", value=1.0, format="%g", key="cxb", help="x value at the second x-axis point")
    c1, c2 = st.columns(2)
    c1.number_input("y at Y1", value=0.0, format="%g", key="cya", help="y value at the first y-axis point")
    c2.number_input("y at Y2", value=1.0, format="%g", key="cyb", help="y value at the second y-axis point")
    n_set = sum(p is not None for p in ss.cal)
    st.caption(f"Points clicked: **{n_set} / 4**" + ("  ·  origin placed automatically ✓" if n_set == 4 else ""))
    c1, c2 = st.columns(2)
    c1.button("↺ Redo calibration", on_click=cb_reset_cal, help="Clears only the 4 calibration clicks. "
              "Your image and data points are kept.")
    c2.button("⟲ Start over", on_click=cb_start_over, help="Remove the image and all datasets")

tf, tf_err = get_transform()
locked = tf is None  # dataset tools stay greyed out until calibration is done
calibrating = any(p is None for p in ss.cal)
total_pts = sum(len(d["pts"]) for d in ss.datasets)
ds = active_ds()

nav_slot.markdown(steps_html(["done", "done" if tf else "now",
                              ("done" if total_pts else "now") if tf else "",
                              "now" if total_pts else ""]), unsafe_allow_html=True)
if locked:
    st.markdown("<style>[class*='st-key-lk_'] { opacity: .35; pointer-events: none; filter: grayscale(.8); }"
                "</style>", unsafe_allow_html=True)

# ---- status banner
if calibrating:
    nxt = ss.cal.index(None)
    st.info(f"**Step 1 · Calibrate.** Click **{CAL_NAMES[nxt]}** ({nxt + 1} of 4). "
            "Click two points along the x-axis, then two along the y-axis — the origin is placed where the lines cross.")
elif tf is None:
    st.warning(tf_err)
elif ds is None:
    st.info("**Calibration done.** Now choose a dataset from the dropdown, then click its points on the image.")
else:
    st.success(f"Adding points to **{ds['name']}** {ds['emoji']}. Choose another dataset from the dropdown whenever you want to switch.")

# ---- row 1: dataset dropdown + dataset actions (same height, aligned along the bottom)
st.markdown("<div class='section-label'>Dataset</div>", unsafe_allow_html=True)
by_id = {d["id"]: d for d in ss.datasets}
ids = list(by_id)
r1, r2, r3, r4 = st.columns([3, 1.2, 1.2, 1.2], vertical_alignment="bottom")
with r1:
    with st.container(key="lk_switch"):
        # The selection lives in ss.active_id and is passed back via `index`, so it is never lost when
        # labels change (e.g. after renaming) - it stays selected until the user picks another one.
        choice = st.selectbox("Dataset", ids, label_visibility="collapsed", disabled=locked,
                              index=ids.index(ss.active_id) if ss.get("active_id") in ids else None,
                              placeholder="Select a dataset…",
                              format_func=lambda i: f"{by_id[i]['emoji']}  {by_id[i]['name']}")
if choice is not None:
    ss.active_id = choice
ds = active_ds()
if ds is not None:  # colour bar on the dropdown = the active dataset's colour on the image
    st.markdown(f"<style>.st-key-lk_switch [data-baseweb='select'] > div {{ border-left: 6px solid {ds['color']} "
                f"!important; }}</style>", unsafe_allow_html=True)
with r2:
    with st.container(key="lk_add"):
        with st.popover("＋ Add dataset"):
            st.text_input("Dataset name", key="new_name", placeholder="e.g. Control group")
            st.button("Create dataset", on_click=cb_add, type="primary")
with r3:
    with st.container(key="lk_rename"):
        with st.popover("✏️ Rename"):
            if ds is None:
                st.caption("Select a dataset first.")
            else:
                ds["name"] = st.text_input("Dataset name", value=ds["name"], key=f"name_{ds['id']}")
with r4:
    with st.container(key="lk_delete"):
        with st.popover("🗑 Delete dataset"):
            if ds is None:
                st.caption("Select a dataset first.")
            else:
                st.write(f"Delete **{ds['name']}** and its {len(ds['pts'])} points?")
                st.button("Yes, delete it", on_click=cb_delete, type="primary")

# ---- row 2: image tools (undo, clear, zoom; pan sliders appear when zoomed in)
b1, b2, b3, b4, b5 = st.columns([1.2, 1.2, 2.6, 1.7, 1.7], vertical_alignment="bottom")
with b1:
    can_undo = any(p is not None for p in ss.cal) if calibrating else bool(ds and ds["pts"])
    st.button("↩ Undo", key="undo_btn", on_click=cb_undo, disabled=not can_undo, type="primary",
              help="Removes your last click (a calibration point while calibrating, otherwise a data point). "
                   "Shortcut: Ctrl+Z / Cmd+Z.")
with b2:
    with st.container(key="lk_clear"):
        st.button("Clear points", on_click=cb_clear, disabled=ds is None, help="Remove all points of this dataset")
zoom = b3.slider("🔍 Zoom", 1.0, 10.0, 1.0, 0.25, help="Magnify the image to place points more precisely")
panx = pany = 0.5
if zoom > 1.0:
    panx = b4.slider("Pan ↔", 0.0, 1.0, 0.5, 0.01, help="Move the zoomed view left / right")
    pany = b5.slider("Pan ↕", 0.0, 1.0, 0.5, 0.01, help="Move the zoomed view up / down")

# ---- the image: large and centred
view, (l, t, r, b) = render_view(im, ss.datasets, ss.cal, ss.get("active_id"), zoom, panx, pany, DISP_W)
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
tab_pts, tab_prev = st.tabs(["📋 Points & order", "👁️ Preview & download"])

with tab_pts:
    if tf is None:
        st.caption("Finish calibration to see and edit data values.")
    elif ds is None:
        st.caption("Select a dataset to see and edit its points.")
    else:
        left_col, right_col = st.columns([3, 2], gap="large")
        n = len(ds["pts"])
        df = pd.DataFrame([tf.to_data(*p) for p in ds["pts"]], columns=["x", "y"], dtype=float)
        with left_col:
            st.markdown(f"**{ds['emoji']} {ds['name']}** · {n} points (editable)")
            edited = st.data_editor(
                df, num_rows="dynamic", hide_index=True, key=f"ed_{ds['id']}_{ss.ver}",
                column_config={"x": st.column_config.NumberColumn(xlabel, format="%.6g"),
                               "y": st.column_config.NumberColumn(ylabel, format="%.6g")})
            new = edited.dropna(subset=["x", "y"])
            if len(new) != len(df) or not np.allclose(new.values.astype(float), df.values, rtol=1e-9, atol=0):
                pts = [tf.to_pixel(float(x), float(y)) for x, y in new.values]
                ds["pts"] = [p for p in pts if p is not None]
                ss.ver += 1
                st.rerun()  # marks on the image update from the edited table

            # buttons directly below the values: add point | delete point | CSV
            p1, p2, p3 = st.columns(3, vertical_alignment="bottom")
            with p1:
                with st.popover("＋ Add point"):
                    st.caption("Type a point's values. It is added at the end of this dataset.")
                    st.number_input(xlabel, value=0.0, format="%g", key="np_x")
                    st.number_input(ylabel, value=0.0, format="%g", key="np_y")
                    st.button("Add point", on_click=cb_add_point, type="primary", key="np_go")
                    if ss.get("pt_msg"):
                        st.warning(ss.pt_msg)
            with p2:
                with st.popover("🗑 Delete point"):
                    if n == 0:
                        st.caption("This dataset has no points yet.")
                    else:
                        if ss.get("del_pt", 1) > n:
                            ss.del_pt = n
                        st.selectbox("Point number (as numbered on the image)", list(range(1, n + 1)), key="del_pt")
                        st.button("Delete this point", on_click=cb_delete_point, type="primary", key="dp_go")
            with p3:
                st.download_button("⬇️ Download CSV", build_csv(ss.datasets, tf, xlabel, ylabel),
                                   file_name="digitized_data.csv", mime="text/csv", key="dl_csv_table", type="primary")

        with right_col:
            st.markdown("**Reorder points**")
            if n < 2:
                st.caption("Add at least two points to reorder them.")
            else:
                shown = False
                if HAS_SORT:
                    st.caption("Drag a point up or down. The numbers match the labels on the image.")
                    try:
                        items = [f"{i + 1} · ({x:.4g}, {y:.4g})" for i, (x, y) in enumerate(df.values)]
                        new_items = sort_items(items, direction="vertical", key=f"sort_{ds['id']}_{ss.ver}")
                        order = [int(it.split(" · ")[0]) - 1 for it in new_items]
                        shown = True
                        if len(order) == n and sorted(order) == list(range(n)) and order != list(range(n)):
                            ds["pts"] = [ds["pts"][k] for k in order]
                            ss.ver += 1
                            st.rerun()
                    except Exception:  # noqa: BLE001
                        shown = False
                if not shown:  # fallback without the drag-and-drop package
                    st.caption("Choose a point, then move it up or down.")
                    if ss.get("move_pt", 1) > n:
                        ss.move_pt = n
                    st.selectbox("Point number", list(range(1, n + 1)), key="move_pt")
                    m1, m2 = st.columns(2)
                    m1.button("▲ Move up", on_click=cb_move, args=(-1,))
                    m2.button("▼ Move down", on_click=cb_move, args=(1,))

with tab_prev:
    if tf is None:
        st.caption("Finish calibration, then add some points to preview your graph.")
    else:
        pc1, pc2 = st.columns([3, 1.4], vertical_alignment="bottom")
        gtitle = pc1.text_input("Graph title (optional)", key="gtitle")
        with pc2:
            connect = st.checkbox("Connect points", value=True, key="connect")
            snap = st.checkbox("Start axes at first data", value=True, key="snap",
                               help="On: the smallest x and y values sit exactly on the axes. "
                                    "Off: leaves a small blank margin around the data.")
        try:
            fig, plotted = make_figure(ss.datasets, tf, xlabel, ylabel, ss.logx, ss.logy, gtitle, connect, snap)
            if plotted:
                st.pyplot(fig)
            else:
                st.info("No points yet — pick a dataset and click on the graph. A preview will appear here.")
        except Exception as e:  # noqa: BLE001  (a preview problem must never take the app down)
            fig, plotted = None, False
            st.warning(f"Preview unavailable: {e}")

        # export row: CSV | graph file type | download graph  (all on one line, bottoms aligned)
        st.markdown("<div class='section-label'>Export</div>", unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3, vertical_alignment="bottom")
        e1.download_button("⬇️ Download CSV (data)", build_csv(ss.datasets, tf, xlabel, ylabel),
                           file_name="digitized_data.csv", mime="text/csv", key="dl_csv_prev", type="primary")
        fmt = e2.selectbox("Graph file type", ["Image (PNG)", "PDF"], key="graph_fmt")
        with e3:
            if plotted and fig is not None:
                try:
                    buf = io.BytesIO()
                    if fmt.startswith("Image"):
                        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
                        name, mime, tag = "digitized_graph.png", "image/png", "PNG"
                    else:
                        fig.savefig(buf, format="pdf", bbox_inches="tight")
                        name, mime, tag = "digitized_graph.pdf", "application/pdf", "PDF"
                    st.download_button(f"⬇️ Download graph ({tag})", buf.getvalue(), file_name=name, mime=mime,
                                       key="dl_graph", type="primary")
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Could not create that file: {e}")
            else:
                st.button("⬇️ Download graph (add points first)", disabled=True, key="dl_graph_off")
