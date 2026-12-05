#!/usr/bin/env python3
"""Architecture figure for MCAT with bidirectional co-attention + pathways, v3: fusion variants
(own_models_architecture/mcat_bidirectional_pathways_v3_fusion/mcat_bidirectional_pathways_fusion_coattention.ipynb).
Derived from ../mcat_bidirectional_pathways/make_architecture_figure.py (v2): encoders and both co-attention directions are
unchanged; new is the "Fusion" column (modality dropout, fusion = concat | late_gated, auxiliary per-branch heads), the
survival column is shifted right by FX and the loss shows the auxiliary term.

One geometry spec -> two outputs with identical layout:
  * mcat_bidirectional_pathways_v3_fusion_architecture.drawio  (editable in draw.io / diagrams.net)
  * mcat_bidirectional_pathways_v3_fusion_architecture.svg     (rendered to PNG / PDF by render_figure.sh)

Label mini-markup:  _{sub}  ^{sup}  \\i{italic}  \\b{bold}  \\s{11}{font size}  \\c{#hex}{colour}   newline = line break
"""
import base64
import math
import random
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
NAME = "mcat_bidirectional_pathways_v3_fusion_architecture"
FX = 248                      # width of the new fusion column (survival column shifted by FX)
W, H = 1640 + FX, 862
FONT_DRAWIO = "Helvetica"
FONT_SVG = "Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"

# ----------------------------------------------------------------------------------------------------------------- colours
HIST, HIST_S, HIST_L, HIST_LL, HIST_LINE = "#6AA6DE", "#2D5F93", "#D6E7F7", "#EEF5FC", "#2F6DB0"
GEN, GEN_S, GEN_L, GEN_LL, GEN_LINE = "#EE8A7E", "#A63A30", "#FADAD5", "#FDF0EE", "#C0463B"
NEU, NEU_L, NEU_LINE = "#5B6169", "#EEF0F2", "#4F555C"
DOT_F, DOT_S = "#E6DCF0", "#8E6BB0"          # dot product
SMX_F, SMX_S = "#DDEFD8", "#6A9E5B"          # softmax
GATE_F, GATE_S = "#FFF1CC", "#C99A2E"        # learned gate tanh(.)
MASK_F, MASK_S = "#F1F2F4", "#7D848D"        # modality dropout mask
PANEL_F, PANEL_S = "#FAFBFC", "#C3C9D1"
SIG_COLORS = ["#E15759", "#F28E2B", "#EDC948", "#59A14F", "#B07AA1", "#9C755F"]
CL_COLORS = ["#4BB3A6", "#9B8FD4", "#F4A259", "#E46F9A", "#8CC152", "#5D8AA8"]
HEAT = ["#FFF7FB", "#F4C6DF", "#E07BB5", "#B13C8F", "#6E1A72", "#3B0B4F"]


# ------------------------------------------------------------------------------------------------------------- markup
def parse(markup):
    """-> list of lines, each a list of (text, style-dict)."""
    lines = [[]]

    def rec(s, style):
        i, buf = 0, ""
        while i < len(s):
            if s[i] == "\n":
                if buf:
                    lines[-1].append((buf, style))
                    buf = ""
                lines.append([])
                i += 1
                continue
            tok = None
            for t in ("\\i{", "\\b{", "\\s{", "\\c{", "_{", "^{"):
                if s.startswith(t, i):
                    tok = t
                    break
            if tok is None:
                buf += s[i]
                i += 1
                continue
            if buf:
                lines[-1].append((buf, style))
                buf = ""

            def grab(j):  # j points after '{'
                depth, k = 1, j
                while depth:
                    depth += {"{": 1, "}": -1}.get(s[k], 0)
                    k += 1
                return s[j:k - 1], k

            j = i + len(tok)
            st = dict(style)
            if tok in ("\\s{", "\\c{"):
                arg, j = grab(j)
                inner, k = grab(j + 1)  # skip '{'
                st["size" if tok == "\\s{" else "color"] = float(arg) if tok == "\\s{" else arg
            else:
                inner, k = grab(j)
                st[{"\\i{": "i", "\\b{": "b", "_{": "sub", "^{": "sup"}[tok]] = True
            rec(inner, st)
            i = k
        if buf:
            lines[-1].append((buf, style))

    rec(markup, {})
    return lines


def to_html(markup):
    out = []
    for line in parse(markup):
        parts = []
        for text, st in line:
            t = escape(text, quote=False)
            if st.get("sub"):
                t = f"<sub>{t}</sub>"
            if st.get("sup"):
                t = f"<sup>{t}</sup>"
            if st.get("i"):
                t = f"<i>{t}</i>"
            if st.get("b"):
                t = f"<b>{t}</b>"
            css = []
            if "size" in st:
                css.append(f"font-size:{st['size']:g}px")
            if "color" in st:
                css.append(f"color:{st['color']}")
            if css:
                t = f'<font style="{";".join(css)}">{t}</font>'
            parts.append(t)
        out.append("".join(parts))
    return "<br>".join(out)


# ------------------------------------------------------------------------------------------------------------- model
cells = []      # vertices (incl. groups) and text, in z-order
edges = []
_uid = [0]


def uid(p="c"):
    _uid[0] += 1
    return f"{p}{_uid[0]}"


class Shape:
    def __init__(self, kind, x, y, w, h, **kw):
        self.kind, self.x, self.y, self.w, self.h = kind, x, y, w, h
        self.id = kw.pop("id", None) or uid()
        self.parent = kw.pop("parent", None)
        self.kw = kw

    def port(self, fx, fy):
        return (self.x + fx * self.w, self.y + fy * self.h)

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def r(self):
        return self.x + self.w

    @property
    def b(self):
        return self.y + self.h


def add(kind, x, y, w, h, **kw):
    s = Shape(kind, x, y, w, h, **kw)
    cells.append(s)
    return s


def rect(x, y, w, h, fill="none", stroke="none", sw=1.0, r=0, dash=None, label="", fs=12, fc="#1F2328",
         bold=False, align="center", valign="middle", grad=None, graddir="south", opacity=None, spacing=None, **kw):
    return add("rect", x, y, w, h, fill=fill, stroke=stroke, sw=sw, r=r, dash=dash, label=label, fs=fs, fc=fc,
               bold=bold, align=align, valign=valign, grad=grad, graddir=graddir, opacity=opacity,
               spacing=spacing, **kw)


def text(x, y, w, h, label, fs=12, fc="#1F2328", bold=False, align="center", valign="middle", **kw):
    return add("text", x, y, w, h, label=label, fs=fs, fc=fc, bold=bold, align=align, valign=valign,
               fill="none", stroke="none", sw=0, r=0, dash=None, grad=None, opacity=None, spacing=None, **kw)


def ellipse(x, y, w, h, fill="#FFFFFF", stroke=NEU, sw=1.2, label="", fs=12, fc="#1F2328", bold=False, **kw):
    return add("ellipse", x, y, w, h, fill=fill, stroke=stroke, sw=sw, r=0, dash=None, label=label, fs=fs, fc=fc,
               bold=bold, align="center", valign="middle", grad=None, opacity=None, spacing=None, **kw)


def trapezoid(x, y, w, h, fill, stroke, sw=1.2, label="", fs=12, size=0.2, **kw):
    return add("trap", x, y, w, h, fill=fill, stroke=stroke, sw=sw, r=0, dash=None, label=label, fs=fs,
               fc="#1F2328", bold=False, align="center", valign="middle", grad=None, opacity=None, spacing=None,
               size=size, **kw)


def image(x, y, w, h, svg):
    return add("image", x, y, w, h, svg=svg)


def group(children, pad=0):
    x0 = min(c.x for c in children) - pad
    y0 = min(c.y for c in children) - pad
    x1 = max(c.r for c in children) + pad
    y1 = max(c.b for c in children) + pad
    g = Shape("group", x0, y0, x1 - x0, y1 - y0)
    idx = min(cells.index(c) for c in children)
    cells.insert(idx, g)
    for c in children:
        c.parent = g
    return g


def edge(src, tgt, pts=(), color=NEU_LINE, sw=1.6, arrow=True, dash=None, jump=False, rounded=True, start_arrow=False):
    """src / tgt: (Shape, (fx, fy)) or absolute (x, y)."""
    e = dict(src=src, tgt=tgt, pts=list(pts), color=color, sw=sw, arrow=arrow, dash=dash, jump=jump,
             rounded=rounded, start_arrow=start_arrow, id=uid("e"))
    edges.append(e)
    return e


def endpoint(p):
    if isinstance(p[0], Shape):
        return p[0].port(*p[1])
    return p


def dot(x, y, color):
    return ellipse(x - 3.2, y - 3.2, 6.4, 6.4, fill=color, stroke="none", sw=0)


# ------------------------------------------------------------------------------------------------------------- icons
def blob_path(cx, cy, rx, ry, seed, n=11, amp=0.22):
    rnd = random.Random(seed)
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        f = 1 + rnd.uniform(-amp, amp)
        pts.append((cx + rx * f * math.cos(a), cy + ry * f * math.sin(a)))
    d = f"M{(pts[0][0] + pts[1][0]) / 2:.1f},{(pts[0][1] + pts[1][1]) / 2:.1f} "
    for k in range(n):
        p1, p2 = pts[(k + 1) % n], pts[(k + 2) % n]
        d += f"Q{p1[0]:.1f},{p1[1]:.1f} {(p1[0] + p2[0]) / 2:.1f},{(p1[1] + p2[1]) / 2:.1f} "
    return d + "Z"


def nuclei(rnd, x0, y0, w, h, n, color="#4B2378", rmin=0.7, rmax=1.5, op=0.75):
    return "".join(f'<ellipse cx="{rnd.uniform(x0, x0 + w):.1f}" cy="{rnd.uniform(y0, y0 + h):.1f}" '
                   f'rx="{rnd.uniform(rmin, rmax):.2f}" ry="{rnd.uniform(rmin, rmax) * 0.8:.2f}" fill="{color}" '
                   f'fill-opacity="{op}"/>' for _ in range(n))


def svg_doc(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'{body}</svg>')


def icon_wsi(p="w"):
    rnd = random.Random(3)
    tissue = blob_path(82, 52, 40, 33, seed=7, n=12, amp=0.2)
    inner1 = blob_path(74, 46, 20, 15, seed=11, n=9, amp=0.3)
    inner2 = blob_path(96, 62, 14, 11, seed=5, n=8, amp=0.3)
    grid = "".join(f'<line x1="{x}" y1="10" x2="{x}" y2="96" />' for x in range(38, 128, 8))
    grid += "".join(f'<line x1="36" y1="{y}" x2="128" y2="{y}" />' for y in range(12, 96, 8))
    body = (
        f'<defs><clipPath id="{p}c"><path d="{tissue}"/></clipPath></defs>'
        f'<rect x="1.5" y="6" width="129" height="92" rx="6" fill="#F5F7F9" stroke="#9CA4AE" stroke-width="1.2"/>'
        f'<rect x="5" y="10" width="24" height="84" rx="3.5" fill="#DCE2E9"/>'
        + "".join(f'<rect x="9" y="{16 + 5 * k}" width="16" height="2" rx="1" fill="#AEB6C0"/>' for k in range(4))
        + f'<rect x="9" y="66" width="16" height="16" fill="none" stroke="#AEB6C0" stroke-width="1.2"/>'
        f'<path d="{tissue}" fill="#EDB0CE" stroke="#C06D9C" stroke-width="0.9"/>'
        f'<g clip-path="url(#{p}c)">'
        f'<path d="{inner1}" fill="#D88AB8"/><path d="{inner2}" fill="#C870A8"/>'
        + nuclei(rnd, 40, 15, 86, 76, 260)
        + f'<g stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="0.6">{grid}</g></g>'
        f'<rect x="78" y="36" width="8" height="8" fill="none" stroke="{HIST_S}" stroke-width="1.6"/>'
    )
    return svg_doc(132, 104, body)


def icon_patches(p="pt"):
    rnd = random.Random(21)
    body = ""
    for k, (ox, oy) in enumerate([(16, 0), (8, 8), (0, 16)]):
        body += (f'<defs><clipPath id="{p}{k}"><rect x="{ox}" y="{oy}" width="40" height="40"/></clipPath></defs>'
                 f'<rect x="{ox}" y="{oy}" width="40" height="40" fill="#F0BBD5"/>'
                 f'<g clip-path="url(#{p}{k})">'
                 f'<path d="{blob_path(ox + 14 + 8 * rnd.random(), oy + 20, 14, 11, seed=k + 3)}" fill="#D98BB9"/>'
                 f'<path d="{blob_path(ox + 31, oy + 9, 8, 7, seed=k + 9)}" fill="#FFFFFF" fill-opacity="0.8"/>'
                 + nuclei(rnd, ox, oy, 40, 40, 38, rmin=0.9, rmax=1.8)
                 + f'</g><rect x="{ox}" y="{oy}" width="40" height="40" fill="none" stroke="{HIST_S}" '
                   f'stroke-width="1.3"/>')
    return svg_doc(58, 58, body)


def icon_rna():
    """MOTCat-style genomics panel: one labelled bar per functional signature (bar length ~ expression level)."""
    names = ["Tumor suppression", "Oncogenesis", "Protein kinases", "Cellular differentiation", "Transcription",
             "Cytokines & growth factors"]
    lengths = [92, 54, 74, 108, 38, 64]
    font = FONT_SVG.replace("'", "&apos;")
    body = '<rect x="1" y="1" width="130" height="116" rx="6" fill="#FFFFFF" stroke="#B8BEC6" stroke-width="1.2"/>'
    body += '<line x1="10" y1="8" x2="10" y2="111" stroke="#1F2328" stroke-width="1.2"/>'
    for r, (name, ln) in enumerate(zip(names, lengths)):
        y = 8 + r * 17
        body += (f'<text x="13" y="{y + 6.5}" font-family="{font}" font-size="7.4" fill="#333">{name.replace('&', '&amp;')}</text>'
                 f'<rect x="10.6" y="{y + 9}" width="{ln}" height="7" fill="{SIG_COLORS[r]}"/>')
    return svg_doc(132, 118, body)


def icon_kmeans():
    rnd = random.Random(8)
    centers = [(22, 22), (60, 18), (26, 48), (64, 46)]
    body = ('<rect x="1" y="1" width="82" height="62" rx="6" fill="#FFFFFF" stroke="#8A9099" stroke-width="1.1" '
            'stroke-dasharray="4 3"/>')
    for k, (cx, cy) in enumerate(centers):
        for _ in range(16):
            body += (f'<circle cx="{cx + rnd.gauss(0, 5.5):.1f}" cy="{cy + rnd.gauss(0, 4.5):.1f}" r="1.9" '
                     f'fill="{CL_COLORS[k]}" fill-opacity="0.85"/>')
    for k, (cx, cy) in enumerate(centers):
        pts = []
        for j in range(10):
            rr = 5.2 if j % 2 == 0 else 2.3
            a = -math.pi / 2 + j * math.pi / 5
            pts.append(f"{cx + rr * math.cos(a):.1f},{cy + rr * math.sin(a):.1f}")
        body += f'<polygon points="{" ".join(pts)}" fill="{CL_COLORS[k]}" stroke="#222" stroke-width="0.9"/>'
    return svg_doc(84, 64, body)


def icon_assign(p="as"):
    rnd = random.Random(13)
    seeds = [(28, 22, 0), (58, 20, 1), (30, 46, 2), (60, 44, 3), (44, 32, 0), (70, 30, 2)]
    tissue = blob_path(44, 33, 33, 24, seed=7, n=12, amp=0.18)
    cellsvg = ""
    for gx in range(8, 80, 6):
        for gy in range(6, 60, 6):
            px, py = gx + 3 + rnd.uniform(-2, 2), gy + 3 + rnd.uniform(-2, 2)
            k = min(seeds, key=lambda s: (s[0] - px) ** 2 + (s[1] - py) ** 2)[2]
            cellsvg += (f'<rect x="{gx}" y="{gy}" width="6" height="6" fill="{CL_COLORS[k]}" stroke="#FFFFFF" '
                        f'stroke-width="0.5"/>')
    body = ('<rect x="1" y="1" width="82" height="62" rx="6" fill="#FFFFFF" stroke="#8A9099" stroke-width="1.1" '
            'stroke-dasharray="4 3"/>'
            f'<defs><clipPath id="{p}c"><path d="{tissue}"/></clipPath></defs>'
            f'<g clip-path="url(#{p}c)">{cellsvg}</g>'
            f'<path d="{tissue}" fill="none" stroke="#7D8590" stroke-width="0.9"/>')
    return svg_doc(84, 64, body)


def icon_selfattn(color):
    xs = [8, 22, 36, 50, 64]
    body = ""
    for i in range(5):
        for j in range(i + 1, 5):
            mx, hgt = (xs[i] + xs[j]) / 2, 4 + 3.2 * (j - i)
            body += (f'<path d="M{xs[i]},21 Q{mx},{21 - 2 * hgt} {xs[j]},21" fill="none" stroke="{color}" '
                     f'stroke-width="0.9" stroke-opacity="{0.9 - 0.13 * (j - i):.2f}"/>')
    body += "".join(f'<circle cx="{x}" cy="21" r="3.2" fill="#FFFFFF" stroke="{color}" stroke-width="1.3"/>'
                    for x in xs)
    return svg_doc(72, 26, body)


# ----------------------------------------------------------------------------------------------------- composite parts
TOK_W, TOK_H, TOK_GAP, ELL_W = 9, 34, 3, 10


def bag(x, y, n, fill, stroke, grad=None, caps=None, ellipsis=True, tok_h=TOK_H):
    """Row of vertical token bars; returns a group shape. ellipsis -> '…' before the last token."""
    parts, cx = [], x
    for k in range(n):
        if ellipsis and k == n - 1:
            parts.append(text(cx - 1, y + tok_h / 2 - 9, ELL_W + 2, 16, "…", fs=12, fc="#444"))
            cx += ELL_W + TOK_GAP
        parts.append(rect(cx, y, TOK_W, tok_h, fill=fill, stroke=stroke, sw=0.9, r=2, grad=grad))
        if caps:
            parts.append(rect(cx + 1, y + 1, TOK_W - 2, 6, fill=caps[k % len(caps)], stroke="none", r=1.5))
        cx += TOK_W + TOK_GAP
    return group(parts)


def heatmap(x, y, w, h, rows, cols, seed):
    rnd = random.Random(seed)
    cw, ch = w / cols, h / rows
    parts = []
    for r in range(rows):
        mu, s = rnd.uniform(0, cols - 1), rnd.uniform(1.0, 2.6)
        vals = [math.exp(-((c - mu) ** 2) / (2 * s * s)) + 0.25 * rnd.random() for c in range(cols)]
        if rnd.random() < 0.5:
            mu2 = rnd.uniform(0, cols - 1)
            vals = [v + 0.6 * math.exp(-((c - mu2) ** 2) / 2) for c, v in enumerate(vals)]
        m = max(vals)
        for c, v in enumerate(vals):
            t = v / m
            idx = min(len(HEAT) - 1, int(t * (len(HEAT) - 1) + 0.5))
            parts.append(rect(x + c * cw, y + r * ch, cw, ch, fill=HEAT[idx], stroke="#FFFFFF", sw=0.5))
    parts.append(rect(x, y, w, h, fill="none", stroke="#5B4466", sw=0.9))
    return group(parts)


def coattn_block(x0, y0, flip, title, q, kv, q_lbl, k_lbl, v_lbl, a_lbl, heat_rows, seed):
    """Co-attention block (MCAT-style). Local layout is written for the un-flipped block (Value on top);
    flip=True mirrors it vertically (Query on top, Value at the bottom)."""
    BW, BH = 360, 300
    Y = (lambda ly, h=0: y0 + BH - ly - h) if flip else (lambda ly, h=0: y0 + ly)
    qf, qs, ql = q
    kf, ks, kl = kv
    rect(x0, y0, BW, BH, fill="#FFFFFF", stroke="#B4BBC4", sw=1.1, r=12)
    text(x0 + 12, Y(7, 22), BW - 24, 22, title, fs=13.5, bold=True, align="left")
    rows = {}
    for name, ly, f, s, lbl in (("V", 40, kf, ks, v_lbl), ("K", 128, kf, ks, k_lbl), ("Q", 222, qf, qs, q_lbl)):
        rows[name] = bag(x0 + 40, Y(ly, TOK_H), 5, f, s)
        lab_y = ly + TOK_H + 2
        text(x0 + 4, Y(lab_y, 17), 132, 17, lbl, fs=12)
    dotp = rect(x0 + 132, Y(170, 44), 76, 44, fill=DOT_F, stroke=DOT_S, sw=1.2, r=6,
                label="\\i{QK}^{⊤}/√\\i{d}", fs=12.5)
    smx = rect(x0 + 226, Y(176, 32), 64, 32, fill=SMX_F, stroke=SMX_S, sw=1.2, r=6, label="softmax", fs=12)
    hm = heatmap(x0 + 224, Y(82, 66), 68, 66, heat_rows, 10, seed)
    text(x0 + 104, Y(90, 40), 114, 40, "co-attention\n" + a_lbl, fs=12, align="right")
    OTX = 232     # otimes centre (local x), under/over the heatmap -> room for the gated residual on the right
    otimes = ellipse(x0 + OTX - 12, Y(45, 24), 24, 24, fill="#FFFFFF", stroke=NEU, sw=1.3, label="⊗", fs=15)
    ky = rows["K"].cy
    qy = rows["Q"].cy
    edge((rows["K"], (1, .5)), (dotp, (.5, 1 if flip else 0)), [(dotp.cx, ky)], color=kl)
    edge((rows["Q"], (1, .5)), (dotp, (.5, 0 if flip else 1)), [(dotp.cx, qy)], color=ql)
    edge((dotp, (1, .5)), (smx, (0, .5)), color=NEU_LINE)
    edge((smx, (.5, 1 if flip else 0)), (hm, (.5, 0 if flip else 1)), color=NEU_LINE)
    edge((rows["V"], (1, .5)), (otimes, (0, .5)), color=kl)
    edge((hm, ((OTX - 224) / 68, 1 if flip else 0)), (otimes, (.5, 0 if flip else 1)), color=NEU_LINE)
    return rows, otimes, dotp


# ===================================================================================================== LAYOUT
# Section panels and headers
def panel(x, y, w, h, dash=None, fill=PANEL_F):
    return rect(x, y, w, h, fill=fill, stroke=PANEL_S, sw=1.2, r=14, dash=dash)


HDR_Y = 8
for (x0, x1, t) in ((6, 154, "Input"), (162, 574, "Bag Construction"), (612, 1000, "Bidirectional Co-Attention"),
                    (1012, 1392, "Set-based MIL Transformers"), (1404, 1644, "Fusion (v3)"),
                    (1404 + FX, 1632 + FX, "Survival Prediction")):
    text(x0, HDR_Y, x1 - x0, 24, t, fs=16.5, bold=True, underline=True)

panel(162, 42, 412, 700)
panel(612, 42, 388, 700, dash="7 4", fill="#F4F6F8")
panel(1012, 42, 380, 700)
panel(1404, 42, 240, 700, fill="#FFFCF3")
panel(1404 + FX, 42, 228, 700)

# ---------------------------------------------------------------- column A: inputs
wsi = image(14, 57, 132, 104, icon_wsi())
text(8, 162, 144, 18, "\\b{Gigapixel WSI}", fs=13)
text(8, 179, 144, 16, "H&E diagnostic slide", fs=11, fc="#555")
rna = image(14, 508, 132, 118, icon_rna())
text(8, 629, 144, 18, "\\b{Bulk RNA-seq}", fs=13)
text(8, 646, 144, 30, "6 MCAT gene families\n+ 330 SurvPath pathways", fs=11, fc="#555")

# ---------------------------------------------------------------- column B, row 1: histology embedding
ROW1 = 109
patches = image(170, ROW1 - 29, 58, 58, icon_patches())
text(160, ROW1 + 31, 78, 16, "\\i{M} patches", fs=11, fc="#555")
conch = trapezoid(250, ROW1 - 37, 76, 74, fill="#DCE8F5", stroke=HIST_S, sw=1.3, label="CONCH\nv1.5", fs=12.5)
text(246, ROW1 + 38, 84, 16, "❄ frozen", fs=11, fc="#555")
phiH = rect(352, ROW1 - 20, 52, 40, fill=HIST_L, stroke=HIST_S, sw=1.3, r=6, label="\\i{φ}_{H}", fs=15)
text(340, ROW1 + 22, 76, 16, "FC + ReLU", fs=11, fc="#555")
Hbag = bag(430, ROW1 - TOK_H / 2, 4, HIST, HIST_S)
text(410, ROW1 - 40, 100, 20, "\\i{H} ∈ ℝ^{\\i{M}×\\i{d}}", fs=13)

edge((wsi, (1, .5)), (patches, (0, .5)), color=HIST_LINE)
edge((patches, (1, .5)), (conch, (0, .5)), color=HIST_LINE)
edge((conch, (1, .5)), (phiH, (0, .5)), color=HIST_LINE)
edge((phiH, (1, .5)), (Hbag, (0, .5)), color=HIST_LINE)

# ---------------------------------------------------------------- column B, row 2: histology prototype queries
sub = rect(170, 166, 398, 150, fill=HIST_LL, stroke="#A9C3E2", sw=1.1, r=10)
text(182, 204, 100, 60, "Histology\nprototype\nqueries", fs=12.5, bold=True, align="left")
asg = image(297, 202, 84, 64, icon_assign())
text(277, 268, 124, 30, "K-Means cluster\nper patch (fixed)", fs=11, fc="#333")
pool = rect(398, 200, 104, 68, fill=HIST_L, stroke=HIST_S, sw=1.3, r=8,
            label="attention pool\nper cluster", fs=11.5)
Qh = bag(516, 238 - TOK_H / 2, 3, HIST, HIST_S, caps=CL_COLORS)
text(498, 258, 82, 34, "\\i{Q}_{hist}\n∈ ℝ^{\\i{K}'×\\i{d}}", fs=12.5)

xraw_x = 339
edge((conch, (1, .5)), (asg, ((xraw_x - asg.x) / asg.w, 0)), [(xraw_x, ROW1)], color=HIST_LINE)
text(xraw_x + 4, 150, 50, 16, "\\i{x}_{raw}", fs=12, align="left", fc=HIST_LINE)
edge((Hbag, (.5, 1)), (pool, ((Hbag.cx - pool.x) / pool.w, 0)), color=HIST_LINE)
edge((asg, (1, (pool.cy - asg.y) / asg.h)), (pool, (0, .5)), color=HIST_LINE)
edge((pool, (1, .5)), (Qh, (0, .5)), color=HIST_LINE)

# ---------------------------------------------------------------- column B, rows 3/4: genomics
ROW3, ROW4 = 470, 671
phiG_back = [rect(300 + 7 - 3.5 * k, ROW3 - 30 - 7 + 3.5 * k, 70, 60, fill=GEN_L, stroke=GEN_S, sw=1.0, r=6)
             for k in range(2)]
phiG = rect(300, ROW3 - 30, 70, 60, fill=GEN_L, stroke=GEN_S, sw=1.3, r=6,
            label="\\s{15}{\\i{φ}_{G}}\n6 × SNN", fs=11.5)
Gsig = bag(412, ROW3 - TOK_H / 2, 6, GEN, GEN_S, caps=SIG_COLORS, ellipsis=False)
text(386, ROW3 - 41, 122, 20, "\\i{G}_{sig} ∈ ℝ^{6×\\i{d}}", fs=13)

tok_back = [rect(300 + 7 - 3.5 * k, ROW4 - 30 - 7 + 3.5 * k, 70, 60, fill=GEN_L, stroke=GEN_S, sw=1.0, r=6)
            for k in range(2)]
tok = rect(300, ROW4 - 30, 70, 60, fill=GEN_L, stroke=GEN_S, sw=1.3, r=6,
           label="\\s{15}{\\i{φ}_{P}}\n\\i{P} × SNN", fs=11.5)
Tbag = bag(412, ROW4 - TOK_H / 2, 5, GEN, GEN_S)
text(390, ROW4 - 41, 122, 20, "\\i{G}_{pw} ∈ ℝ^{\\i{P}×\\i{d}}", fs=13)
text(232, ROW4 + 36, 270, 16, "one SNN per pathway (Hallmarks + Reactome, as in SurvPath)", fs=10.5, fc="#555")

edge((rna, (1, .5)), (phiG, (0, .5)), [(200, rna.cy), (200, ROW3)], color=GEN_LINE)
edge((rna, (1, .5)), (tok, (0, .5)), [(200, rna.cy), (200, ROW4)], color=GEN_LINE)
dot(200, rna.cy, GEN_LINE)
text(206, ROW3 - 18, 92, 16, "\\i{x}_{1}, …, \\i{x}_{6}", fs=12, align="left", fc=GEN_LINE)
text(206, ROW4 - 18, 92, 16, "\\i{x}_{7}, …, \\i{x}_{6+\\i{P}}", fs=12, align="left", fc=GEN_LINE)
edge((phiG, (1, .5)), (Gsig, (0, .5)), color=GEN_LINE)
edge((tok, (1, .5)), (Tbag, (0, .5)), color=GEN_LINE)

# ---------------------------------------------------------------- column C: co-attention blocks
BX = 626
rows1, ot1, dp1 = coattn_block(BX, 52, False, "① Genomics → Histology  (GCA, as in MCAT)",
                          (GEN, GEN_S, GEN_LINE), (HIST, HIST_S, HIST_LINE),
                          "\\i{Q} = \\i{G}_{sig}\\i{W}_{q}", "\\i{K} = \\i{HW}_{k}", "\\i{V} = \\i{HW}_{v}",
                          "\\i{A} ∈ ℝ^{6×\\i{M}}", 6, seed=4)
rows2, ot2, dp2 = coattn_block(BX, 428, True, "② Histology → Pathways  (HCA, new)",
                          (HIST, HIST_S, HIST_LINE), (GEN, GEN_S, GEN_LINE),
                          "\\i{Q} = \\i{Q}_{hist}\\i{W}_{q}", "\\i{K} = \\i{G}_{pw}\\i{W}_{k}", "\\i{V} = \\i{G}_{pw}\\i{W}_{v}",
                          "\\i{A} ∈ ℝ^{\\i{K}'×\\i{P}}", 4, seed=9)

JX = 619          # junction column in front of the co-attention blocks
edge((Hbag, (1, .5)), (rows1["V"], (0, .5)), color=HIST_LINE)
edge((Hbag, (1, .5)), (rows1["K"], (0, .5)), [(JX, ROW1), (JX, rows1["K"].cy)], color=HIST_LINE)
dot(JX, ROW1, HIST_LINE)
edge((Tbag, (1, .5)), (rows2["V"], (0, .5)), color=GEN_LINE)
edge((Tbag, (1, .5)), (rows2["K"], (0, .5)), [(JX, ROW4), (JX, rows2["K"].cy)], color=GEN_LINE)
dot(JX, ROW4, GEN_LINE)

# ② p2g_residual="gated":  Ĝ = LN(Q_hist + tanh(α)·AV)   (simplified: gate box + residual add, LN left out)
RX2 = BX + 330
plus2 = ellipse(RX2 - 11, ot2.cy - 11, 22, 22, fill="#FFFFFF", stroke=NEU, sw=1.3, label="+", fs=15)
gate2 = rect(BX + 254, ot2.cy - 11, 54, 22, fill=GATE_F, stroke=GATE_S, sw=1.2, r=5, label="× tanh \\i{α}", fs=11)
edge((ot2, (1, .5)), (gate2, (0, .5)), color=NEU_LINE)
edge((gate2, (1, .5)), (plus2, (0, .5)), color=NEU_LINE)
q2y = rows2["Q"].cy
edge((dp2.cx, q2y), (plus2, (.5, 0)), [(RX2, q2y)], color=HIST_LINE)
dot(dp2.cx, q2y, HIST_LINE)
text(BX + 186, q2y - 20, 140, 17, "residual  \\i{Q}_{hist}", fs=11.5, fc=HIST_LINE)

QX_HIST, QX_GEN = 600, 586
edge((Qh, (1, .5)), (rows2["Q"], (0, .5)), [(QX_HIST, Qh.cy), (QX_HIST, rows2["Q"].cy)], color=HIST_LINE)

# ---------------------------------------------------------------- column D: MIL transformers
DX = 1030
Hhat = bag(DX, ROW1 - TOK_H / 2, 6, GEN, HIST_S, grad=HIST, ellipsis=False)
text(DX - 16, ROW1 - 40, 104, 20, "\\i{Ĥ} ∈ ℝ^{6×\\i{d}}", fs=13)
text(DX - 18, ROW1 + 20, 108, 30, "genomics-guided\nWSI tokens", fs=10.5, fc="#555")

OMIC_C = 641
Gsig2 = bag(DX, 594, 6, GEN, GEN_S, caps=SIG_COLORS, ellipsis=False)
text(DX - 16, 629, 104, 20, "\\i{G}_{sig} + \\i{τ}_{0}", fs=12.5)
Ghat = bag(DX, 654, 4, HIST, GEN_S, grad=GEN)
text(DX - 16, 689, 104, 20, "\\i{Ĝ} + \\i{τ}_{1}", fs=12.5)
text(DX - 18, 708, 108, 30, "histology-guided\npathway tokens", fs=10.5, fc="#555")


def transformer(x, cy, fill, stroke, sym, name, color):
    box = rect(x, cy - 55, 96, 110, fill=fill, stroke=stroke, sw=1.4, r=10,
               label=f"\\s{{17}}{{\\i{{T}}_{{{sym}}}}}\n{name}\nTransformer\n\\c{{#555}}{{2 layers, 8 heads}}",
               fs=11, valign="top", spacing=6)
    image(x + 12, cy + 26, 72, 24, icon_selfattn(color))
    return box


TH = transformer(1122, ROW1, HIST_L, HIST_S, "H", "Path", HIST_LINE)
TG = transformer(1122, OMIC_C, GEN_L, GEN_S, "G", "Omic", GEN_LINE)
rhoH = rect(1236, ROW1 - 31, 68, 62, fill="#BBD5EF", stroke=HIST_S, sw=1.3, r=8,
            label="\\s{16}{\\i{ρ}_{H}}\ngated\nattn. pool", fs=10.5)
rhoG = rect(1236, OMIC_C - 31, 68, 62, fill="#F5C3BC", stroke=GEN_S, sw=1.3, r=8,
            label="\\s{16}{\\i{ρ}_{G}}\ngated\nattn. pool", fs=10.5)
hvec = rect(1326, ROW1 - 24, 11, 48, fill=HIST, stroke=HIST_S, sw=1.0, r=2)
gvec = rect(1326, OMIC_C - 24, 11, 48, fill=GEN, stroke=GEN_S, sw=1.0, r=2)
text(1306, ROW1 + 27, 52, 18, "\\i{h} ∈ ℝ^{\\i{d}}", fs=12.5)
text(1306, OMIC_C + 27, 52, 18, "\\i{g} ∈ ℝ^{\\i{d}}", fs=12.5)
text(1012, 336, 380, 34, "no positional encoding: token sets are permutation-invariant;\n"
                         "\\i{τ}_{0}, \\i{τ}_{1}: learned token-type embeddings", fs=10.5, fc="#555")

edge((ot1, (1, .5)), (Hhat, (0, .5)), color=NEU_LINE)
edge((plus2, (1, .5)), (Ghat, (0, .5)), color=NEU_LINE)
edge((Hhat, (1, .5)), (TH, (0, .5)), color=HIST_LINE)
edge((Gsig2, (1, .5)), (TG, (0, (Gsig2.cy - TG.y) / TG.h)), color=GEN_LINE)
edge((Ghat, (1, .5)), (TG, (0, (Ghat.cy - TG.y) / TG.h)), color=GEN_LINE)
edge((TH, (1, .5)), (rhoH, (0, .5)), color=HIST_LINE)
edge((TG, (1, .5)), (rhoG, (0, .5)), color=GEN_LINE)
edge((rhoH, (1, .5)), (hvec, (0, .5)), color=HIST_LINE)
edge((rhoG, (1, .5)), (gvec, (0, .5)), color=GEN_LINE)

# ---------------------------------------------------------------- column F (new in v3): fusion
TAPX, VX = 1414, 1606              # tap for the auxiliary heads (before the mask), vertical wire into the fusion frame
for vec, y, mk in ((hvec, ROW1, "h"), (gvec, OMIC_C, "g")):
    col = HIST_LINE if mk == "h" else GEN_LINE
    m = rect(1440, y - 12, 50, 24, fill=MASK_F, stroke=MASK_S, sw=1.2, r=5, dash="3 2",
             label=f"× \\i{{m}}_{{{mk}}}", fs=11.5)
    edge((vec, (1, .5)), (m, (0, .5)), color=col)
    dot(TAPX, y, col)
    if mk == "h":
        mask_h = m
    else:
        mask_g = m
text(1520, ROW1 - 22, 30, 18, "\\i{h̃}", fs=13)
text(1520, OMIC_C + 4, 30, 18, "\\i{g̃}", fs=13)

# auxiliary heads (exist if lambda > 0 or late_gated; aux loss only if lambda > 0), see the un-dropped h / g
auxP = rect(1430, 150, 156, 38, fill="#FFFFFF", stroke=HIST_S, sw=1.2, r=7, dash="5 3",
            label="\\i{ℓ}_{p} = path_head(\\i{h})\n\\c{#666}{\\s{10}{auxiliary head, FC → 4}}", fs=11.5)
auxO = rect(1430, 548, 156, 38, fill="#FFFFFF", stroke=GEN_S, sw=1.2, r=7, dash="5 3",
            label="\\i{ℓ}_{o} = omic_head(\\i{g})\n\\c{#666}{\\s{10}{auxiliary head, FC → 4}}", fs=11.5)
edge((TAPX, ROW1), (auxP, (0, .5)), [(TAPX, auxP.cy)], color=HIST_LINE)
edge((TAPX, OMIC_C), (auxO, (0, .5)), [(TAPX, auxO.cy)], color=GEN_LINE)

# fusion frame with the two alternatives (switch `fusion`)
fr = rect(1422, 214, 214, 314, fill="#FFFFFF", stroke=NEU, sw=1.3, r=10)
text(1422, 217, 214, 18, "\\b{fusion}  (switch)", fs=12)
edge((mask_h, (1, .5)), (fr, ((VX - fr.x) / fr.w, 0)), [(VX, ROW1)], color=HIST_LINE)
edge((mask_g, (1, .5)), (fr, ((VX - fr.x) / fr.w, 1)), [(VX, OMIC_C)], color=GEN_LINE)

# (a) concat (default = v2 / MCAT)
va = rect(1430, 240, 198, 92, fill=NEU_L, stroke="#B5BBC3", sw=1.0, r=8)
text(1436, 243, 190, 16, "\\b{concat}  \\c{#666}{(default, = v2)}", fs=11, align="left")
cat = ellipse(1470 - 12, 290 - 12, 24, 24, fill="#FFFFFF", stroke=NEU, sw=1.3, label="\\b{‖}", fs=12)
text(1434, 263, 24, 18, "\\i{h̃}", fs=12)
text(1434, 299, 24, 18, "\\i{g̃}", fs=12)
edge((1448, 272), (cat, (.5, 0)), [(1470, 272)], color=HIST_LINE, sw=1.3)
edge((1448, 308), (cat, (.5, 1)), [(1470, 308)], color=GEN_LINE, sw=1.3)
mlp = rect(1496, 270, 124, 40, fill="#FFFFFF", stroke=NEU, sw=1.2, r=6, label="Fusion MLP\nFC → \\i{ℓ}", fs=11)
edge((cat, (1, .5)), (mlp, (0, .5)), color=NEU_LINE, sw=1.3)

text(1422, 334, 214, 16, "or", fs=11, fc="#666")

# (b) late_gated (new): logits = omic_head(g~) + tanh(gamma) * path_head(h~)
vb = rect(1430, 352, 198, 168, fill=NEU_L, stroke="#B5BBC3", sw=1.0, r=8)
text(1436, 355, 190, 16, "\\b{late_gated}  \\c{#666}{(new)}", fs=11, align="left")
ph = rect(1454, 378, 74, 24, fill=HIST_L, stroke=HIST_S, sw=1.2, r=5, label="path_head", fs=10.5)
oh = rect(1454, 486, 74, 24, fill=GEN_L, stroke=GEN_S, sw=1.2, r=5, label="omic_head", fs=10.5)
text(1434, 381, 20, 18, "\\i{h̃}", fs=12)
text(1434, 489, 20, 18, "\\i{g̃}", fs=12)
gate = rect(1538, 378, 58, 24, fill=GATE_F, stroke=GATE_S, sw=1.2, r=5, label="× tanh \\i{γ}", fs=11)
plus = ellipse(1567 - 11, 444 - 11, 22, 22, fill="#FFFFFF", stroke=NEU, sw=1.3, label="+", fs=15)
edge((ph, (1, .5)), (gate, (0, .5)), color=HIST_LINE, sw=1.3)
edge((gate, (.5, 1)), (plus, (.5, 0)), color=HIST_LINE, sw=1.3)
edge((oh, (1, .5)), (plus, (.5, 1)), [(1567, oh.cy)], color=GEN_LINE, sw=1.3)
text(1600, 435, 24, 18, "\\i{ℓ}", fs=13)
edge((plus, (1, .5)), (1600, 444), color=NEU_LINE, sw=1.3)
text(1436, 420, 118, 30, "\\i{γ} = 0 at init: starts\nas omic-only model", fs=10, fc="#555", align="left")
text(1436, 454, 118, 26, "heads shared with the\nauxiliary heads", fs=10, fc="#777", align="left")

text(1406, 662, 236, 76, "\\b{modality dropout} (train only):\nw.p. \\i{p} one branch is zeroed,\n"
                         "\\i{m}_{h}, \\i{m}_{g} ∈ {0, 1}, never both.\nauxiliary heads see both branches", fs=10.5,
     fc="#444")

# ---------------------------------------------------------------- column E: survival prediction
EX, EW = 1466 + FX, 148
edge((fr, (1, (444 - fr.y) / fr.h)), (EX, 492), [(EX - 22, 444), (EX - 22, 492)], color=NEU_LINE)
text(EX - 52, 422, 40, 18, "\\i{ℓ}", fs=13)

# hazards bar chart
haz = rect(EX, 428, EW, 128, fill="#FFFFFF", stroke="#C3C9D1", sw=1.0, r=8)
text(EX, 431, EW, 18, "\\i{f}_{haz}(\\i{t}) = σ(logit_{\\i{t}})", fs=12)
ax0x, ax0y = EX + 18, 534
edge((ax0x, ax0y), (EX + EW - 10, ax0y), color="#666", sw=1.0, arrow=True)
edge((ax0x, ax0y), (ax0x, 452), color="#666", sw=1.0, arrow=True)
for k, v in enumerate([0.28, 0.46, 0.66, 0.88]):
    bh = v * 72
    bx = ax0x + 12 + k * 29
    rect(bx, ax0y - bh, 20, bh, fill=["#D9C9E6", "#B99BD2", "#9468B6", "#6B3F92"][k], stroke="#5C3A7E", sw=0.8)
    text(bx - 4, ax0y + 2, 28, 16, f"\\i{{T}}_{{{k + 1}}}", fs=11)

# survival curve
surv = rect(EX, 578, EW, 116, fill="#FFFFFF", stroke="#C3C9D1", sw=1.0, r=8)
text(EX, 580, EW, 18, "\\i{S}(\\i{t}) = ∏_{\\i{u}≤\\i{t}} (1 − \\i{f}_{haz}(\\i{u}))", fs=12)
s0x, s0y = EX + 18, 676
edge((s0x, s0y), (EX + EW - 10, s0y), color="#666", sw=1.0, arrow=True)
edge((s0x, s0y), (s0x, 600), color="#666", sw=1.0, arrow=True)
S = [1.0, 0.80, 0.55, 0.33, 0.18]
xs = [s0x + 2 + 29 * k for k in range(5)] + [s0x + 2 + 29 * 4 + 12]
step = []
for k in range(5):
    y = s0y - 66 * S[k]
    step += [(xs[k], y), (xs[k + 1], y)]
edge(step[0], step[-1], step[1:-1], color="#6B3F92", sw=2.0, arrow=False, rounded=False)

risk = rect(EX, 712, EW, 28, fill="#EFE7F6", stroke="#6B3F92", sw=1.3, r=8,
            label="risk  \\i{r} = − Σ_{\\i{t}} \\i{S}(\\i{t})", fs=12.5)
loss = rect(EX, 190, EW, 76, fill="#FFFFFF", stroke=NEU, sw=1.2, r=8, dash="5 3",
            label="NLL survival loss (4 bins)\n\i{L}(\i{ℓ}) + \i{λ} [\i{L}(\i{ℓ}_{p}) + \i{L}(\i{ℓ}_{o})]\n\c{#666}{\s{10}{\i{λ} = 0: v2 loss}}", fs=11)
edge((haz, (.5, 1)), (surv, (.5, 0)), color=NEU_LINE)
edge((surv, (.5, 1)), (risk, (.5, 0)), color=NEU_LINE)
edge((haz, (1, .45)), (loss, (1, .5)), [(EX + EW + 6, haz.y + .45 * haz.h), (EX + EW + 6, loss.cy)],
     color="#8A9099", sw=1.3, dash="5 3")
text(EX, 268, EW, 16, "training only", fs=10.5, fc="#777")
LOSS_X = EX + EW + 6
edge((auxP, (1, .5)), (loss, (0, .5)), [(EX - 22, auxP.cy), (EX - 22, loss.cy)], color="#8A9099", sw=1.3, dash="5 3",
     jump=True)
edge((auxO, (1, .5)), (loss, (1, .5)), [(LOSS_X, auxO.cy), (LOSS_X, loss.cy)], color="#8A9099", sw=1.3, dash="5 3",
     jump=True)

# ---------------------------------------------------------------- cross-column edges with jumps (drawn last)
edge((Gsig, (1, .5)), (rows1["Q"], (0, .5)), [(QX_GEN, ROW3), (QX_GEN, rows1["Q"].cy)], color=GEN_LINE,
     jump=True)
SKIP_Y = 390
edge((Gsig, (1, .5)), (Gsig2, ((1064 - Gsig2.x) / Gsig2.w, 0)), [(QX_GEN, ROW3), (QX_GEN, SKIP_Y),
                                                                 (1064, SKIP_Y)], color=GEN_LINE, jump=True)
dot(QX_GEN, SKIP_Y, GEN_LINE)
text(700, SKIP_Y - 17, 220, 16, "\\i{G}_{sig} skip connection to the omic branch", fs=11, fc=GEN_LINE)

# ---------------------------------------------------------------- legend
LY = 752
rect(6, LY, W - 14, 102, fill="#FFFFFF", stroke=PANEL_S, sw=1.1, r=10)


def legend_item(x, y, kind, label):
    if kind == "hist":
        rect(x, y - 13, 9, 26, fill=HIST, stroke=HIST_S, sw=0.9, r=2)
    elif kind == "gen":
        rect(x, y - 13, 9, 26, fill=GEN, stroke=GEN_S, sw=0.9, r=2)
    elif kind == "hhat":
        rect(x, y - 13, 9, 26, fill=GEN, stroke=HIST_S, sw=0.9, r=2, grad=HIST)
    elif kind == "ghat":
        rect(x, y - 13, 9, 26, fill=HIST, stroke=GEN_S, sw=0.9, r=2, grad=GEN)
    elif kind == "fixed":
        rect(x - 4, y - 10, 18, 20, fill="#FFFFFF", stroke="#8A9099", sw=1.1, r=3, dash="4 3")
    elif kind == "dot":
        rect(x - 4, y - 9, 22, 18, fill=DOT_F, stroke=DOT_S, sw=1.1, r=4)
    elif kind == "smx":
        rect(x - 4, y - 9, 22, 18, fill=SMX_F, stroke=SMX_S, sw=1.1, r=4)
    elif kind == "otimes":
        ellipse(x - 3, y - 10, 20, 20, label="⊗", fs=12)
    elif kind == "gate":
        rect(x - 4, y - 9, 22, 18, fill=GATE_F, stroke=GATE_S, sw=1.1, r=4)
    elif kind == "mask":
        rect(x - 4, y - 9, 22, 18, fill=MASK_F, stroke=MASK_S, sw=1.1, r=4, dash="3 2")
    elif kind == "aux":
        rect(x - 4, y - 9, 22, 18, fill="#FFFFFF", stroke=NEU, sw=1.1, r=4, dash="5 3")
    elif kind == "plus":
        ellipse(x - 3, y - 10, 20, 20, label="+", fs=13)
    elif kind == "concat":
        ellipse(x - 3, y - 10, 20, 20, label="\\b{‖}", fs=11)
    elif kind == "hline":
        edge((x - 6, y), (x + 20, y), color=HIST_LINE, sw=1.8)
    elif kind == "gline":
        edge((x - 6, y), (x + 20, y), color=GEN_LINE, sw=1.8)
    text(x + 24, y - 10, 230, 20, label, fs=12, align="left")


items = [("hist", "histology embedding"), ("gen", "genomic embedding"),
         ("hhat", "genomics-guided WSI token"), ("ghat", "histology-guided pathway token"),
         ("fixed", "fixed / non-learned (K-Means)"), ("hline", "histology stream"),
         ("dot", "scaled dot product"), ("smx", "softmax"), ("otimes", "matrix product  \\i{AV}"),
         ("concat", "concatenation"), ("gline", "genomic stream"),
         ("gate", "learned gate  tanh(·), init 0"), ("mask", "modality dropout mask (train)"),
         ("aux", "training only (loss, auxiliary heads)")]
cols_x = [22, 260, 498, 736, 974, 1212, 1450]
for k, (kind, lab) in enumerate(items):
    r_, c_ = divmod(k, 6)
    legend_item([22, 330, 638, 946, 1254, 1562][c_], LY + 20 + r_ * 31, kind, lab)
text(W - 14 - 560, LY + 72, 560, 20, "\\i{d} = 256,  \\i{M}: #patches,  \\i{P} = 330: #pathways,  \\i{K}' ≤ \\i{K}: non-empty clusters",
     fs=11.5, fc="#444", align="right")


# ===================================================================================================== EMIT drawio
def drawio_style(s):
    k = s.kind
    kw = s.kw
    if k == "group":
        return "group;connectable=1;"
    if k == "image":
        b64 = base64.b64encode(kw["svg"].encode()).decode()
        return f"shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;verticalAlign=top;image=data:image/svg+xml,{b64};"
    st = []
    if k == "text":
        st.append("text")
    elif k == "ellipse":
        st.append("ellipse")
    elif k == "trap":
        st.append(f"shape=trapezoid;perimeter=trapezoidPerimeter;size={kw['size']};direction=south;fixedSize=0")
    else:
        if kw.get("r"):
            st.append(f"rounded=1;absoluteArcSize=1;arcSize={2 * kw['r']:g}")
        else:
            st.append("rounded=0")
    st.append("html=1")
    st.append(f"fillColor={kw['fill'] if kw['fill'] else 'none'}")
    st.append(f"strokeColor={kw['stroke'] if kw['stroke'] else 'none'}")
    if kw.get("sw"):
        st.append(f"strokeWidth={kw['sw']:g}")
    if kw.get("dash"):
        st.append(f"dashed=1;dashPattern={kw['dash']}")
    if kw.get("grad"):
        st.append(f"gradientColor={kw['grad']};gradientDirection={kw.get('graddir', 'south')}")
    if kw.get("opacity") is not None:
        st.append(f"opacity={kw['opacity']}")
    fstyle = (1 if kw.get("bold") else 0) + (4 if kw.get("underline") else 0)
    st.append(f"fontFamily={FONT_DRAWIO};fontSize={kw.get('fs', 12):g};fontColor={kw.get('fc', '#1F2328')};"
              f"fontStyle={fstyle};align={kw.get('align', 'center')};verticalAlign={kw.get('valign', 'middle')}")
    if kw.get("spacing") is not None:
        st.append(f"spacingTop={kw['spacing']}")
    if kw.get("align") == "left":
        st.append("spacingLeft=2")
    if k == "text":
        st.append("strokeColor=none;fillColor=none;whiteSpace=nowrap")
    return ";".join(st) + ";"


def edge_style(e):
    st = ["html=1", "edgeStyle=none", f"rounded={1 if e['rounded'] else 0}", "arcSize=16",
          f"strokeColor={e['color']}", f"strokeWidth={e['sw']:g}",
          f"endArrow={'block' if e['arrow'] else 'none'}", "endFill=1", "endSize=5",
          f"startArrow={'block' if e['start_arrow'] else 'none'}", "startFill=1", "startSize=5"]
    if e["dash"]:
        st.append(f"dashed=1;dashPattern={e['dash']}")
    if e["jump"]:
        st.append("jumpStyle=arc;jumpSize=10")
    for which, key in (("src", "exit"), ("tgt", "entry")):
        p = e[which]
        if isinstance(p[0], Shape):
            fx, fy = p[1]
            st.append(f"{key}X={fx:.4f};{key}Y={fy:.4f};{key}Dx=0;{key}Dy=0;{key}Perimeter=0")
    return ";".join(st) + ";"


def write_drawio(path):
    mxfile = ET.Element("mxfile", host="Electron", type="device")
    diagram = ET.SubElement(mxfile, "diagram", name="Architecture", id="arch")
    model = ET.SubElement(diagram, "mxGraphModel", dx="1600", dy="900", grid="1", gridSize="2", guides="1",
                          tooltips="1", connect="1", arrows="1", fold="1", page="1", pageScale="1",
                          pageWidth=str(W), pageHeight=str(H), math="0", shadow="0", background="#FFFFFF")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    for s in cells:
        par = s.parent.id if s.parent is not None else "1"
        ox, oy = (s.parent.x, s.parent.y) if s.parent is not None else (0, 0)
        val = to_html(s.kw.get("label", "")) if s.kind not in ("group", "image") else ""
        c = ET.SubElement(root, "mxCell", id=s.id, value=val, style=drawio_style(s), vertex="1", parent=par)
        ET.SubElement(c, "mxGeometry", x=f"{s.x - ox:.2f}", y=f"{s.y - oy:.2f}", width=f"{s.w:.2f}",
                      height=f"{s.h:.2f}", **{"as": "geometry"})
    for e in edges:
        attrs = dict(id=e["id"], value="", style=edge_style(e), edge="1", parent="1")
        if isinstance(e["src"][0], Shape):
            attrs["source"] = e["src"][0].id
        if isinstance(e["tgt"][0], Shape):
            attrs["target"] = e["tgt"][0].id
        c = ET.SubElement(root, "mxCell", **attrs)
        g = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
        if not isinstance(e["src"][0], Shape):
            ET.SubElement(g, "mxPoint", x=f"{e['src'][0]:.2f}", y=f"{e['src'][1]:.2f}", **{"as": "sourcePoint"})
        if not isinstance(e["tgt"][0], Shape):
            ET.SubElement(g, "mxPoint", x=f"{e['tgt'][0]:.2f}", y=f"{e['tgt'][1]:.2f}", **{"as": "targetPoint"})
        if e["pts"]:
            arr = ET.SubElement(g, "Array", **{"as": "points"})
            for (x, y) in e["pts"]:
                ET.SubElement(arr, "mxPoint", x=f"{x:.2f}", y=f"{y:.2f}")
    ET.indent(mxfile)
    ET.ElementTree(mxfile).write(path, encoding="utf-8", xml_declaration=False)


# ===================================================================================================== EMIT svg
_grads = {}


def svg_text(s):
    kw = s.kw
    label = kw.get("label", "")
    if not label:
        return ""
    fs = kw.get("fs", 12)
    lines = parse(label)
    sizes = [max([fs] + [st.get("size", fs) for _, st in ln]) for ln in lines]
    lhs = [1.2 * z for z in sizes]
    total = sum(lhs)
    sp = 2
    valign = kw.get("valign", "middle")
    if valign == "top":
        top = s.y + sp + (kw.get("spacing") or 0)
    elif valign == "bottom":
        top = s.b - sp - total
    else:
        top = s.cy - total / 2
    align = kw.get("align", "center")
    if align == "left":
        ax, anchor = s.x + sp + 2, "start"
    elif align == "right":
        ax, anchor = s.r - sp, "end"
    else:
        ax, anchor = s.cx, "middle"
    out = []
    weight = "bold" if kw.get("bold") else "normal"
    deco = ' text-decoration="underline"' if kw.get("underline") else ""
    y = top
    for ln, z, lh in zip(lines, sizes, lhs):
        base = y + (lh - 1.117 * z) / 2 + 0.905 * z
        spans, shift = [], 0.0
        for t, st in ln:
            size = st.get("size", fs)
            target = 0.0
            if st.get("sub"):
                target, size = 0.28 * size, 0.72 * size
            elif st.get("sup"):
                target, size = -0.40 * size, 0.72 * size
            dy = target - shift
            shift = target
            a = [f'font-size="{size:.2f}"']
            if dy:
                a.append(f'dy="{dy:.2f}"')
            if st.get("i"):
                a.append('font-style="italic"')
            if st.get("b"):
                a.append('font-weight="bold"')
            if "color" in st:
                a.append(f'fill="{st["color"]}"')
            spans.append(f'<tspan {" ".join(a)}>{escape(t)}</tspan>')
        out.append(f'<text x="{ax:.2f}" y="{base:.2f}" text-anchor="{anchor}" font-family="{FONT_SVG}" '
                   f'font-size="{fs}" font-weight="{weight}" fill="{kw.get("fc", "#1F2328")}"{deco} '
                   f'xml:space="preserve">{"".join(spans)}</text>')
        y += lh
    return "".join(out)


def paint(kw):
    fill = kw.get("fill") or "none"
    if kw.get("grad") and fill != "none":
        key = (fill, kw["grad"])
        if key not in _grads:
            _grads[key] = f"gr{len(_grads)}"
        fill = f"url(#{_grads[key]})"
    a = f'fill="{fill}" stroke="{kw.get("stroke") or "none"}"'
    if kw.get("stroke") and kw.get("stroke") != "none":
        a += f' stroke-width="{kw.get("sw", 1)}"'
        if kw.get("dash"):
            a += f' stroke-dasharray="{kw["dash"]}"'
    return a


def svg_shape(s):
    kw = s.kw
    if s.kind == "group":
        return ""
    if s.kind == "image":
        inner = kw["svg"]
        vb = inner[inner.index('viewBox="') + 9:]
        vb = vb[:vb.index('"')]
        body = inner[inner.index(">") + 1: inner.rindex("</svg>")]
        return (f'<svg x="{s.x:.2f}" y="{s.y:.2f}" width="{s.w:.2f}" height="{s.h:.2f}" viewBox="{vb}" '
                f'overflow="visible">{body}</svg>')
    out = ""
    if s.kind == "rect":
        r = kw.get("r", 0)
        r = min(r, s.w / 2, s.h / 2)
        out = (f'<rect x="{s.x:.2f}" y="{s.y:.2f}" width="{s.w:.2f}" height="{s.h:.2f}" rx="{r:g}" '
               f'{paint(kw)}/>')
    elif s.kind == "ellipse":
        out = f'<ellipse cx="{s.cx:.2f}" cy="{s.cy:.2f}" rx="{s.w / 2:.2f}" ry="{s.h / 2:.2f}" {paint(kw)}/>'
    elif s.kind == "trap":
        d = kw["size"] * s.h
        out = (f'<polygon points="{s.x:.2f},{s.y:.2f} {s.r:.2f},{s.y + d:.2f} {s.r:.2f},{s.b - d:.2f} '
               f'{s.x:.2f},{s.b:.2f}" {paint(kw)} stroke-linejoin="round"/>')
    return out + svg_text(s)


def seg_intersections(e, prior):
    """Perpendicular crossings of e's segments with earlier edges -> {segment index: [points]}."""
    pts = [endpoint(e["src"])] + e["pts"] + [endpoint(e["tgt"])]
    res = {}
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        for o in prior:
            ops = [endpoint(o["src"])] + o["pts"] + [endpoint(o["tgt"])]
            for j in range(len(ops) - 1):
                c, d = ops[j], ops[j + 1]
                if abs(a[1] - b[1]) < 1e-6 and abs(c[0] - d[0]) < 1e-6:      # e horizontal, o vertical
                    x, y = c[0], a[1]
                    if (min(a[0], b[0]) + 8 < x < max(a[0], b[0]) - 8) and (min(c[1], d[1]) < y < max(c[1], d[1])):
                        res.setdefault(i, []).append((x, y))
                elif abs(a[0] - b[0]) < 1e-6 and abs(c[1] - d[1]) < 1e-6:    # e vertical, o horizontal
                    x, y = a[0], c[1]
                    if (min(a[1], b[1]) + 8 < y < max(a[1], b[1]) - 8) and (min(c[0], d[0]) < x < max(c[0], d[0])):
                        res.setdefault(i, []).append((x, y))
    return res


def svg_edge(e, prior):
    pts = [endpoint(e["src"])] + e["pts"] + [endpoint(e["tgt"])]
    jumps = seg_intersections(e, prior) if e["jump"] else {}
    R = 8 if e["rounded"] else 0
    J = 5
    d = f"M{pts[0][0]:.2f},{pts[0][1]:.2f}"
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        L = math.dist(a, b)
        if L < 1e-9:
            continue
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        for (x, y) in sorted(jumps.get(i, []), key=lambda p: math.dist(a, p)):
            p0 = (x - ux * J, y - uy * J)
            p1 = (x + ux * J, y + uy * J)
            sweep = 1 if ux > 0 or uy < 0 else 0
            d += f" L{p0[0]:.2f},{p0[1]:.2f} A{J},{J} 0 0 {sweep} {p1[0]:.2f},{p1[1]:.2f}"
        if i < len(pts) - 2 and R:
            c = pts[i + 2]
            L2 = math.dist(b, c)
            r = min(R, L / 2, L2 / 2)
            vx, vy = (c[0] - b[0]) / L2, (c[1] - b[1]) / L2
            q0 = (b[0] - ux * r, b[1] - uy * r)
            q1 = (b[0] + vx * r, b[1] + vy * r)
            d += f" L{q0[0]:.2f},{q0[1]:.2f} Q{b[0]:.2f},{b[1]:.2f} {q1[0]:.2f},{q1[1]:.2f}"
        else:
            d += f" L{b[0]:.2f},{b[1]:.2f}"
    col = e["color"]
    mk = f'marker-end="url(#ar{col[1:]})"' if e["arrow"] else ""
    if e["start_arrow"]:
        mk += f' marker-start="url(#as{col[1:]})"'
    dash = f' stroke-dasharray="{e["dash"]}"' if e["dash"] else ""
    return (f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{e["sw"]}" stroke-linejoin="round" '
            f'{mk}{dash}/>')


def write_svg(path):
    body = []
    for s in cells:
        body.append(svg_shape(s))
    edge_svg = []
    for k, e in enumerate(edges):
        edge_svg.append(svg_edge(e, edges[:k]))
    # edges are drawn above panels but below tokens? -> keep drawio order: vertices first, then edges.
    defs = []
    for col in sorted({e["color"] for e in edges}):
        defs.append(f'<marker id="ar{col[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8.5" '
                    f'markerHeight="8.5" markerUnits="userSpaceOnUse" orient="auto">'
                    f'<path d="M0,0.8 L10,5 L0,9.2 z" fill="{col}"/></marker>')
    for (c1, c2), gid in _grads.items():
        defs.append(f'<linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{c1}"/>'
                    f'<stop offset="1" stop-color="{c2}"/></linearGradient>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           f'<defs>{"".join(defs)}</defs><rect width="{W}" height="{H}" fill="#FFFFFF"/>'
           f'{"".join(body)}{"".join(edge_svg)}</svg>')
    Path(path).write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    write_drawio(OUT / f"{NAME}.drawio")
    write_svg(OUT / f"{NAME}.svg")
    print("written:", OUT / f"{NAME}.drawio", OUT / f"{NAME}.svg")
