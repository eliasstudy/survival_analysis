#!/usr/bin/env python3
"""Simplified architecture figure of the own model (v5) for the paper: same style as ../mcat_bidirectional_families_g2p_v5,
but without formulas and explanatory text. Symbols as in ../../Paper/paper.tex (G, H, Q, \\hat H, \\hat G, lambda, epsilon, T, rho).

One geometry spec -> .drawio (editable) and .svg (rendered to PNG / PDF by render_figure.sh), identical layout.
Label mini-markup:  _{sub}  ^{sup}  \\i{italic}  \\b{bold}  \\s{11}{font size}  \\c{#hex}{colour}   newline = line break
"""
import base64
import math
import random
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent
NAME = "mcat_bidirectional_families_g2p_simple"
W, H = 1460, 700
FONT_DRAWIO = "Helvetica"
FONT_SVG = "Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"

# ----------------------------------------------------------------------------------------------------------------- colours
HIST, HIST_S, HIST_L, HIST_LL, HIST_LINE = "#6AA6DE", "#2D5F93", "#D6E7F7", "#EEF5FC", "#2F6DB0"
GEN, GEN_S, GEN_L, GEN_LL, GEN_LINE = "#EE8A7E", "#A63A30", "#FADAD5", "#FDF0EE", "#C0463B"
NEU, NEU_L, NEU_LINE = "#5B6169", "#EEF0F2", "#4F555C"
DOT_F, DOT_S = "#E6DCF0", "#8E6BB0"          # dot product
SMX_F, SMX_S = "#DDEFD8", "#6A9E5B"          # softmax
GATE_F, GATE_S = "#FFF1CC", "#C99A2E"        # learned gate tanh(.)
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
    """One bar per gene family (colours = caps of the gene-family tokens)."""
    body = '<rect x="1" y="1" width="130" height="90" rx="6" fill="#FFFFFF" stroke="#B8BEC6" stroke-width="1.2"/>'
    body += '<line x1="12" y1="8" x2="12" y2="84" stroke="#1F2328" stroke-width="1.2"/>'
    for r, ln in enumerate([92, 54, 74, 108, 38, 64]):
        body += f'<rect x="12.6" y="{10.5 + r * 12.4:.1f}" width="{ln}" height="9" fill="{SIG_COLORS[r]}"/>'
    return svg_doc(132, 92, body)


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


def coattn_block(x0, y0, flip, title, q, kv, heat_rows, heat_cols, seed):
    """Co-attention block. Local layout is written for the un-flipped block (Value on top);
    flip=True mirrors it vertically (Query on top, Value at the bottom)."""
    Y = (lambda ly, h=0: y0 + BH - ly - h) if flip else (lambda ly, h=0: y0 + ly)
    qf, qs, ql = q
    kf, ks, kl = kv
    rect(x0, y0, BW, BH, fill="#FFFFFF", stroke="#B4BBC4", sw=1.1, r=12)
    text(x0 + 10, Y(5, 24), BW - 24, 24, title, fs=FS, bold=True, align="left")
    rows = {}
    for name, ly, f, s in (("Value", 38, kf, ks), ("Key", 116, kf, ks), ("Query", 200, qf, qs)):
        if f == GEN:      # the 6 gene-family tokens
            rows[name] = bag(x0 + 34, Y(ly, TOK_H), 6, f, s, caps=SIG_COLORS, ellipsis=False)
        else:             # patches (plain) or tissue clusters (coloured caps)
            cl = name == "Query"
            rows[name] = bag(x0 + (40 if cl else 34), Y(ly, TOK_H), 4 if cl else 5, f, s, caps=CL_COLORS if cl else None)
        text(x0 + 34, Y(ly + TOK_H + 1, 20), 69, 20, name, fs=FS - 1)
    dotp = rect(x0 + 122, Y(156, 38), 38, 38, fill=DOT_F, stroke=DOT_S, sw=1.2, r=6, label="⊗", fs=19)
    smx = rect(x0 + 178, Y(159, 32), 68, 32, fill=SMX_F, stroke=SMX_S, sw=1.2, r=6, label="softmax", fs=FS - 1)
    hm = heatmap(x0 + 178, Y(84, 60), 68, 60, heat_rows, heat_cols, seed)
    otimes = rect(hm.cx - 13, Y(42, 26), 26, 26, fill=DOT_F, stroke=DOT_S, sw=1.2, r=6, label="⊗", fs=17)
    near, far = (1, 0) if flip else (0, 1)
    edge((rows["Key"], (1, .5)), (dotp, (.5, near)), [(dotp.cx, rows["Key"].cy)], color=kl)
    edge((rows["Query"], (1, .5)), (dotp, (.5, far)), [(dotp.cx, rows["Query"].cy)], color=ql)
    edge((dotp, (1, .5)), (smx, (0, .5)), color=NEU_LINE)
    edge((smx, (.5, near)), (hm, (.5, far)), color=NEU_LINE)
    edge((rows["Value"], (1, .5)), (otimes, (0, .5)), color=kl)
    edge((hm, (.5, near)), (otimes, (.5, far)), color=NEU_LINE)
    return rows, otimes


# ===================================================================================================== LAYOUT
FS, FV = 17, 20          # font size of words / of variables
BW, BH = 374, 278        # co-attention block
PY, PH = 38, 610         # section panels


def panel(x, w, dash=None, fill=PANEL_F):
    return rect(x, PY, w, PH, fill=fill, stroke=PANEL_S, sw=1.2, r=14, dash=dash)


for (x0, x1, t) in ((6, 138, "Input"), (150, 530, "Bag Construction"), (574, 972, "Bidirectional Co-Attention"),
                    (984, 1284, "Set-based MIL Transformers"), (1296, 1454, "Prediction")):
    text(x0, 6, x1 - x0, 26, t, fs=19, bold=True, underline=True)

panel(150, 380)
panel(574, 398, dash="7 4", fill="#F4F6F8")
panel(984, 300)
panel(1296, 158)

BX, B1Y, B2Y = 586, 46, 362
ROW1 = B1Y + 55          # = Value row of block 1
ROW3 = B2Y + BH - 133    # = Key row of block 2

# ---------------------------------------------------------------- column A: inputs
wsi = image(6, ROW1 - 52, 132, 104, icon_wsi())
text(6, ROW1 + 50, 132, 24, "WSI", fs=FS, bold=True)
rna = image(6, ROW3 - 46, 132, 92, icon_rna())
text(6, ROW3 + 50, 132, 24, "Bulk RNA-seq", fs=FS, bold=True)

# ---------------------------------------------------------------- column B, row 1: patch embeddings H
patches = image(158, ROW1 - 29, 58, 58, icon_patches())
conch = trapezoid(234, ROW1 - 40, 74, 80, fill="#DCE8F5", stroke=HIST_S, sw=1.3, label="CONCH", fs=FS - 1)
fc = rect(326, ROW1 - 20, 38, 40, fill=HIST_L, stroke=HIST_S, sw=1.3, r=6, label="FC", fs=FS)
Hbag = bag(384, ROW1 - TOK_H / 2, 4, HIST, HIST_S)
text(Hbag.cx - 30, ROW1 - 45, 60, 26, "\\i{H}", fs=FV)

edge((wsi, (1, .5)), (patches, (0, .5)), color=HIST_LINE)
edge((patches, (1, .5)), (conch, (0, .5)), color=HIST_LINE)
edge((conch, (1, .5)), (fc, (0, .5)), color=HIST_LINE)
edge((fc, (1, .5)), (Hbag, (0, .5)), color=HIST_LINE)

# ---------------------------------------------------------------- column B, row 2: tissue-cluster tokens Q
rect(158, 178, 364, 118, fill=HIST_LL, stroke="#A9C3E2", sw=1.1, r=10)
QY = 227
asg = image(conch.cx - 42, QY - 32, 84, 64, icon_assign())
text(conch.cx - 80, QY + 36, 160, 24, "\\i{k}-means clusters", fs=FS - 1)
pool = rect(Hbag.cx - 43, QY - 28, 86, 56, fill=HIST_L, stroke=HIST_S, sw=1.3, r=8, label="attention\npooling", fs=FS - 1)
Qh = bag(472, QY - TOK_H / 2, 3, HIST, HIST_S, caps=[CL_COLORS[0], CL_COLORS[1], CL_COLORS[3]])
text(Qh.cx - 25, QY + 19, 50, 26, "\\i{Q}", fs=FV)

edge((conch, (.5, .9)), (asg, (.5, 0)), color=HIST_LINE)      # clusters use the CONCH features, not H
edge((Hbag, (.5, 1)), (pool, (.5, 0)), color=HIST_LINE)
edge((asg, (1, .5)), (pool, (0, .5)), color=HIST_LINE)
edge((pool, (1, .5)), (Qh, (0, .5)), color=HIST_LINE)

# ---------------------------------------------------------------- column B, row 3: gene-family tokens G
for k in range(2):
    rect(conch.cx - 33 + 8 - 4 * k, ROW3 - 28 - 8 + 4 * k, 66, 56, fill=GEN_L, stroke=GEN_S, sw=1.0, r=6)
snn = rect(conch.cx - 33, ROW3 - 28, 66, 56, fill=GEN_L, stroke=GEN_S, sw=1.3, r=6, label="SNNs", fs=FS)
Gbag = bag(384, ROW3 - TOK_H / 2, 6, GEN, GEN_S, caps=SIG_COLORS, ellipsis=False)
text(Gbag.cx - 30, ROW3 - 45, 60, 26, "\\i{G}", fs=FV)
edge((rna, (1, .5)), (snn, (0, .5)), color=GEN_LINE)
edge((snn.r + 8, ROW3), (Gbag, (0, .5)), color=GEN_LINE)      # starts behind the stack

# ---------------------------------------------------------------- column C: co-attention blocks
rows1, ot1 = coattn_block(BX, B1Y, False, "① Genes query patches", (GEN, GEN_S, GEN_LINE),
                          (HIST, HIST_S, HIST_LINE), 6, 10, seed=4)
rows2, ot2 = coattn_block(BX, B2Y, True, "② Clusters query genes", (HIST, HIST_S, HIST_LINE),
                          (GEN, GEN_S, GEN_LINE), 4, 6, seed=9)

JX = 580                 # junction column in front of the co-attention blocks
edge((Hbag, (1, .5)), (rows1["Value"], (0, .5)), color=HIST_LINE)
edge((Hbag, (1, .5)), (rows1["Key"], (0, .5)), [(JX, ROW1), (JX, rows1["Key"].cy)], color=HIST_LINE)
dot(JX, ROW1, HIST_LINE)
edge((Gbag, (1, .5)), (rows2["Key"], (0, .5)), color=GEN_LINE)
edge((Gbag, (1, .5)), (rows2["Value"], (0, .5)), [(JX, ROW3), (JX, rows2["Value"].cy)], color=GEN_LINE)
dot(JX, ROW3, GEN_LINE)

# Residuals branch off in front of the token bags: they carry the unprojected G / Q.
TAPX, RX = BX + 16, BX + 313


def plus(cy):
    return ellipse(RX - 11, cy - 11, 22, 22, fill="#FFFFFF", stroke=NEU, sw=1.3, label="+", fs=17)


def gate(cx, cy, k):
    return rect(cx - 29, cy - 13, 58, 26, fill=GATE_F, stroke=GATE_S, sw=1.2, r=5, label=f"tanh \\i{{λ}}_{{{k}}}", fs=15)


# direction 1:  Ĥ = CA_1(G, H) + tanh(λ_1) G
q1y, res1y = rows1["Query"].cy, B1Y + 265
plus1, gate1 = plus(ot1.cy), gate(RX, B1Y + 175, 1)
edge((ot1, (1, .5)), (plus1, (0, .5)), color=NEU_LINE)
edge((TAPX, q1y), (gate1, (.5, 1)), [(TAPX, res1y), (RX, res1y)], color=GEN_LINE)
edge((gate1, (.5, 0)), (plus1, (.5, 1)), color=GEN_LINE)
dot(TAPX, q1y, GEN_LINE)

# direction 2:  Ĝ = LN(Q + tanh(λ_2) CA_2(Q, G))
q2y, res2y = rows2["Query"].cy, B2Y + BH - 265
plus2, gate2 = plus(ot2.cy), gate(BX + 264, ot2.cy, 2)
ln = rect(BX + 335, ot2.cy - 13, 30, 26, fill=NEU_L, stroke=NEU, sw=1.2, r=5, label="LN", fs=15)
edge((ot2, (1, .5)), (gate2, (0, .5)), color=NEU_LINE)
edge((gate2, (1, .5)), (plus2, (0, .5)), color=NEU_LINE)
edge((plus2, (1, .5)), (ln, (0, .5)), color=NEU_LINE)
edge((TAPX, q2y), (plus2, (.5, 0)), [(TAPX, res2y), (RX, res2y)], color=HIST_LINE)
dot(TAPX, q2y, HIST_LINE)

QX_HIST, QX_GEN = 560, 545
edge((Qh, (1, .5)), (rows2["Query"], (0, .5)), [(QX_HIST, Qh.cy), (QX_HIST, rows2["Query"].cy)], color=HIST_LINE)

# ---------------------------------------------------------------- column D: MIL transformers
DX = 1002
Hhat = bag(DX, ROW1 - TOK_H / 2, 6, GEN, HIST_S, grad=HIST, ellipsis=False)
text(Hhat.cx - 30, ROW1 - 46, 60, 26, "\\i{Ĥ}", fs=FV)
Gskip = bag(DX, ot2.cy - 84 - TOK_H / 2, 6, GEN, GEN_S, caps=SIG_COLORS, ellipsis=False)
text(Gskip.cx - 45, Gskip.b + 1, 90, 26, "\\i{G} + 𝝐_{1}", fs=FV - 1)
Ghat = bag(DX + 5, ot2.cy - TOK_H / 2, 4, HIST, GEN_S, grad=GEN)
text(Gskip.cx - 45, Ghat.b + 1, 90, 26, "\\i{Ĝ} + 𝝐_{2}", fs=FV - 1)
OMIC_C = (Gskip.cy + Ghat.cy) / 2


def branch(cy, fill, fill2, stroke, tok, sym, color):
    """Transformer -> attention pooling -> one vector."""
    tr = rect(1094, cy - 55, 84, 110, fill=fill, stroke=stroke, sw=1.4, r=10)
    text(1094, cy - 42, 74, 40, "𝒯", fs=27)
    text(1134, cy - 25, 24, 26, f"\\i{{{sym}}}", fs=18)
    image(1100, cy + 14, 72, 26, icon_selfattn(color))
    rho = rect(1196, cy - 29, 46, 58, fill=fill2, stroke=stroke, sw=1.3, r=8, label=f"\\i{{ρ}}_{{\\i{{{sym}}}}}", fs=23)
    vec = rect(1260, cy - 24, 11, 48, fill=tok, stroke=stroke, sw=1.0, r=2)
    edge((tr, (1, .5)), (rho, (0, .5)), color=color)
    edge((rho, (1, .5)), (vec, (0, .5)), color=color)
    return tr, vec


TH, hvec = branch(ROW1, HIST_L, "#BBD5EF", HIST_S, HIST, "H", HIST_LINE)
TG, gvec = branch(OMIC_C, GEN_L, "#F5C3BC", GEN_S, GEN, "G", GEN_LINE)
edge((plus1, (1, .5)), (Hhat, (0, .5)), color=NEU_LINE)
edge((ln, (1, .5)), (Ghat, (0, .5)), color=NEU_LINE)
edge((Hhat, (1, .5)), (TH, (0, .5)), color=HIST_LINE)
for b in (Gskip, Ghat):
    edge((b, (1, .5)), (TG, (0, (b.cy - TG.y) / TG.h)), color=GEN_LINE)

# ---------------------------------------------------------------- column E: prediction
CC, EX, EW = 1316, 1346, 100
mlp = rect(EX, 160, EW, 42, fill=NEU_L, stroke=NEU, sw=1.3, r=8, label="MLP", fs=FS)
cat = ellipse(CC - 14, mlp.cy - 14, 28, 28, fill="#FFFFFF", stroke=NEU, sw=1.4, label="\\b{‖}", fs=15)
edge((hvec, (1, .5)), (cat, (.5, 0)), [(CC, ROW1)], color=HIST_LINE)
edge((gvec, (1, .5)), (cat, (.5, 1)), [(CC, OMIC_C)], color=GEN_LINE)
edge((cat, (1, .5)), (mlp, (0, .5)), color=NEU_LINE)


def chart(y, title):
    box = rect(EX, y, EW, 112, fill="#FFFFFF", stroke="#C3C9D1", sw=1.0, r=8)
    text(EX, y + 4, EW, 22, title, fs=FS - 1)
    ox, oy = EX + 12, y + 100
    edge((ox, oy), (EX + EW - 6, oy), color="#666666", sw=1.0)
    edge((ox, oy), (ox, y + 30), color="#666666", sw=1.0)
    return box, ox, oy


haz, ox, oy = chart(226, "Hazard")
for k, v in enumerate([0.28, 0.46, 0.66, 0.88]):
    rect(ox + 6 + k * 18, oy - v * 64, 13, v * 64, fill=["#D9C9E6", "#B99BD2", "#9468B6", "#6B3F92"][k],
         stroke="#5C3A7E", sw=0.8)
surv, ox, oy = chart(362, "Survival")
step = []
for k, s in enumerate([1.0, 0.72, 0.45, 0.2]):
    step += [(ox + 2 + 18 * k, oy - 60 * s), (ox + 2 + 18 * (k + 1), oy - 60 * s)]
edge(step[0], step[-1], step[1:-1], color="#6B3F92", sw=2.0, arrow=False, rounded=False)
risk = rect(EX, 498, EW, 36, fill="#EFE7F6", stroke="#6B3F92", sw=1.3, r=8, label="Risk", fs=FS)
for a, b in ((mlp, haz), (haz, surv), (surv, risk)):
    edge((a, (.5, 1)), (b, (.5, 0)), color=NEU_LINE)

# ---------------------------------------------------------------- cross-column edges with jumps (drawn last)
edge((Gbag, (1, .5)), (rows1["Query"], (0, .5)), [(QX_GEN, ROW3), (QX_GEN, q1y)], color=GEN_LINE, jump=True)
SKIP_Y = (B1Y + BH + B2Y) / 2
edge((QX_GEN, SKIP_Y), (Gskip, (.5, 0)), [(Gskip.cx, SKIP_Y)], color=GEN_LINE, jump=True)
dot(QX_GEN, SKIP_Y, GEN_LINE)
dot(QX_GEN, ROW3, GEN_LINE)

# ---------------------------------------------------------------- legend
LY = 678
for x, kind, lab in ((262, "hist", "histology"), (412, "gen", "genomics"), (562, "otimes", "matrix product"),
                     (752, "gate", "learned gate"), (922, "concat", "concatenation")):
    if kind in ("hist", "gen"):
        f, s = (HIST, HIST_S) if kind == "hist" else (GEN, GEN_S)
        rect(x + 11, LY - 13, 9, 26, fill=f, stroke=s, sw=0.9, r=2)
    elif kind == "otimes":
        rect(x, LY - 11, 22, 22, fill=DOT_F, stroke=DOT_S, sw=1.1, r=5, label="⊗", fs=15)
    elif kind == "gate":
        rect(x - 4, LY - 10, 26, 20, fill=GATE_F, stroke=GATE_S, sw=1.1, r=4)
    else:
        ellipse(x, LY - 11, 22, 22, label="\\b{‖}", fs=12)
    text(x + 26, LY - 12, 140, 24, lab, fs=FS - 1, align="left")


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
