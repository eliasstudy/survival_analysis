#!/usr/bin/env python3
"""Simplified architecture figure of the own model (v5) for the paper.

Reuses the drawing helpers of ../../../figures/mcat_bidirectional_families_g2p_v5/make_architecture_figure.py (full figure) and
replaces its layout. Symbols follow paper.tex (gates lambda_1/lambda_2, type embeddings epsilon_1/epsilon_2, L' clusters).
Yellow = added to MCAT.

Run:  python3 make_bidirectional_figure.py     -> bidirectional_mcat.drawio / .svg / .pdf (PDF via inkscape)
"""
import importlib.util
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "figures/mcat_bidirectional_families_g2p_v5/make_architecture_figure.py"
spec = importlib.util.spec_from_file_location("fullfig", SRC)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)      # builds the full layout in memory, nothing is written
F.cells.clear()
F.edges.clear()
F._grads.clear()
F.W, F.H = 1184, 404
NAME = "bidirectional_mcat"

rect, text, ellipse, edge, bag, image, dot = F.rect, F.text, F.ellipse, F.edge, F.bag, F.image, F.dot
HIST, HIST_S, HIST_L, HL = F.HIST, F.HIST_S, F.HIST_L, F.HIST_LINE
GEN, GEN_S, GEN_L, GL = F.GEN, F.GEN_S, F.GEN_L, F.GEN_LINE
NEW_F, NEW_S, NL = "#FFF6DA", "#C99A2E", F.NEU_LINE
FS = 17
Y1, YQ, Y2, YG, YS = 92, 204, 288, 316, 362     # rows: histology, cluster queries, output of (2), genes, gene skip

# ------------------------------------------------------------------------------------------- inputs and encoders
rect(112, 150, 290, 108, fill=NEW_F, stroke=NEW_S, sw=1.1, r=10)                      # new: cluster queries
wsi = image(4, Y1 - 39, 98, 77, F.icon_wsi())
text(4, Y1 + 40, 98, 22, "\\b{WSI}", fs=FS)
conch = F.trapezoid(126, Y1 - 36, 84, 72, fill="#DCE8F5", stroke=HIST_S, sw=1.3, label="CONCH\n+ FC", fs=FS - 1, size=0.14)
H = bag(246, Y1 - 17, 4, HIST, HIST_S)
text(222, Y1 - 46, 112, 24, "\\i{H}  (\\i{M} patches)", fs=FS)

asg = image(122, YQ - 29, 76, 58, F.icon_assign())
text(116, YQ + 30, 180, 22, "\\i{k}-means clusters", fs=FS - 1, align="left")
pool = rect(220, YQ - 25, 92, 50, fill=HIST_L, stroke=HIST_S, sw=1.3, r=7, label="attention\npooling", fs=FS - 1)
Q = bag(336, YQ - 17, 3, HIST, HIST_S, caps=F.CL_COLORS)
text(316, YQ + 20, 92, 24, "\\i{Q}  (\\i{L}' ≤ 8)", fs=FS)

names = ["#E15759", "#F28E2B", "#EDC948", "#59A14F", "#B07AA1", "#9C755F"]
rect(14, YG - 36, 78, 72, fill="#FFFFFF", stroke="#B8BEC6", sw=1.1, r=6)
for k, (c, ln) in enumerate(zip(names, (52, 32, 43, 62, 24, 38))):
    rect(20, YG - 30 + 10.4 * k, ln, 7, fill=c)
text(0, YG + 38, 112, 22, "\\b{RNA-seq}", fs=FS)
text(0, YG + 58, 112, 20, "6 gene families", fs=FS - 2.5, fc="#555")
rna = rect(14, YG - 36, 78, 72)
for k in (2, 1):
    rect(130 + 4 * k, YG - 25 - 4 * k, 76, 50, fill=GEN_L, stroke=GEN_S, sw=1.0, r=6)
snn = rect(130, YG - 25, 76, 50, fill=GEN_L, stroke=GEN_S, sw=1.3, r=6, label="6 × SNN", fs=FS)
G = bag(246, YG - 17, 6, GEN, GEN_S, caps=F.SIG_COLORS, ellipsis=False)
text(226, YG + 19, 110, 24, "\\i{G}  (6 tokens)", fs=FS)

edge((wsi, (1, .5)), (conch, (0, .5)), color=HL)
edge((conch, (1, .5)), (H, (0, .5)), color=HL)
edge((conch, (34 / 84, .93)), (asg, (38 / 76, 0)), color=HL)
edge((asg, (1, .5)), (pool, (0, .5)), color=HL)
edge((H, (.35, 1)), (pool, ((H.x + .35 * H.w - pool.x) / pool.w, 0)), color=HL)
edge((pool, (1, .5)), (Q, (0, .5)), color=HL)
edge((rna, (1, .5)), (snn, (0, .5)), color=GL)
edge((snn, (1, .5)), (G, (0, .5)), color=GL)


# ------------------------------------------------------------------------------------------- co-attention blocks
BX, BW = 462, 190


def block(y, h, title, top, bottom, formula, rows, cols, seed, new):
    b = rect(BX, y, BW, h, fill=NEW_F if new else "#FFFFFF", stroke=NEW_S if new else "#8A9099", sw=1.3, r=10)
    text(BX, y + 3, BW, 24, title, fs=FS, bold=True)
    for (lab, ly, col) in (top, bottom):
        text(BX + 3, ly - 11, 46, 22, lab, fs=FS - 1, align="left", fc=col)
    F.heatmap(BX + 56, y + 31, 52, h - 40, rows, cols, seed)
    text(BX + 112, y + 31, 76, h - 40, formula, fs=FS - 1)
    return b


TOP1, TOP2 = 40, 232
b1 = block(TOP1, 104, "(1) genes → patches", ("K, V", Y1, HL), ("Q", Y1 + 30, GL), "CA_{1}(\\i{G}, \\i{H})\n\\c{#555}{6 × \\i{M}}", 6, 8, 4, False)
b2 = block(TOP2, 104, "(2) clusters → genes", ("Q", Y2 - 10, HL), ("K, V", YG, GL), "CA_{2}(\\i{Q}, \\i{G})\n\\c{#555}{\\i{L}' × 6}", 5, 6, 9, True)

GX, QX, PX = 424, 442, 766        # trunks of G and Q, column of the two sums
edge((H, (1, .5)), (b1, (0, (Y1 - TOP1) / b1.h)), color=HL)
edge((G, (1, .5)), (b2, (0, (YG - TOP2) / b2.h)), color=GL)

plus1 = ellipse(PX - 12, Y1 - 12, 24, 24, label="+", fs=17, sw=1.3)
plus2 = ellipse(PX - 12, Y2 - 12, 24, 24, label="+", fs=17, sw=1.3)
gate1 = rect(PX - 39, 128, 78, 27, fill=NEW_F, stroke=NEW_S, sw=1.3, r=6, label="× tanh \\i{λ}_{1}", fs=FS - 1)
gate2 = rect(BX + BW + 12, 274, 76, 28, fill=NEW_F, stroke=NEW_S, sw=1.3, r=6, label="× tanh \\i{λ}_{2}", fs=FS - 1)
ln = rect(PX + 24, Y2 - 14, 34, 28, fill=NEW_F, stroke=NEW_S, sw=1.3, r=6, label="LN", fs=FS - 1)
edge((b1, (1, (Y1 - TOP1) / b1.h)), (plus1, (0, .5)), color=NL)
edge((b2, (1, (Y2 - TOP2) / b2.h)), (gate2, (0, .5)), color=NL)
edge((gate2, (1, .5)), (plus2, (0, .5)), color=NL)
edge((gate1, (.5, 0)), (plus1, (.5, 1)), color=GL)
edge((plus2, (1, .5)), (ln, (0, .5)), color=NL)

# Q: to block 2 and as residual to sum 2
edge((Q, (1, .5)), (plus2, (.5, 0)), [(PX, YQ)], color=HL)
edge((QX, YQ), (b2, (0, (Y2 - 10 - TOP2) / b2.h)), [(QX, Y2 - 10)], color=HL)
dot(QX, YQ, HL)
# G: query of block 1, gated residual to sum 1, skip to the genomic branch
edge((GX, YG), (b1, (0, (Y1 + 30 - TOP1) / b1.h)), [(GX, Y1 + 30)], color=GL, jump=True)
RY = 174
edge((GX, RY), (gate1, (.5, 1)), [(PX, RY)], color=GL)
dot(GX, RY, GL)
dot(GX, YG, GL)

# ------------------------------------------------------------------------------------------- branches and prediction
TX, BXT = 850, 942
Hh = bag(TX, Y1 - 17, 6, GEN, HIST_S, grad=HIST, ellipsis=False)
text(TX - 20, Y1 - 46, 110, 24, "\\i{Ĥ}", fs=FS)
Gh = bag(TX, Y2 - 17, 4, HIST, GEN_S, grad=GEN)
text(TX - 20, Y2 - 45, 110, 24, "\\i{Ĝ} + \\i{ε}_{2}", fs=FS)
G2 = bag(TX, YS - 17, 6, GEN, GEN_S, caps=F.SIG_COLORS, ellipsis=False)
text(TX - 20, YS - 44, 110, 24, "\\i{G} + \\i{ε}_{1}", fs=FS)
edge((GX, YG), (G2, (0, .5)), [(GX, YS)], color=GL)
tp = rect(BXT, Y1 - 36, 108, 72, fill=HIST_L, stroke=HIST_S, sw=1.4, r=9, label="Transformer\n+ pooling", fs=FS - 1)
to = rect(BXT, Y2 - 18, 108, YS - Y2 + 36, fill=GEN_L, stroke=GEN_S, sw=1.4, r=9, label="Transformer\n+ pooling", fs=FS - 1)
edge((plus1, (1, .5)), (Hh, (0, .5)), color=NL)
edge((ln, (1, .5)), (Gh, (0, .5)), color=NL)
edge((Hh, (1, .5)), (tp, (0, .5)), color=HL)
edge((Gh, (1, .5)), (to, (0, (Y2 - to.y) / to.h)), color=GL)
edge((G2, (1, .5)), (to, (0, (YS - to.y) / to.h)), color=GL)

CX, CY = 1072, 190
cat = ellipse(CX - 13, CY - 13, 26, 26, label="\\b{‖}", fs=15, sw=1.4)
edge((tp, (1, .5)), (cat, (.5, 0)), [(CX, Y1)], color=HL)
edge((to, (1, .5)), (cat, (.5, 1)), [(CX, to.cy)], color=GL)
mlp = rect(1104, CY - 20, 72, 40, fill=F.NEU_L, stroke=F.NEU, sw=1.3, r=8, label="MLP", fs=FS)
edge((cat, (1, .5)), (mlp, (0, .5)), color=NL)
hz = rect(1096, 240, 84, 74, fill="#FFFFFF", stroke="#C3C9D1", sw=1.0, r=7)
for k, v in enumerate((.3, .5, .7, .95)):
    rect(1105 + 17.5 * k, 306 - 56 * v, 13, 56 * v, fill=["#D9C9E6", "#B99BD2", "#9468B6", "#6B3F92"][k], stroke="#5C3A7E", sw=0.8)
text(1084, 316, 100, 22, "hazards \\i{h}_{\\i{k}}", fs=FS - 1)
text(1084, 337, 100, 22, "→ risk \\i{r}", fs=FS - 1)
edge((mlp, (.5, 1)), (hz, ((mlp.cx - hz.x) / hz.w, 0)), color=NL)

# ------------------------------------------------------------------------------------------- headers / key
for x0, x1, t in ((4, 400, "Tokens"), (BX, 826, "Bidirectional co-attention"), (844, 1180, "Branches and prediction")):
    text(x0, 2, x1 - x0, 26, t, fs=FS + 1, bold=True)
rect(462, 380, 22, 16, fill=NEW_F, stroke=NEW_S, sw=1.2, r=3)
text(488, 376, 200, 24, "added to MCAT", fs=FS - 1, align="left")

if __name__ == "__main__":
    F.write_drawio(HERE / f"{NAME}.drawio")
    F.write_svg(HERE / f"{NAME}.svg")
    subprocess.run(["inkscape", str(HERE / f"{NAME}.svg"), "--export-type=pdf",
                    f"--export-filename={HERE / (NAME + '.pdf')}"], check=True, stderr=subprocess.DEVNULL)
    print("written:", HERE / f"{NAME}.pdf")
