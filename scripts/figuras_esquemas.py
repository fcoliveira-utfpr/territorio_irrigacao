"""Diagrama dos cenários e comparação das regras de rede (figuras 1 e 3 do artigo), de notebooks/graph.ipynb.

Uso: python scripts/figuras_esquemas.py PASTA
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
PASTA = Path(sys.argv[1])

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ------------------------------------------------------------------
# 1. CONTEÚDO (edite aqui)
# ------------------------------------------------------------------
Q95  = r"$\mathregular{Q_{95}}$"
Q710 = r"$\mathregular{Q_{7{,}10}}$"

# cenário de referência: (configuração, valor)
REFERENCE = [
    ("Demand",            "P80 ETcp"),
    ("Supply",            "50% of " + Q95 + " (state)\n100% (federal)"),
    ("Additional supply", "None"),
    ("Network rule",      "Consistent"),
]

# ramo: (o que muda, [(cenário, descrição), ...])
BRANCHES = [
    ("Supply limit", [
        ("C1",         "100% of " + Q95),
        ("C3",         "100% of " + Q710),
        ("F1 to F0.3", "100% to 30% of " + Q95 + "\non state reaches")]),
    ("Additional supply", [
        ("C4",         "Storage of 10% of the\nwet-season surplus"),
        ("C4-state",   "As C4, with storage only\non state reaches†")]),
    ("Time scale", [
        ("C5",         "Monthly demand and\nmonthly " + Q95 + ", shares of C2"),
        ("E (phase)",  "Phase demand with\nphase or all-years " + Q95)]),
    ("River jurisdiction", [
        ("C2-fed",     "50% of " + Q95 + " on state reaches, "
                       "50% or 70% on federal reaches")]),
    ("Network rule", [
        ("C1-NN and C2-NN", "Node by node\n(Eq. 11)"),
        ("C1-LP and C2-LP", "Linear program\n(Eq. 13)"),
        ("C2-SEQ and C2-MM", "Order of requests and\nmax-min sharing")]),
]

# ------------------------------------------------------------------
# 2. ESTILO (1 unidade = 1 polegada)
# ------------------------------------------------------------------
FS = 9.5
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": FS, "text.color": "black", "figure.dpi": 200,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
REF_FILL, CARD_FILL, BLUE = "#cfe8d3", "#f1f3f1", "#14305c"
W = 6.85                          # 174 mm, página em pé
REF_X, REF_W, REF_H = .03, 1.52, 2.65
TRUNK, X0 = 1.78, 2.08            # linha vertical e início dos cartões
GAP, LABEL, PAD, STEP = .10, .25, .10, .17
LINE = .165                       # altura de uma linha de texto

def height(cards):                # altura conforme o número de linhas
    n = max(d.count("\n") + 1 for _, d in cards)
    return .36 + LINE * n + .05

Ht = sum(LABEL + height(c) for _, c in BRANCHES) + STEP*(len(BRANCHES)-1) + .06

# ------------------------------------------------------------------
# 3. FIGURA
# ------------------------------------------------------------------
fig = plt.figure(figsize=(W, Ht))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(Ht, 0); ax.axis("off")

def card(x, y, w, h, fill, edge="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fill, edgecolor=edge,
                 linewidth=1.2 if edge != "none" else 0, zorder=3,
                 boxstyle="round,pad=0,rounding_size=0.05"))

# ramos
y, mids = .02, []
for title, cards in BRANCHES:
    h = height(cards)
    ax.text(X0, y + LABEL/2 - .02, title, va="center", fontweight="bold")
    y += LABEL
    w = (W - .03 - X0 - GAP*(len(cards)-1)) / len(cards)
    for i, (name, desc) in enumerate(cards):
        x = X0 + i*(w + GAP)
        card(x, y, w, h, CARD_FILL)
        ax.text(x + PAD, y + .16, name, va="center", fontweight="bold", zorder=4)
        ax.text(x + PAD, y + .28 + (h - .33)/2, desc, va="center",
                linespacing=1.2, zorder=4)
    mids.append(y + h/2)
    y += h + STEP

# conectores
yc = mids[len(mids)//2]
ax.plot([REF_X + REF_W, TRUNK], [yc, yc], color=BLUE, lw=1.4)
ax.plot([TRUNK, TRUNK], [mids[0], mids[-1]], color=BLUE, lw=1.4,
        solid_capstyle="projecting")
for m in mids:
    ax.annotate("", xy=(X0 - .01, m), xytext=(TRUNK, m),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4,
                                shrinkA=0, shrinkB=0, mutation_scale=10))

# cartão de referência
y0 = yc - REF_H/2
card(REF_X, y0, REF_W, REF_H, REF_FILL, BLUE)
ax.text(REF_X + PAD, y0 + .20, "C2", va="center", fontweight="bold",
        fontsize=FS + 3, zorder=4)
ax.text(REF_X + REF_W - PAD, y0 + .20, "Reference", va="center", ha="right",
        zorder=4)
step = (REF_H - .42) / len(REFERENCE)
for i, (k, v) in enumerate(REFERENCE):
    yy = y0 + .42 + i*step
    ax.text(REF_X + PAD, yy + .12, k, va="center", fontweight="bold", zorder=4)
    ax.text(REF_X + PAD, yy + (.38 if "\n" in v else .30), v, linespacing=1.2, va="center", zorder=4)

fig.savefig(PASTA / "scenario_diagram.png", dpi=600)
plt.close(fig)


import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# ------------------------------------------------------------------
# 1. CONTEÚDO (edite aqui)
# ------------------------------------------------------------------
Q95 = r"$\mathregular{Q_{95}}$"

# (cenário, oferta, [(regra, equação, AAII, AAIE, total, % ottobacias), ...])
GROUPS = [
    ("C1", "100% of " + Q95, [
        ("Node by node",   "Eq. 11", 0.86, 0.31, 1.17, 19.3),
        ("Proportional",   "Eq. 12", 0.60, 0.28, 0.89, 0),
        ("Linear program", "Eq. 13", 0.92, 0.17, 1.10, 0)]),
    ("C2", "50% of " + Q95 + " on state reaches, 100% on federal reaches", [
        ("Node by node",   "Eq. 11", 0.52, 0.22, 0.73, 20.7),
        ("Proportional",   "Eq. 12", 0.35, 0.21, 0.56, 0),
        ("Linear program", "Eq. 13", 0.56, 0.19, 0.75, 0),
        ("Max-min sharing", "Sec. 2.6", 0.54, 0.18, 0.72, 0),
        ("Order of requests", "Sec. 2.6", 0.54, 0.18, 0.72, 0)]),
]
XLABEL = "Additional irrigable area (Mha)"
RIGHT  = "Ottobasins above\nremaining flow (%)"
TICKS  = [0, .2, .4, .6, .8, 1.0, 1.2]

# ------------------------------------------------------------------
# 2. ESTILO (1 unidade = 1 polegada)
# ------------------------------------------------------------------
FS = 9.5
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": FS, "text.color": "black", "figure.dpi": 200,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
CARD_FILL, BLUE, LIGHT = "#f1f3f1", "#14305c", "#7cc199"
GRID, ALERT = "#d2d0ca", "#1f6f4a"
W = 6.85                          # 174 mm, página em pé
M, PAD = .03, .10                 # margem externa e recuo do texto
B0, B1 = 1.72, 5.12               # início e fim do eixo das barras
XMAX = 1.2                        # valor (Mha) no fim do eixo
XR = 6.17                         # centro da coluna da direita
TOP, LABEL, ROW, BAR, STEP = .42, .25, .33, .20, .14
CARD_PAD, AXIS = .06, .46

def height(rows):
    return ROW*len(rows) + 2*CARD_PAD

def X(v):                         # Mha -> polegadas
    return B0 + v/XMAX*(B1 - B0)

Ht = (TOP + sum(LABEL + height(r) for *_, r in GROUPS)
      + STEP*(len(GROUPS)-1) + AXIS)

# ------------------------------------------------------------------
# 3. FIGURA
# ------------------------------------------------------------------
fig = plt.figure(figsize=(W, Ht))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(Ht, 0); ax.axis("off")

# legenda e título da coluna da direita
for x, color, name in [(B0, BLUE, "AAII"), (B0 + .72, LIGHT, "AAIE")]:
    ax.add_patch(Rectangle((x, .15), .14, .14, facecolor=color, linewidth=0))
    ax.text(x + .20, .22, name, va="center")
ax.text(B0 + 1.44, .22, "0.00", va="center", fontweight="bold")
ax.text(B0 + 1.79, .22, "Total", va="center")
ax.text(XR, .22, RIGHT, va="center", ha="center", fontweight="bold",
        linespacing=1.2)

y = TOP
for code, supply, rows in GROUPS:
    # título do grupo
    ax.text(M + PAD, y + LABEL/2 - .02, code, va="center", fontweight="bold")
    ax.text(M + PAD + .28, y + LABEL/2 - .02, supply, va="center")
    y += LABEL

    # cartão de fundo e grade
    h = height(rows)
    ax.add_patch(FancyBboxPatch((M, y), W - 2*M, h, facecolor=CARD_FILL,
                 linewidth=0, zorder=1,
                 boxstyle="round,pad=0,rounding_size=0.05"))
    for t in TICKS:
        ax.plot([X(t)]*2, [y, y + h], color="#8a8882" if t == 0 else GRID,
                lw=.8, zorder=2, solid_capstyle="butt")

    # barras
    for i, (rule, eq, aaii, aaie, total, pct) in enumerate(rows):
        yy = y + CARD_PAD + ROW*(i + .5)
        ax.text(M + PAD, yy, f"{rule} ({eq})", va="center", fontsize=FS - 1)
        ax.add_patch(Rectangle((X(0), yy - BAR/2), X(aaii) - X(0), BAR,
                     facecolor=BLUE, linewidth=0, zorder=3))
        ax.add_patch(Rectangle((X(aaii), yy - BAR/2), X(aaie) - X(0), BAR,
                     facecolor=LIGHT, linewidth=0, zorder=3))
        ax.plot([X(aaii)]*2, [yy - BAR/2, yy + BAR/2], color="white", lw=1,
                zorder=4, solid_capstyle="butt")
        ax.text(X(aaii/2), yy, f"{aaii:.2f}", va="center", ha="center",
                color="white", fontsize=FS - 1, zorder=5)
        ax.text(X(aaii + aaie/2), yy, f"{aaie:.2f}", va="center", ha="center",
                fontsize=FS - 1, zorder=5)
        ax.text(X(aaii + aaie) + .06, yy, f"{total:.2f}", va="center",
                fontweight="bold", zorder=5,
                bbox=dict(facecolor=CARD_FILL, edgecolor="none", pad=.8))
        ax.text(XR, yy, f"{pct:.1f}" if pct else "0", va="center", ha="center",
                color=ALERT if pct else "black",
                fontweight="bold" if pct else "normal", zorder=5)
    y += h + STEP

# eixo x
y -= STEP
for t in TICKS:
    ax.text(X(t), y + .12, f"{t:.1f}", va="center", ha="center",
            fontsize=FS - 1)
ax.text((B0 + B1)/2, y + .32, XLABEL, va="center", ha="center")

fig.savefig(PASTA / "additional_area_rules.png", dpi=600)
plt.close(fig)


