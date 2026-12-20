"""Figuras do Eixo 2 (vazão unitária de projeto por ottobacia) em figuras/.

Lê o resultado publicado no Release (dados.caminho("eixo2")) e as ottobacias do balanço da ANA.
Uso: python scripts/figuras_eixo2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import dados, eixo2  # noqa: E402

SAIDA = RAIZ / "figuras"
CRS = "EPSG:5880"
TINTA, TINTA2, GRADE = "#191919", "#666666", "#e5e5e5"
# rampa sequencial azul (passos 100 a 700 da paleta de referência)
AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("azul", AZUL)
CMAP.set_bad("#efefef")
NOMES = {"soja": "Soja", "milho": "Milho 2ª safra", "trigo": "Trigo", "feijao": "Feijão",
         "cana": "Cana-de-açúcar"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "xtick.color": TINTA2,
    "ytick.color": TINTA2, "text.color": TINTA, "axes.titlesize": 10, "axes.titlecolor": TINTA,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def geometrias() -> tuple[gpd.GeoDataFrame, gpd.GeoSeries]:
    """Ottobacias recortadas ao PR e simplificadas para desenho (cache fora do repositório)."""
    pr = gpd.read_file(eixo2.LIMITE_PR).to_crs(CRS)
    p = eixo2.CACHE / "ottobacias_desenho.gpkg"
    if p.exists():
        return gpd.read_file(p), pr.geometry
    g = gpd.read_file(dados.caminho("balanco"), layer="balanco_hidrico_quantitativo_microbacia_2020",
                      columns=["cotrecho"]).to_crs(CRS)
    g["cotrecho"] = pd.to_numeric(g["cotrecho"]).astype("int64")
    g = g[g.intersects(pr.union_all())]
    g["geometry"] = g.geometry.simplify(150)
    g = gpd.clip(g, pr)
    g = g[~g.geometry.is_empty]
    eixo2.CACHE.mkdir(parents=True, exist_ok=True)
    g.to_file(p)
    return g, pr.geometry


def moldura(ax, pr):
    pr.boundary.plot(ax=ax, color=TINTA2, linewidth=0.5)
    ax.set_axis_off()
    ax.set_aspect("equal")


def barra(fig, ax, norm, rotulo, **kw):
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    if "cax" in kw:
        cb = fig.colorbar(sm, **kw)
    else:
        cb = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02, **kw)
    cb.set_label(rotulo, color=TINTA)
    cb.outline.set_visible(False)
    cb.ax.tick_params(color=TINTA2, labelcolor=TINTA2)
    return cb


def fig_mapa(g, pr, col, rotulo, nome, titulo=None, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    v = g[col]
    norm = Normalize(vmin if vmin is not None else np.nanpercentile(v, 1),
                     vmax if vmax is not None else np.nanpercentile(v, 99))
    g.plot(column=col, ax=ax, cmap=CMAP, norm=norm, linewidth=0, missing_kwds={"color": "#efefef"})
    moldura(ax, pr)
    barra(fig, ax, norm, rotulo, extend="both")
    if titulo:
        ax.set_title(titulo, loc="left")
    fig.savefig(SAIDA / nome)
    plt.close(fig)


def fig_culturas_mapas(g, pr, culturas):
    cols = [f"qu_{c}" for c in culturas] + ["qu_media"]
    nomes = [NOMES.get(c, c) for c in culturas] + ["Média ponderada (PAM)"]
    v = g[cols].to_numpy()
    norm = Normalize(np.nanpercentile(v, 1), np.nanpercentile(v, 99))
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.4))
    for ax, col, nome in zip(axs.flat, cols, nomes):
        g.plot(column=col, ax=ax, cmap=CMAP, norm=norm, linewidth=0)
        moldura(ax, pr)
        ax.set_title(f"{nome}  (mediana {np.nanmedian(g[col]):.2f})".replace(".", ","), loc="left",
                     fontsize=9)
    fig.subplots_adjust(right=0.88, wspace=0.05, hspace=0.15)
    cax = fig.add_axes([0.905, 0.2, 0.012, 0.6])
    barra(fig, None, norm, "qu (L s⁻¹ ha⁻¹)", extend="both", cax=cax)
    fig.savefig(SAIDA / "fig2_qu_culturas_mapas.png")
    plt.close(fig)


def fig_boxplot(r, culturas):
    cols = [f"qu_{c}" for c in culturas] + ["qu_media"]
    nomes = [NOMES.get(c, c) for c in culturas] + ["Média ponderada"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bp = ax.boxplot([r[c].dropna() for c in cols], vert=False, widths=0.5, patch_artist=True,
                    showfliers=False, whis=(2.5, 97.5),
                    medianprops={"color": TINTA, "linewidth": 1.5},
                    whiskerprops={"color": TINTA2}, capprops={"color": TINTA2},
                    boxprops={"facecolor": AZUL[3], "edgecolor": "white", "linewidth": 1})
    bp["boxes"][-1].set_facecolor(AZUL[5])
    ax.set_yticks(range(1, len(cols) + 1), nomes)
    ax.invert_yaxis()
    ax.set_xlabel("Vazão unitária de projeto, qu (L s⁻¹ ha⁻¹)")
    ax.grid(axis="x", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for i, c in enumerate(cols, start=1):
        ax.text(np.nanpercentile(r[c], 97.5) + 0.015, i, f"{np.nanmedian(r[c]):.2f}".replace(".", ","),
                va="center", fontsize=8, color=TINTA2)
    ax.set_title("Caixa: 25 a 75%; barras: 2,5 a 97,5%; número: mediana", loc="left", fontsize=8,
                 color=TINTA2)
    fig.savefig(SAIDA / "fig3_qu_culturas_distribuicao.png")
    plt.close(fig)


def fig_etc_latitude(r, culturas):
    """ETc de projeto média por faixa de 0,5 grau de latitude, uma linha por cultura."""
    cores = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # slots 1 a 5, ordem fixa
    faixa = (np.floor(r["lat"] / 0.5) * 0.5 + 0.25).round(2)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for cor, c in zip(cores, culturas):
        m = r.groupby(faixa)[f"etc_{c}"].mean()
        ax.plot(m.index, m.values, color=cor, linewidth=2, marker="o", markersize=4, label=NOMES[c])
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=TINTA)
    ax.set_xlabel("Latitude (graus)")
    ax.set_ylabel("ETc de projeto (mm dia⁻¹)")
    ax.grid(color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(SAIDA / "fig5_etc_projeto_latitude.png")
    plt.close(fig)


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    culturas = list(cfg["culturas"])
    SAIDA.mkdir(exist_ok=True)
    r = pd.read_csv(dados.caminho("eixo2"))
    g, pr = geometrias()
    g = g.merge(r, on="cotrecho", how="left")
    fig_mapa(g, pr, "qu_media", "qu média (L s⁻¹ ha⁻¹)", "fig1_qu_media_mapa.png")
    fig_culturas_mapas(g, pr, culturas)
    fig_boxplot(r, culturas)
    fig_mapa(g, pr, "awc", "AWC (m³ m⁻³)", "fig4_awc_mapa.png")
    fig_etc_latitude(r, culturas)
    print("\n".join(sorted(p.name for p in SAIDA.glob("*.png"))))


if __name__ == "__main__":
    main()
