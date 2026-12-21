"""Base cartográfica dos mapas do Paraná (figuras de publicação).

Coordenadas geográficas (SIRGAS 2000), países e estados vizinhos, oceano, rios principais da BHO com nome,
moldura com graus, escala gráfica, seta de norte e encarte de localização no Brasil. As malhas do IBGE e o
Natural Earth são baixados uma vez e guardados em ~/.cache/potirr/mapa (fora do repositório).
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib_scalebar.scalebar import ScaleBar
from shapely.geometry import box

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import dados  # noqa: E402

CACHE = Path(os.environ.get("POTIRR_CACHE", Path.home() / ".cache" / "potirr")) / "mapa"
CRS = 4674
EXT = (-55.15, -47.55, -26.95, -22.25)        # oeste, leste, sul, norte
LAT0 = -24.6
IBGE = "https://servicodados.ibge.gov.br/api/v3/malhas/"
NE = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
      "ne_50m_admin_0_countries.geojson")
UF_VIZ = {"35": "SP", "42": "SC", "50": "MS"}
# rótulo no ponto do rio mais próximo da posição indicada (lon, lat)
RIOS_NOME = {"Rio Paraná": ("Paraná", (-54.4, -24.3)), "Rio Paranapanema": ("Paranapanema", (-51.4, -22.62)),
             "Rio Iguaçu": ("Iguaçu", (-52.2, -25.72)), "Rio Ivaí": ("Ivaí", (-52.75, -23.55)),
             "Rio Tibaji": ("Tibagi", (-50.8, -24.35)), "Rio Piquiri": ("Piquiri", (-53.15, -24.45)),
             "Rio Itararé": ("Itararé", (-49.5, -23.75))}

TERRA, VIZINHO, MAR, LINHA, TEXTO = "#f4f4f2", "#e6e6e3", "#dcebf7", "#8c8c8c", "#5b5b5b"
RIO, PR_BORDA = "#2b6cb0", "#3a3a3a"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def _geo(url: str, nome: str) -> gpd.GeoDataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / nome
    if not p.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "potirr/0.1"})
        p.write_bytes(urllib.request.urlopen(req, timeout=180).read())
    return gpd.read_file(p).to_crs(CRS)


def parana() -> gpd.GeoDataFrame:
    return _geo(IBGE + "estados/41?formato=application/vnd.geo%2Bjson&qualidade=maxima", "pr.geojson")


def vizinhos() -> gpd.GeoDataFrame:
    g = [_geo(IBGE + f"estados/{c}?formato=application/vnd.geo%2Bjson&qualidade=intermediaria", f"uf{c}.geojson")
         .assign(sigla=s) for c, s in UF_VIZ.items()]
    return pd.concat(g, ignore_index=True)


def brasil_ufs() -> gpd.GeoDataFrame:
    return _geo(IBGE + "paises/BR?intrarregiao=UF&formato=application/vnd.geo%2Bjson&qualidade=minima", "br_ufs.geojson")


def paises() -> gpd.GeoDataFrame:
    g = _geo(NE, "ne_50m_countries.geojson")
    return g[g["CONTINENT"] == "South America"][["ADMIN", "geometry"]]


def rios(area_min_km2: float = 2500.0) -> gpd.GeoDataFrame:
    p = CACHE / "rios_principais.gpkg"
    if p.exists():
        return gpd.read_file(p)
    t = gpd.read_file(dados.caminho("trechos"), columns=["noriocomp", "nuareamont"]).to_crs(CRS)
    t = t[t["nuareamont"] >= area_min_km2]
    t = gpd.clip(t, box(*[EXT[0], EXT[2], EXT[1], EXT[3]]))
    t = t[t.intersects(parana().geometry.union_all().buffer(0.03))]
    t["largura"] = np.interp(np.log10(t["nuareamont"]), [np.log10(area_min_km2), 6.0], [0.45, 1.6])
    t["geometry"] = t.geometry.simplify(0.004)
    CACHE.mkdir(parents=True, exist_ok=True)
    t.to_file(p)
    return t


def fundo(ax, lang="en"):
    """Oceano, países, estados vizinhos e rótulos (zorder 0 a 1)."""
    ax.set_facecolor(MAR)
    paises().plot(ax=ax, color=TERRA, edgecolor=LINHA, linewidth=0.5, zorder=0)
    vizinhos().plot(ax=ax, color=VIZINHO, edgecolor="white", linewidth=0.8, zorder=0.5)
    nomes = {"en": ("PARAGUAY", "ARGENTINA", "Atlantic\nOcean"), "pt": ("PARAGUAI", "ARGENTINA", "Oceano\nAtlântico")}[lang]
    for (x, y), txt in zip(((-54.95, -24.4), (-54.72, -26.05), (-48.0, -25.55)), nomes):
        ax.text(x, y, txt, fontsize=6, color=TEXTO, style="italic", ha="center", va="center", zorder=1,
                rotation=90 if txt in ("PARAGUAY", "PARAGUAI") else 0)
    for s, (x, y) in {"MS": (-54.45, -22.55), "SP": (-49.0, -22.75), "SC": (-50.3, -26.6)}.items():
        ax.text(x, y, s, fontsize=7, color=TEXTO, ha="center", va="center", zorder=1)


def frente(ax, pr, lang="en", rotulos=True, rio_cor=RIO, escala=True, norte=True, xlab=True, ylab=True):
    """Rios principais, contorno do PR, moldura em graus, escala e norte (zorder 3 a 6)."""
    r = rios()
    r.plot(ax=ax, color=rio_cor, linewidth=r["largura"], zorder=3)
    pr.boundary.plot(ax=ax, color=PR_BORDA, linewidth=0.9, zorder=4)
    if rotulos:
        from shapely.geometry import Point
        from shapely.ops import linemerge
        for nome, (txt, alvo) in RIOS_NOME.items():
            g = r[r["noriocomp"] == nome]
            if g.empty:
                continue
            linha = linemerge(g.geometry.union_all())
            if linha.geom_type == "MultiLineString":
                linha = min(linha.geoms, key=lambda s: s.distance(Point(alvo)))
            frac = linha.project(Point(alvo), normalized=True)
            d = 0.25 / max(linha.length, 0.25)
            a = linha.interpolate(max(frac - d, 0), normalized=True)
            b = linha.interpolate(min(frac + d, 1), normalized=True)
            ang = np.degrees(np.arctan2((b.y - a.y), (b.x - a.x) * np.cos(np.radians(LAT0))))
            ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
            pm = linha.interpolate(frac, normalized=True)
            ax.text(pm.x, pm.y, txt, fontsize=6.5, color=rio_cor, style="italic", rotation=ang,
                    rotation_mode="anchor", ha="center", va="bottom", zorder=6, path_effects=HALO)
    acabamento(ax, escala, norte)
    ax.tick_params(labelbottom=xlab, labelleft=ylab)


def acabamento(ax, escala=True, norte=True):
    ax.set_xlim(EXT[0], EXT[1])
    ax.set_ylim(EXT[2], EXT[3])
    ax.set_aspect(1 / np.cos(np.radians(LAT0)))
    ax.xaxis.set_major_locator(FixedLocator([-55, -54, -53, -52, -51, -50, -49, -48]))
    ax.yaxis.set_major_locator(FixedLocator([-27, -26, -25, -24, -23]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}°W"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}°S"))
    ax.tick_params(labelsize=6.5, length=2.5, width=0.5, color=LINHA, labelcolor=TEXTO, direction="out")
    ax.grid(color="white", linewidth=0.4, alpha=0.9, zorder=2.5)
    for s in ax.spines.values():
        s.set_edgecolor(LINHA)
        s.set_linewidth(0.6)
    if escala:
        ax.add_artist(ScaleBar(111320 * np.cos(np.radians(LAT0)), units="m", location="lower left",
                               length_fraction=0.18, width_fraction=0.012, box_alpha=0, color=TEXTO,
                               font_properties={"size": 6.5}, scale_loc="top", border_pad=0.6))
    if norte:
        ax.annotate("N", xy=(0.955, 0.20), xytext=(0.955, 0.08), xycoords="axes fraction", ha="center",
                    va="center", fontsize=7.5, color=TEXTO, fontweight="bold", zorder=7,
                    arrowprops=dict(arrowstyle="-|>", color=TEXTO, lw=0.9, mutation_scale=9))


def encarte(fig, ax, pos=(0.0, 0.0, 0.25, 0.30)):
    """Localização do PR na América do Sul, num eixo inserido no canto do mapa."""
    ins = ax.inset_axes(pos)
    ins.set_facecolor(MAR)
    paises().plot(ax=ins, color=TERRA, edgecolor=LINHA, linewidth=0.3)
    brasil_ufs().plot(ax=ins, color="#d5d5d0", edgecolor="white", linewidth=0.3)
    parana().plot(ax=ins, color="#c0392b", linewidth=0)
    ins.set_xlim(-75, -33)
    ins.set_ylim(-35, 6)
    ins.set_aspect(1 / np.cos(np.radians(-15)))
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_edgecolor(LINHA)
        s.set_linewidth(0.6)
    return ins
