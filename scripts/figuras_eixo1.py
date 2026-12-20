"""Figuras do Eixo 1 (áreas por ottobacia) em figuras/.

Lê resultados/eixo1_areas_ottobacia.csv, ou o arquivo do Release (dados.caminho("eixo1")).
Uso: python scripts/figuras_eixo1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))
from potirr import dados  # noqa: E402
from figuras_eixo2 import AZUL, CMAP, GRADE, TINTA2, barra, geometrias, moldura  # noqa: E402

SAIDA = RAIZ / "figuras"


def ler() -> pd.DataFrame:
    local = RAIZ / "resultados" / "eixo1_areas_ottobacia.csv"
    return pd.read_csv(local if local.exists() else dados.caminho("eixo1"))


def mapa_frac(g, pr, col, rotulo, nome, titulo):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    norm = Normalize(0, 100)
    g.plot(column=col, ax=ax, cmap=CMAP, norm=norm, linewidth=0, missing_kwds={"color": "#efefef"})
    moldura(ax, pr)
    barra(fig, ax, norm, rotulo)
    ax.set_title(titulo, loc="left", fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / nome)
    plt.close(fig)


def barras_totais(r):
    ordem = [("agri_total", "Agricultura (MapBiomas)", AZUL[2]),
             ("a_agri", "Agricultura apta, sem irrigação (intensificação)", AZUL[5]),
             ("past_total", "Pastagem (MapBiomas)", AZUL[2]),
             ("a_past", "Pastagem apta (expansão)", AZUL[5]),
             ("ai", "Irrigada atual (MapBiomas irrigação)", AZUL[5])]
    fig, ax = plt.subplots(figsize=(7, 3.0))
    for y, (col, nome, cor) in enumerate(ordem):
        v = r[col].sum() / 1e6
        ax.barh(y, v, color=cor, height=0.6)
        ax.text(v + 0.05, y, f"{v:.2f}".replace(".", ","), va="center", fontsize=8, color=TINTA2)
    ax.set_yticks(range(len(ordem)), [o[1] for o in ordem])
    ax.invert_yaxis()
    ax.set_xlabel("Área dentro do PR (milhões de ha)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"MapBiomas {int(r['ano_mapbiomas'].iloc[0])}: total e o que sobra após as restrições "
                 "(relevo, APP, áreas protegidas, aptidão)", loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "fig6_areas_totais.png")
    plt.close(fig)


def main():
    r = ler()
    barras_totais(r)
    g, pr = geometrias()
    g = g.merge(r, on="cotrecho", how="left")
    area = g["area_pr"].where(g["area_pr"] > 0)
    g["f_agri"] = 100 * g["a_agri"] / area
    g["f_past"] = 100 * g["a_past"] / area
    mapa_frac(g, pr, "f_agri", "Fração da ottobacia (%)", "fig7_agricultura_apta_mapa.png",
              "Agricultura apta sem irrigação (área para intensificação)")
    mapa_frac(g, pr, "f_past", "Fração da ottobacia (%)", "fig8_pastagem_apta_mapa.png",
              "Pastagem apta (área para expansão)")
    print("\n".join(sorted(p.name for p in SAIDA.glob("fig*.png"))))


if __name__ == "__main__":
    main()
