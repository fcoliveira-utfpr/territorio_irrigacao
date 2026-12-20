"""Figuras do Eixo 3 (área adicional irrigável por cenário) em figuras/.

Uso: python scripts/figuras_eixo3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))
from potirr import dados  # noqa: E402
from figuras_eixo2 import CMAP, GRADE, TINTA, TINTA2, geometrias, moldura  # noqa: E402

SAIDA = RAIZ / "figuras"
S1, S2, CINZA = "#257de0", "#f47230", "#d9d9d9"


def ler(chave, nome):
    local = RAIZ / "resultados" / nome
    return pd.read_csv(local if local.exists() else dados.caminho(chave))


def rotulo_cenario(c: str) -> str:
    f = float(c.split("_x")[1].split("_")[0])
    return f"{f * 100:.0f}% da Q95"


def fig9_cenarios(r, cfg):
    res = r.groupby("cenario", sort=False)[["aaii_ha", "aaie_ha"]].sum() / 1e6
    x = np.arange(len(res))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.6))
    b1 = ax.bar(x - w / 2 - 0.01, res["aaii_ha"], w, color=S1, label="Intensificação (AAII)")
    b2 = ax.bar(x + w / 2 + 0.01, res["aaie_ha"], w, color=S2, label="Expansão sobre pastagem (AAIE)")
    for barras in (b1, b2):
        for b in barras:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.2f}".replace(".", ","),
                    ha="center", fontsize=7.5, color=TINTA2)
    ax.set_xticks(x, [rotulo_cenario(c) for c in res.index])
    ax.set_ylabel("Área adicional irrigável (milhões de ha)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    v = cfg["saida"]["validacao_cap7_ha"]
    br = lambda x: f"{x / 1e6:.2f}".replace(".", ",")
    ax.set_title(f"Cap. 7 para o PR (Q95): AAII {br(v['AAII'])} e AAIE {br(v['AAIE'])} milhões de ha", loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "fig9_potencial_cenarios.png")
    plt.close(fig)


def fig10_mapas(r, g, pr, cenarios):
    fig, axs = plt.subplots(1, len(cenarios), figsize=(10, 3.8))
    norm = Normalize(0, 100)
    for ax, c in zip(np.atleast_1d(axs), cenarios):
        d = r[r.cenario == c][["cotrecho", "aai_total_ha"]]
        gg = g.merge(d, on="cotrecho", how="left")
        gg["f"] = 100 * gg["aai_total_ha"] / gg["area_pr"].where(gg["area_pr"] > 0)
        gg.plot(column="f", ax=ax, cmap=CMAP, norm=norm, linewidth=0, missing_kwds={"color": "#efefef"})
        moldura(ax, pr)
        tot = d["aai_total_ha"].sum() / 1e6
        ax.set_title(f"{rotulo_cenario(c)}: {tot:.2f} milhões de ha".replace(".", ","), loc="left", fontsize=9)
    fig.subplots_adjust(right=0.9, wspace=0.05)
    cax = fig.add_axes([0.915, 0.2, 0.012, 0.6])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.set_label("Área adicional irrigável (% da ottobacia)")
    cb.outline.set_visible(False)
    fig.savefig(SAIDA / "fig10_potencial_mapas.png")
    plt.close(fig)


def fig11_limitante(r, g, pr, cenarios):
    fig, axs = plt.subplots(1, len(cenarios), figsize=(10, 3.8))
    for ax, c in zip(np.atleast_1d(axs), cenarios):
        d = r[r.cenario == c][["cotrecho", "nc_int", "a_agri"]]
        gg = g.merge(d, on="cotrecho", how="left")
        gg["cat"] = np.where(gg["a_agri"].fillna(0) <= 0, 2, np.where(gg["nc_int"] >= 100, 1, 0))
        gg.plot(column="cat", ax=ax, cmap=ListedColormap([S1, S2, CINZA]), vmin=-0.5, vmax=2.5, linewidth=0)
        moldura(ax, pr)
        pct = 100 * (d["nc_int"] >= 100).sum() / max((d["a_agri"] > 0).sum(), 1)
        ax.set_title(f"{rotulo_cenario(c)}: água limita {pct:.0f}% das ottobacias".replace(".", ","),
                     loc="left", fontsize=9)
    fig.legend(handles=[Patch(color=S1, label="Limitada pela área (toda a agricultura apta irrigável)"),
                        Patch(color=S2, label="Limitada pela água (NC da intensificação ≥ 100%)"),
                        Patch(color=CINZA, label="Sem agricultura apta")],
               loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(SAIDA / "fig11_fator_limitante.png")
    plt.close(fig)


def fig12_horas(r):
    t = r.groupby(["horas", "cenario"], sort=False)["aai_total_ha"].sum().div(1e6).reset_index()
    t["fr"] = [rotulo_cenario(c) for c in t.cenario]
    ordem = list(dict.fromkeys(t["fr"]))
    x = np.arange(len(ordem))
    horas = sorted(t["horas"].unique(), reverse=True)
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (h, cor) in enumerate(zip(horas, (S1, S2))):
        v = t[t.horas == h].set_index("fr").loc[ordem, "aai_total_ha"].to_numpy()
        bs = ax.bar(x + (i - 0.5) * (w + 0.02), v, w, color=cor, label=f"{h} h de bombeamento por dia")
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}".replace(".", ","),
                    ha="center", fontsize=7.5, color=TINTA2)
    ax.set_xticks(x, ordem)
    ax.set_ylabel("AAII + AAIE (milhões de ha)")
    ax.legend(frameon=False, fontsize=8)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Sensibilidade ao tempo de bombeamento (qu proporcional a 1/T)", loc="left", fontsize=8,
                 color=TINTA2)
    fig.savefig(SAIDA / "fig12_sensibilidade_horas.png")
    plt.close(fig)


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    todas = ler("eixo3", "eixo3_potencial_ottobacia.csv")
    fig12_horas(todas)
    r = todas[todas["horas"] == cfg["demanda"]["horas_dia"]]
    e1 = ler("eixo1", "eixo1_areas_ottobacia.csv")[["cotrecho", "area_pr"]]
    fig9_cenarios(r, cfg)
    g, pr = geometrias()
    g = g.merge(e1, on="cotrecho", how="left")
    cen = [c for c in r.cenario.unique() if rotulo_cenario(c) in ("100% da Q95", "50% da Q95")]
    fig10_mapas(r, g, pr, cen)
    fig11_limitante(r, g, pr, cen)
    print("\n".join(sorted(p.name for p in SAIDA.glob("fig*.png"))))


if __name__ == "__main__":
    main()
