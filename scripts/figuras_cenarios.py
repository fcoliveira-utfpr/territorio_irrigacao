"""Figuras do modelo aprimorado (cenários C1 a C5, ENSO, sucessão, vigor e Sobol) em figuras/.

fig13_replicacao_para_modelo   da replicação do Cap. 7 (R0) ao modelo aprimorado (C1), passo a passo
fig14_cenarios_oferta          AAII e AAIE nos cenários C1 a C5, com 21 h e 18 h
fig15_mapas_cenarios           área adicional irrigável (% da ottobacia) em C1, C2, C3 e C5
fig16_qu_sistema               qu do sistema de produção (P80, sucessão) por ottobacia
fig17_enso                     qu e área irrigável por fase do ENSO (demanda e oferta)
fig18_sustentabilidade         comprometimento final por cenário e expansão por vigor da pastagem
fig19_sobol                    índices de Sobol (primeira ordem e total) e incerteza da área
fig20_mes_limitante            mês que limita a área no cenário mensal (C5)

Uso: python scripts/figuras_cenarios.py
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
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))
from potirr import dados  # noqa: E402
from figuras_eixo2 import CMAP, GRADE, TINTA, TINTA2, barra, geometrias, moldura  # noqa: E402

SAIDA = RAIZ / "figuras"
S1, S2, S3, CINZA = "#257de0", "#f47230", "#00b894", "#d9d9d9"
NOME_CEN = {"R0": "R0\nreplicação", "R1": "R1\n+ sucessão", "R2": "R2\n+ demanda P80",
            "C1": "C1\n+ alocação\ncoerente na rede",
            "C2": "C2\n50% Q95", "C3": "C3\nQ7,10", "C4": "C4\n50% Q95\n+ reservação",
            "C5": "C5\n50% Q95\nmensal"}
FASES = {"el_nino": "El Niño", "neutra": "Neutra", "la_nina": "La Niña"}


def br(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def ler(chave, nome):
    local = RAIZ / "resultados" / nome
    p = local if local.exists() else dados.caminho(chave)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def eixos_limpos(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def barras_empilhadas(ax, x, a, b, rot=True):
    ax.bar(x, a, 0.62, color=S1, label="Intensificação (AAII)")
    ax.bar(x, b, 0.62, bottom=a, color=S2, label="Expansão sobre pastagem (AAIE)",
           edgecolor="white", linewidth=1)
    if rot:
        for xi, ai, bi in zip(x, a, b):
            ax.text(xi, ai + bi + 0.03, br(ai + bi), ha="center", fontsize=7.5, color=TINTA2)


def fig13(s, cfg):
    passos = ["R0", "R1", "R2", "C1"]
    s = s[(s.horas == cfg["demanda"]["horas_dia"]) & s.cenario.isin(passos)].set_index("cenario").loc[passos]
    v = cfg["saida"]["validacao_cap7_ha"]
    a = np.r_[v["AAII"], s["aaii_ha"]] / 1e6
    b = np.r_[v["AAIE"], s["aaie_ha"]] / 1e6
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(5)
    barras_empilhadas(ax, x, a, b)
    ax.set_xticks(x, ["Cap. 7\n(publicado)"] + [NOME_CEN[c] for c in passos])
    ax.set_ylabel("Área adicional irrigável (milhões de ha)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    eixos_limpos(ax)
    ax.set_title("Q95 integral, T = 21 h", loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "fig13_replicacao_para_modelo.png")
    plt.close(fig)


def fig14(s, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    cen = ["C1", "C2", "C3", "C4", "C5"]
    b = s[s.horas == h0].set_index("cenario").loc[cen]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(cen))
    barras_empilhadas(ax, x, b["aaii_ha"] / 1e6, b["aaie_ha"] / 1e6)
    for h in cfg["demanda"].get("horas_dia_sensibilidade", []):
        t = s[s.horas == h].set_index("cenario").loc[cen, "aai_total_ha"] / 1e6
        ax.scatter(x, t, marker="_", s=420, color=TINTA, linewidths=1.6, zorder=3, label=f"Total com T = {h} h")
    ax.set_xticks(x, ["C1\nQ95 integral"] + [NOME_CEN[c] for c in cen[1:]])
    ax.set_ylabel("Área adicional irrigável (milhões de ha)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    eixos_limpos(ax)
    ax.set_title(f"Demanda P80 com sucessão de culturas, alocação coerente na rede, T = {h0} h",
                 loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "fig14_cenarios_oferta.png")
    plt.close(fig)


def fig15(r, g, pr, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    cen = ["C1", "C2", "C3", "C5"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.4))
    norm = BoundaryNorm([0, 2, 5, 10, 20, 40, 60], CMAP.N, extend="max")
    area = g.set_index("cotrecho").area / 1e4
    for ax, c in zip(axs.ravel(), cen):
        t = r[(r.horas == h0) & (r.cenario == c)].set_index("cotrecho")
        gg = g.copy()
        gg["v"] = (100 * (t["aaii_ha"] + t["aaie_ha"]) / area.reindex(t.index)).reindex(gg.cotrecho).to_numpy()
        gg.plot(column="v", ax=ax, cmap=CMAP, norm=norm, linewidth=0, missing_kwds={"color": "#efefef"})
        moldura(ax, pr)
        tot = (t["aaii_ha"] + t["aaie_ha"]).sum() / 1e6
        nome = "C1, Q95 integral" if c == "C1" else NOME_CEN[c].replace(chr(10), ", ")
        ax.set_title(f"{nome}: {br(tot)} milhões de ha", loc="left", fontsize=9)
    cax = fig.add_axes([0.93, 0.25, 0.015, 0.5])
    barra(fig, None, norm, "Área adicional irrigável (% da ottobacia)", cax=cax, extend="max")
    fig.savefig(SAIDA / "fig15_mapas_cenarios.png")
    plt.close(fig)


def fig16(r, g, pr, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    t = r[(r.horas == h0) & (r.cenario == "C2")].set_index("cotrecho")
    r0 = r[(r.horas == h0) & (r.cenario == "R0")].set_index("cotrecho")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    v = np.r_[t["qu_int_ls_ha"], r0["qu_int_ls_ha"]]
    norm = Normalize(np.nanpercentile(v, 2), np.nanpercentile(v, 98))
    for ax, d, tit in ((axs[0], r0, "Replicação: ETc média, média PAM das culturas"),
                       (axs[1], t, "Modelo aprimorado: ETc P80 do sistema com sucessão")):
        gg = g.copy()
        gg["v"] = d["qu_int_ls_ha"].reindex(gg.cotrecho).to_numpy()
        gg.plot(column="v", ax=ax, cmap=CMAP, norm=norm, linewidth=0)
        moldura(ax, pr)
        ax.set_title(tit, loc="left", fontsize=9)
    cax = fig.add_axes([0.92, 0.2, 0.012, 0.6])
    barra(fig, None, norm, "qu (L s⁻¹ ha⁻¹)", cax=cax)
    fig.savefig(SAIDA / "fig16_qu_sistema.png")
    plt.close(fig)


def fig17(r, s, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    dados_qu = [r[(r.horas == h0) & (r.cenario == f"E_{f}_dem") & (r.a_int > 0)]["qu_int_ls_ha"] for f in FASES]
    bp = ax.boxplot(dados_qu, widths=0.5, showfliers=False, patch_artist=True,
                    medianprops={"color": TINTA, "linewidth": 1.2})
    for p, c in zip(bp["boxes"], (S2, CINZA, S1)):
        p.set_facecolor(c)
        p.set_edgecolor(TINTA2)
    ax.set_xticks([1, 2, 3], list(FASES.values()))
    ax.set_ylabel("qu do sistema, P80 (L s⁻¹ ha⁻¹)")
    eixos_limpos(ax)
    ax.set_title("Demanda por fase", loc="left", fontsize=9)

    ax = axs[1]
    b = s[s.horas == h0].set_index("cenario")
    x = np.arange(3)
    w = 0.38
    so_dem = b.loc[[f"E_{f}_dem" for f in FASES], "aai_total_ha"] / 1e6
    ambos = b.loc[[f"E_{f}" for f in FASES], "aai_total_ha"] / 1e6
    ax.bar(x - w / 2 - 0.01, so_dem, w, color=CINZA, label="Demanda da fase, Q95 de todos os anos")
    ax.bar(x + w / 2 + 0.01, ambos, w, color=S1, label="Demanda e Q95 da fase")
    for xi, v1, v2 in zip(x, so_dem, ambos):
        ax.text(xi - w / 2, v1 + 0.02, br(v1), ha="center", fontsize=7.5, color=TINTA2)
        ax.text(xi + w / 2, v2 + 0.02, br(v2), ha="center", fontsize=7.5, color=TINTA2)
    ax.set_xticks(x, list(FASES.values()))
    ax.set_ylabel("AAII + AAIE (milhões de ha)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    eixos_limpos(ax)
    ax.set_title("Área irrigável com 50% da Q95", loc="left", fontsize=9)
    fig.savefig(SAIDA / "fig17_enso.png")
    plt.close(fig)


def fig18(s, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    cen = ["C1", "C2", "C3", "C4", "C5"]
    b = s[s.horas == h0].set_index("cenario").loc[cen]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axs[0]
    x = np.arange(len(cen))
    w = 0.26
    for i, (col, cor, rot) in enumerate((("otto_nc_gt50_pct", "#9dc8f7", "> 50%"),
                                         ("otto_nc_gt80_pct", "#338ced", "> 80%"),
                                         ("otto_nc_gt100_pct", "#0e3d7e", "> 100%"))):
        ax.bar(x + (i - 1) * (w + 0.01), b[col], w, color=cor, label=f"NC final {rot}")
    ax.set_xticks(x, cen)
    ax.set_ylabel("Ottobacias (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    eixos_limpos(ax)
    ax.set_title("Comprometimento da vazão de referência após a alocação", loc="left", fontsize=9)
    ax = axs[1]
    baixo, medio = b["aaie_vigor_baixo_pct"], b["aaie_vigor_medio_pct"]
    alto = 100 - baixo - medio
    ax.barh(x, baixo, color=S2, label="Vigor baixo")
    ax.barh(x, medio, left=baixo, color="#f2a600", label="Vigor médio", edgecolor="white")
    ax.barh(x, alto, left=baixo + medio, color=CINZA, label="Vigor alto ou sem dado", edgecolor="white")
    ax.set_yticks(x, cen)
    ax.invert_yaxis()
    ax.set_xlabel("Expansão sobre pastagem (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Pastagem convertida, por vigor", loc="left", fontsize=9)
    fig.savefig(SAIDA / "fig18_sustentabilidade.png")
    plt.close(fig)


def fig19(ind, am):
    nomes = {"ea": "Ea", "horas": "T", "percentil": "Percentil da demanda", "limiar": "Limiar de ISNA",
             "kc_mult": "Kc", "cad_mult": "CAD", "iasr": "Limite de aptidão", "mosaico": "Regra do mosaico",
             "fracao_q95": "Fração da Q95", "f_reserv": "Fração reservada"}
    t = ind[ind.saida == "aai_total_ha"].sort_values("ST")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    y = np.arange(len(t))
    ax.barh(y + 0.2, t["ST"], 0.38, xerr=t["ST_ic"], color=S1, label="Índice total (ST)",
            error_kw={"ecolor": TINTA2, "elinewidth": 0.8})
    ax.barh(y - 0.2, t["S1"].clip(lower=0), 0.38, xerr=t["S1_ic"], color="#9dc8f7", label="Primeira ordem (S1)",
            error_kw={"ecolor": TINTA2, "elinewidth": 0.8})
    ax.set_yticks(y, [nomes[p] for p in t["parametro"]])
    ax.set_xlabel("Índice de Sobol")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Área adicional irrigável total", loc="left", fontsize=9)
    ax = axs[1]
    v = am["aai_total_ha"] / 1e6
    ax.hist(v, bins=40, color=S1, edgecolor="white", linewidth=0.5)
    q = np.percentile(v, [5, 50, 95])
    for qi, rot in zip(q, ("P5", "P50", "P95")):
        ax.axvline(qi, color=TINTA, linewidth=0.8, linestyle="--")
        ax.text(qi, ax.get_ylim()[1] * 0.97, f" {rot} {br(qi)}", fontsize=7.5, color=TINTA2, va="top")
    ax.set_xlabel("AAII + AAIE (milhões de ha)")
    ax.set_ylabel("Amostras")
    eixos_limpos(ax)
    ax.set_title(f"Incerteza ({len(v):,} amostras)".replace(",", "."), loc="left", fontsize=9)
    fig.savefig(SAIDA / "fig19_sobol.png")
    plt.close(fig)


def fig20(r, g, pr, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    t = r[(r.horas == h0) & (r.cenario == "C5") & (r.a_int > 0)].set_index("cotrecho")
    if "mes_limitante" not in t:
        return
    m = t["mes_limitante"]
    grupos = {"Dez a fev (soja)": [12, 1, 2], "Mar a mai (milho 2ª safra)": [3, 4, 5],
              "Jun a ago (trigo, cana)": [6, 7, 8]}
    cores = [S2, S1, S3]
    cls = pd.Series(np.nan, index=m.index)
    for i, ms in enumerate(grupos.values()):
        cls[m.isin(ms)] = i
    gg = g.copy()
    gg["v"] = cls.reindex(gg.cotrecho).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    gg[gg.v.isna()].plot(ax=ax, color=CINZA, linewidth=0)
    gg[gg.v.notna()].plot(column="v", ax=ax, cmap=ListedColormap(cores), vmin=-0.5, vmax=2.5, linewidth=0)
    moldura(ax, pr)
    leg = [Patch(color=c, label=k) for k, c in zip(grupos, cores)] + [Patch(color=CINZA, label="Outros meses ou sem lavoura")]
    ax.legend(handles=leg, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2)
    ax.set_title("Mês de maior comprometimento no cenário C5 (50% da Q95 mensal)", loc="left", fontsize=9)
    fig.savefig(SAIDA / "fig20_mes_limitante.png")
    plt.close(fig)


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    r = ler("cenarios", "cenarios_ottobacia.parquet")
    s = ler("cenarios_resumo", "cenarios_resumo.csv")
    g, pr = geometrias()
    fig13(s, cfg)
    fig14(s, cfg)
    fig15(r, g, pr, cfg)
    fig16(r, g, pr, cfg)
    fig17(r, s, cfg)
    fig18(s, cfg)
    fig20(r, g, pr, cfg)
    try:
        fig19(ler("sobol", "sobol_indices.csv"), ler("sobol_amostras", "sobol_amostras.parquet"))
    except Exception as e:      # noqa: BLE001
        print("sem Sobol:", e)
    print("figuras 13 a 20 gravadas")


if __name__ == "__main__":
    main()
