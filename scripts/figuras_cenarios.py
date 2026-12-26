"""Figuras do modelo aprimorado (cenários C1 a C5, ENSO, sucessão, vigor e Sobol) em figuras/.

fig13_replicacao_para_modelo   da replicação do Cap. 7 (R0) ao modelo aprimorado (C1), passo a passo
fig14_cenarios_oferta          AAII e AAIE nos cenários C1 a C5, com 21 h e 18 h
fig15_mapas_cenarios           área adicional irrigável (% da ottobacia) em C1, C2, C3 e C5
fig16_qu_sistema               qu do sistema de produção (P80, sucessão) por ottobacia
fig17_enso                     qu e área irrigável por fase do ENSO (demanda e oferta)
fig18_sustentabilidade         comprometimento final por cenário e expansão por vigor da pastagem
fig19_sobol                    índices de Sobol (primeira ordem e total) e incerteza da área
fig20_mes_limitante            mês que limita a área no cenário mensal (C5)

Uso: python scripts/figuras_cenarios.py [en] [PASTA]   (en grava versões em inglês em figuras/en/ ou em PASTA)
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))
from potirr import dados  # noqa: E402
from figuras_eixo2 import GRADE, TINTA, TINTA2, geometrias  # noqa: E402
import mapa_base as mb  # noqa: E402

SAIDA = RAIZ / "figuras"
LANG = "pt"
EN = {'Cap. 7\n(publicado)': 'Chapter 7\n(published)', 'Área adicional irrigável (milhões de ha)': 'Additional irrigable area (Mha)', 'Q95 integral, T = 21 h': 'Full Q95, T = 21 h', 'C1\nQ95 integral': 'C1\nfull Q95', 'Intensificação (AAII)': 'Intensification (AAII)', 'Expansão sobre pastagem (AAIE)': 'Expansion over pasture (AAIE)', 'Total com': 'Total with', 'Demanda P80 com sucessão de culturas, alocação coerente na rede': 'P80 demand with crop succession, network-consistent allocation', 'C1, Q95 integral': 'C1, full Q95', 'milhões de ha': 'Mha', 'Área adicional irrigável (% da ottobacia)': 'Additional irrigable area (% of ottobasin)', 'ETc média das culturas (ponderada pela PAM)': 'Mean crop ETc, weighted by harvested area', 'ETc P80 dos sistemas de sucessão': 'P80 ETc of succession systems', 'qu do sistema, P80 (L s⁻¹ ha⁻¹)': 'System qu, P80 (L s⁻¹ ha⁻¹)', 'Demanda por fase': 'Demand by phase', 'Demanda da fase, Q95 de todos os anos': 'Phase demand, all-years Q95', 'Demanda e Q95 da fase': 'Phase demand and phase Q95', 'AAII + AAIE (milhões de ha)': 'AAII + AAIE (Mha)', 'Área irrigável no C2 (Q95 50% estadual, 100% federal)': 'Irrigable area in C2 (Q95 50% state, 100% federal)', 'NC final': 'Final NC', 'Ottobacias (%)': 'Ottobasins (%)', 'Comprometimento da vazão de referência após a alocação': 'Commitment of the reference flow after allocation', 'Vigor baixo': 'Low vigour', 'Vigor médio': 'Medium vigour', 'Vigor alto ou sem dado': 'High vigour or no data', 'Expansão sobre pastagem (%)': 'Expansion over pasture (%)', 'Pastagem convertida, por vigor': 'Converted pasture by vigour', 'Percentil da demanda': 'Demand percentile', 'Limiar de ISNA': 'WRSI threshold', 'Limite de aptidão': 'Suitability groups', 'Regra do mosaico': 'Mosaic rule', 'Fração da Q95 estadual': 'State fraction of Q95', 'Fração reservada': 'Storage fraction', 'Índice total (ST)': 'Total index (ST)', 'Primeira ordem (S1)': 'First order (S1)', 'Índice de Sobol': 'Sobol index', 'Área adicional irrigável total': 'Total additional irrigable area', 'Amostras': 'Samples', 'Novembro (soja)': 'November (soybean)', 'Mar a mai (soja tardia, milho 2ª safra)': 'Mar to May (late soybean, off-season maize)', 'Jun a set (cana, trigo)': 'Jun to Sep (sugarcane, wheat)', 'Sem lavoura ou sem vazão disponível': 'No cropland or no available flow', 'Dez a fev (soja)': 'Dec to Feb (soybean)', 'Mar a mai (milho 2ª safra)': 'Mar to May (off-season maize)', 'Jun a ago (trigo, cana)': 'Jun to Aug (wheat, sugarcane)', 'Outros meses ou sem lavoura': 'Other months or no cropland', 'Mês de maior comprometimento no cenário C5 (Q95 mensal, 50% estadual, 100% federal)': 'Month of largest commitment in scenario C5 (monthly Q95, 50% state, 100% federal)', 'R0\nreplicação': 'R0\nreplication', 'R1\n+ sucessão': 'R1\n+ succession', 'R2\n+ demanda P80': 'R2\n+ P80 demand', 'C1\n+ alocação\ncoerente na rede': 'C1\n+ network-\nconsistent rule', 'C2\n50% Q95': 'C2\n50% Q95', 'C3\nQ7,10': 'C3\nQ7,10', 'C4\n50% Q95\n+ reservação': 'C4\n50% Q95\n+ storage', 'C5\n50% Q95\nmensal': 'C5\n50% Q95\nmonthly', 'Neutra': 'Neutral', 'mediana': 'median', 'qu do sistema, P80 (L s⁻¹ ha⁻¹)': 'System qu, P80 (L s⁻¹ ha⁻¹)', 'Política fixa em C2 (50% da Q95 estadual, sem reservação)': 'Policy fixed at C2 (50% of state Q95, no storage)'}
# paleta das figuras: azul-marinho e verdes, com cinza só para "neutro" ou "sem dado"
S1, S2, CINZA = "#14305c", "#3c9d6b", "#d9d9d9"
AZUL_CL, VERDE_CL, VERDE_ESC = "#7d9cc6", "#a8d8b0", "#1f6f4a"
RAMPA = LinearSegmentedColormap.from_list("verde_marinho", ["#eef7e9", "#b5deb5", "#5fb487", "#23807a", "#1b4f78", "#0c2146"])
NOME_CEN = {"R0": "R0\nreplicação", "R1": "R1\n+ sucessão", "R2": "R2\n+ demanda P80",
            "C1": "C1\n+ alocação\ncoerente na rede",
            "C2": "C2\n50% Q95", "C3": "C3\nQ7,10", "C4": "C4\n50% Q95\n+ reservação",
            "C5": "C5\n50% Q95\nmensal"}
FASES = {"el_nino": "El Niño", "neutra": "Neutra", "la_nina": "La Niña"}


def br(x, nd=2):
    t = f"{x:.{nd}f}"
    return t if LANG == "en" else t.replace(".", ",")


def tr(t):
    return EN.get(t, t) if LANG == "en" else t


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
    ax.bar(x, a, 0.62, color=S1, label=tr("Intensificação (AAII)"))
    ax.bar(x, b, 0.62, bottom=a, color=S2, label=tr("Expansão sobre pastagem (AAIE)"),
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
    ax.set_xticks(x, [tr("Cap. 7\n(publicado)")] + [tr(NOME_CEN[c]) for c in passos])
    ax.set_ylabel(tr("Área adicional irrigável (milhões de ha)"))
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    eixos_limpos(ax)
    ax.set_title(tr("Q95 integral, T = 21 h"), loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "fig13_replicacao_para_modelo.png")
    plt.close(fig)


def fig14(s, cfg):
    """Texto preto de 16 pt e legenda abaixo do gráfico."""
    h0, fs, preto = cfg["demanda"]["horas_dia"], 16, "black"
    cen = ["C1", "C2", "C3", "C4", "C5"]
    b = s[s.horas == h0].set_index("cenario").loc[cen]
    fig, ax = plt.subplots(figsize=(11, 6.6))
    x = np.arange(len(cen))
    aaii, aaie = b["aaii_ha"] / 1e6, b["aaie_ha"] / 1e6
    barras_empilhadas(ax, x, aaii, aaie, rot=False)
    for xi, t in zip(x, aaii + aaie):
        ax.text(xi, t + 0.015, br(t), ha="center", va="bottom", fontsize=fs, color=preto)
    for h in cfg["demanda"].get("horas_dia_sensibilidade", []):
        t = s[s.horas == h].set_index("cenario").loc[cen, "aai_total_ha"] / 1e6
        ax.hlines(t, x - 0.2, x + 0.2, color="white", linewidth=5, zorder=3)
        ax.hlines(t, x - 0.2, x + 0.2, color=preto, linewidth=2.4, zorder=4, label=tr("Total com") + f" T = {h} h")
    ax.set_xticks(x, [tr("C1\nQ95 integral")] + [tr(NOME_CEN[c]) for c in cen[1:]])
    ax.set_ylabel(tr("Área adicional irrigável (milhões de ha)"), fontsize=fs, color=preto)
    ax.set_ylim(0, 1.0)
    ax.tick_params(labelsize=fs, labelcolor=preto, color=preto)
    eixos_limpos(ax)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_edgecolor(preto)
    ax.legend(frameon=False, fontsize=fs, labelcolor=preto, loc="upper center", bbox_to_anchor=(0.47, -0.24),
              ncol=3, columnspacing=1.4, handletextpad=0.5)
    fig.savefig(SAIDA / "fig14_cenarios_oferta.png")
    plt.close(fig)


def _mapa(ax, pr, i=0, n=1, rotulos=None, cols=1):
    """Base cartográfica (vizinhos, oceano, rios, graus) em torno do painel i de n."""
    linha, col = divmod(i, cols)
    linhas = -(-n // cols)
    mb.frente(ax, pr, LANG, rotulos=(i == 0) if rotulos is None else rotulos,
              escala=(i == n - 1), norte=(i == n - 1), xlab=(linha == linhas - 1), ylab=(col == 0))


def _painel(ax, letra, texto):
    ax.set_title(f"({letra}) {texto}", loc="left", fontsize=8.5, pad=4)


def _barra_classes(fig, cax, cmap, norm, rotulo, ticks, horizontal=True):
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, extend=getattr(norm, "extend", "neither"), orientation="horizontal" if horizontal else "vertical",
                      ticks=ticks, spacing="uniform" if isinstance(norm, BoundaryNorm) else "proportional")
    cb.set_label(rotulo, color=TINTA, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(color=TINTA2, labelcolor=TINTA2, labelsize=7, length=2)
    return cb


# área irrigável (% da ottobacia): rampa sequencial do verde-claro ao azul-marinho em sete classes
CLASSES = [0, 1, 2, 5, 10, 20, 40, 100]
VERDE = ListedColormap(RAMPA(np.linspace(0.0, 1.0, len(CLASSES) - 1)))
VERDE.set_bad("#ececec")


def fig15(r, g, pr, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    cen = ["C1", "C2", "C3", "C5"]
    area = g.set_index("cotrecho").area / 1e4
    gg = g.to_crs(mb.CRS)
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.0), gridspec_kw=dict(wspace=0.04, hspace=0.06))
    norm = BoundaryNorm(CLASSES, VERDE.N)
    for i, (ax, c) in enumerate(zip(axs.ravel(), cen)):
        t = r[(r.horas == h0) & (r.cenario == c)].set_index("cotrecho")
        v = (100 * (t["aaii_ha"] + t["aaie_ha"]) / area.reindex(t.index)).reindex(gg.cotrecho).to_numpy()
        mb.fundo(ax, LANG)
        gg.assign(v=v).plot(column="v", ax=ax, cmap=VERDE, norm=norm, linewidth=0, zorder=2,
                            missing_kwds={"color": "#ececec", "zorder": 2})
        _mapa(ax, pr, i, 4, cols=2)
        tot = (t["aaii_ha"] + t["aaie_ha"]).sum() / 1e6
        nome = tr("C1, Q95 integral") if c == "C1" else tr(NOME_CEN[c]).replace(chr(10), ", ")
        _painel(ax, "abcd"[i], f"{nome}, {br(tot)} " + tr("milhões de ha"))
    mb.encarte(fig, axs[0, 1], (0.74, 0.70, 0.26, 0.30))
    cax = fig.add_axes([0.30, 0.045, 0.42, 0.016])
    _barra_classes(fig, cax, VERDE, norm, tr("Área adicional irrigável (% da ottobacia)"), CLASSES)
    fig.savefig(SAIDA / "fig15_mapas_cenarios.png")
    plt.close(fig)


def fig16(r, g, pr, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    t = r[(r.horas == h0) & (r.cenario == "C2")].set_index("cotrecho")
    r0 = r[(r.horas == h0) & (r.cenario == "R0")].set_index("cotrecho")
    gg = g.to_crs(mb.CRS)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw=dict(wspace=0.04))
    v = np.r_[t["qu_int_ls_ha"], r0["qu_int_ls_ha"]]
    lim = np.nanpercentile(v, [2, 98])
    passo = 0.05
    bordas = np.round(np.arange(np.floor(lim[0] / passo) * passo, lim[1] + passo, passo), 2)
    rampa = ListedColormap(RAMPA(np.linspace(0.0, 1.0, len(bordas) + 1)))
    norm = BoundaryNorm(bordas, rampa.N, extend="both")
    for i, (ax, d, tit) in enumerate(((axs[0], r0, tr("ETc média das culturas (ponderada pela PAM)")),
                                      (axs[1], t, tr("ETc P80 dos sistemas de sucessão")))):
        mb.fundo(ax, LANG)
        gg.assign(v=d["qu_int_ls_ha"].reindex(gg.cotrecho).to_numpy()).plot(
            column="v", ax=ax, cmap=rampa, norm=norm, linewidth=0, zorder=2,
            missing_kwds={"color": "#ececec", "zorder": 2})
        _mapa(ax, pr, i, 2, cols=2, rotulos=(i == 1))
        _painel(ax, "ab"[i], f"{tit} ({tr('mediana')} {br(np.nanmedian(d['qu_int_ls_ha']))})")
    mb.encarte(fig, axs[0], (0.74, 0.70, 0.26, 0.30))
    cax = fig.add_axes([0.30, 0.02, 0.42, 0.03])
    _barra_classes(fig, cax, rampa, norm, "qu (L s⁻¹ ha⁻¹)", bordas[::2])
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
    ax.set_xticks([1, 2, 3], [tr(v) for v in FASES.values()])
    ax.set_ylabel(tr("qu do sistema, P80 (L s⁻¹ ha⁻¹)"))
    eixos_limpos(ax)
    ax.set_title(tr("Demanda por fase"), loc="left", fontsize=9)

    ax = axs[1]
    b = s[s.horas == h0].set_index("cenario")
    x = np.arange(3)
    w = 0.38
    so_dem = b.loc[[f"E_{f}_dem" for f in FASES], "aai_total_ha"] / 1e6
    ambos = b.loc[[f"E_{f}" for f in FASES], "aai_total_ha"] / 1e6
    ax.bar(x - w / 2 - 0.01, so_dem, w, color=CINZA, label=tr("Demanda da fase, Q95 de todos os anos"))
    ax.bar(x + w / 2 + 0.01, ambos, w, color=S1, label=tr("Demanda e Q95 da fase"))
    for xi, v1, v2 in zip(x, so_dem, ambos):
        ax.text(xi - w / 2, v1 + 0.015, br(v1), ha="center", fontsize=7.5, color=TINTA2)
        ax.text(xi + w / 2, v2 + 0.02, br(v2), ha="center", fontsize=7.5, color=TINTA2)
    ax.set_xticks(x, [tr(v) for v in FASES.values()])
    ax.set_ylim(0, 0.75)
    ax.set_ylabel(tr("AAII + AAIE (milhões de ha)"))
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    eixos_limpos(ax)
    ax.set_title(tr("Área irrigável no C2 (Q95 50% estadual, 100% federal)"), loc="left", fontsize=9)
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
    for i, (col, cor, rot) in enumerate((("otto_nc_gt50_pct", VERDE_CL, "> 50%"),
                                         ("otto_nc_gt80_pct", S2, "> 80%"),
                                         ("otto_nc_gt100_pct", S1, "> 100%"))):
        ax.bar(x + (i - 1) * (w + 0.01), b[col], w, color=cor, label=tr("NC final") + f" {rot}")
    ax.set_xticks(x, cen)
    ax.set_ylabel(tr("Ottobacias (%)"))
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    eixos_limpos(ax)
    ax.set_title(tr("Comprometimento da vazão de referência após a alocação"), loc="left", fontsize=9)
    ax = axs[1]
    baixo, medio = b["aaie_vigor_baixo_pct"], b["aaie_vigor_medio_pct"]
    alto = 100 - baixo - medio
    ax.barh(x, baixo, color=S1, label=tr("Vigor baixo"))
    ax.barh(x, medio, left=baixo, color=S2, label=tr("Vigor médio"), edgecolor="white")
    ax.barh(x, alto, left=baixo + medio, color=VERDE_CL, label=tr("Vigor alto ou sem dado"), edgecolor="white")
    ax.set_yticks(x, cen)
    ax.invert_yaxis()
    ax.set_xlabel(tr("Expansão sobre pastagem (%)"))
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(tr("Pastagem convertida, por vigor"), loc="left", fontsize=9)
    fig.savefig(SAIDA / "fig18_sustentabilidade.png")
    plt.close(fig)


def fig19(ind, am, nome="fig19_sobol.png", titulo="Área adicional irrigável total"):
    nomes = {"ea": "Ea", "horas": "T", "percentil": tr("Percentil da demanda"), "limiar": tr("Limiar de ISNA"),
             "kc_mult": "Kc", "cad_mult": "CAD" if LANG == "pt" else "AWC", "iasr": tr("Limite de aptidão"), "mosaico": tr("Regra do mosaico"),
             "fracao_q95": tr("Fração da Q95 estadual"), "f_reserv": tr("Fração reservada")}
    t = ind[ind.saida == "aai_total_ha"].sort_values("ST")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    y = np.arange(len(t))
    ax.barh(y + 0.2, t["ST"], 0.38, xerr=t["ST_ic"], color=S1, label=tr("Índice total (ST)"),
            error_kw={"ecolor": TINTA2, "elinewidth": 0.8})
    ax.barh(y - 0.2, t["S1"].clip(lower=0), 0.38, xerr=t["S1_ic"], color=VERDE_CL, label=tr("Primeira ordem (S1)"),
            error_kw={"ecolor": TINTA2, "elinewidth": 0.8})
    ax.set_yticks(y, [nomes[p] for p in t["parametro"]])
    ax.set_xlabel(tr("Índice de Sobol"))
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(tr(titulo), loc="left", fontsize=9)
    ax = axs[1]
    v = am["aai_total_ha"] / 1e6
    ax.hist(v, bins=40, color=S1, edgecolor="white", linewidth=0.5)
    q = np.percentile(v, [5, 50, 95])
    for qi, rot in zip(q, ("P5", "P50", "P95")):
        ax.axvline(qi, color=TINTA, linewidth=0.8, linestyle="--")
        ax.text(qi, ax.get_ylim()[1] * 0.97, f" {rot} {br(qi)}", fontsize=7.5, color=TINTA2, va="top")
    ax.set_xlabel(tr("AAII + AAIE (milhões de ha)"))
    ax.set_ylabel(tr("Amostras"))
    eixos_limpos(ax)
    ax.set_title((f"Uncertainty ({len(v):,} samples)" if LANG == "en" else f"Incerteza ({len(v):,} amostras)".replace(",", ".")), loc="left", fontsize=9)
    fig.savefig(SAIDA / nome)
    plt.close(fig)


def fig20(r, g, pr, cfg):
    h0 = cfg["demanda"]["horas_dia"]
    t = r[(r.horas == h0) & (r.cenario == "C5") & (r.a_int > 0) & np.isfinite(r.nc_int)].set_index("cotrecho")
    m = t["mes_limitante"]
    grupos = {tr("Novembro (soja)"): [10, 11], tr("Dez a fev (soja)"): [12, 1, 2],
              tr("Mar a mai (soja tardia, milho 2ª safra)"): [3, 4, 5], tr("Jun a set (cana, trigo)"): [6, 7, 8, 9]}
    cores = [VERDE_CL, S2, S1, AZUL_CL]
    cls = pd.Series(np.nan, index=m.index)
    for i, ms in enumerate(grupos.values()):
        cls[m.isin(ms)] = i
    gg = g.to_crs(mb.CRS)
    gg["v"] = cls.reindex(gg.cotrecho).to_numpy()
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    mb.fundo(ax, LANG)
    gg[gg.v.isna()].plot(ax=ax, color=CINZA, linewidth=0, zorder=2)
    gg[gg.v.notna()].plot(column="v", ax=ax, cmap=ListedColormap(cores), vmin=-0.5, vmax=3.5, linewidth=0,
                          zorder=2)
    mb.frente(ax, pr, LANG, rio_cor="#3d3d3d")
    mb.encarte(fig, ax, (0.735, 0.70, 0.265, 0.30))
    n = cls.value_counts()
    rot = [f"{k}, {100 * n.get(i, 0) / len(m):.0f}%" for i, k in enumerate(grupos)]
    leg = [Patch(color=c, label=k) for k, c in zip(rot, cores)] + [Patch(color=CINZA, label=tr("Sem lavoura ou sem vazão disponível"))]
    ax.legend(handles=leg, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    ax.set_title(tr("Mês de maior comprometimento no cenário C5 (Q95 mensal, 50% estadual, 100% federal)"), loc="left", fontsize=9)
    fig.savefig(SAIDA / "fig20_mes_limitante.png")
    plt.close(fig)


def main():
    global LANG, SAIDA
    if len(sys.argv) > 1 and sys.argv[1] == "en":
        LANG, SAIDA = "en", RAIZ / "figuras" / "en"
    if len(sys.argv) > 2:
        SAIDA = Path(sys.argv[2])
    SAIDA.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    r = ler("cenarios", "cenarios_ottobacia.parquet")
    s = ler("cenarios_resumo", "cenarios_resumo.csv")
    g, _ = geometrias()
    pr = mb.parana().geometry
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
    try:
        fig19(ler("sobol_fixa", "sobol_indices_politica_fixa.csv"),
              ler("sobol_amostras_fixa", "sobol_amostras_politica_fixa.parquet"),
              "fig21_sobol_politica_fixa.png", "Política fixa em C2 (50% da Q95 estadual, sem reservação)")
    except Exception as e:      # noqa: BLE001
        print("sem Sobol com política fixa:", e)
    print("figuras 13 a 21 gravadas")


if __name__ == "__main__":
    main()
