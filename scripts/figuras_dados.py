"""Figuras dos dados de entrada (lidos do Release dados-v1) em figuras/dados/.

Uso: python scripts/figuras_dados.py [nome ...]   (sem argumentos: todas)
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
import rasterio  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import dados, eixo2  # noqa: E402

sys.path.insert(0, str(RAIZ / "scripts"))
from figuras_eixo2 import AZUL, CMAP, GRADE, TINTA, TINTA2, barra, moldura  # noqa: E402

SAIDA = RAIZ / "figuras" / "dados"
CRS = "EPSG:5880"
CINZA = "#d9d9d9"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"     # slots categóricos 1 a 3, ordem fixa
NOMES = {"soja": "Soja", "milho": "Milho 2ª safra", "trigo": "Trigo", "feijao": "Feijão",
         "cana": "Cana-de-açúcar"}
PIXEL_HA = (29.98 ** 2) * np.cos(np.radians(24.6)) / 1e4     # pixel MapBiomas a ~24,6 S
CMAP_T = CMAP.copy()
CMAP_T.set_bad((0, 0, 0, 0))              # fora do PR: transparente
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def pr_4326():
    return gpd.read_file(eixo2.LIMITE_PR).to_crs(4326)


def pr_5880():
    return gpd.read_file(eixo2.LIMITE_PR).to_crs(CRS)


def ler_raster(chave, passo):
    """Leitura reduzida (vizinho mais próximo, 1 a cada passo pixels) e extensão para imshow."""
    with rasterio.open(dados.caminho(chave)) as s:
        a = s.read(1, out_shape=(s.height // passo, s.width // passo))
        b = s.bounds
        return a, (b.left, b.right, b.bottom, b.top), s.nodata


def ax_raster(figsize=(7, 4.6)):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def finalizar_raster(fig, ax, pr, nome):
    pr.boundary.plot(ax=ax, color=TINTA2, linewidth=0.5)
    b = pr.total_bounds
    ax.set_xlim(b[0] - 0.05, b[2] + 0.05)
    ax.set_ylim(b[1] - 0.05, b[3] + 0.05)
    ax.set_axis_off()
    ax.set_aspect(1 / np.cos(np.radians(-24.6)))     # aproxima a proporção métrica
    fig.savefig(SAIDA / nome)
    plt.close(fig)


def mascara_pr(a, ext, pr):
    """Pixels fora do PR viram NaN (para não pintar o entorno)."""
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine
    h, w = a.shape
    t = Affine((ext[1] - ext[0]) / w, 0, ext[0], 0, -(ext[3] - ext[2]) / h, ext[3])
    return geometry_mask(pr.geometry, out_shape=(h, w), transform=t)


def d01_uso_solo(cfg):
    a, ext, _ = ler_raster("cobertura", 8)
    pr = pr_4326()
    u = cfg["uso_solo"]
    cat = np.where(np.isin(a, u["classes_agricultura"]), 1, np.where(np.isin(a, u["classes_pastagem"]), 2, 3))
    cat = np.ma.masked_where(mascara_pr(a, ext, pr) | (a == 0), cat)
    fig, ax = ax_raster()
    ax.imshow(cat, extent=ext, cmap=ListedColormap([S1, S2, CINZA]), vmin=0.5, vmax=3.5,
              interpolation="nearest")
    ax.legend(handles=[Patch(color=S1, label="Agricultura"), Patch(color=S2, label="Pastagem"),
                       Patch(color=CINZA, label="Demais classes")],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    ax.set_title("MapBiomas Coleção 11, 2025", loc="left", fontsize=9, color=TINTA2)
    finalizar_raster(fig, ax, pr, "d01_uso_solo_mapbiomas_2025.png")


def d02_irrigacao(cfg):
    with rasterio.open(dados.caminho("irrigacao")) as s:
        a = s.read(1) > 0
        b = s.bounds
    k = 37                                                  # ~1 km
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    frac = a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3)) * 100
    ext = (b.left, b.left + w * (b.right - b.left) / a.shape[1], b.top - h * (b.top - b.bottom) / a.shape[0], b.top)
    pr = pr_4326()
    fora = mascara_pr(frac, ext, pr)
    ha_pr = float((frac[~fora] / 100).sum() * k * k * PIXEL_HA)
    fig, ax = ax_raster()
    base = np.ma.masked_where(fora, np.ones_like(frac))
    ax.imshow(base, extent=ext, cmap=ListedColormap(["#f3f3f3"]), interpolation="nearest")
    norm = Normalize(0, 50)
    ax.imshow(np.ma.masked_where(fora | (frac <= 0), frac), extent=ext, cmap=CMAP_T, norm=norm,
              interpolation="nearest")
    barra(fig, ax, norm, "Área irrigada na célula de ~1 km (%)", extend="max")
    ax.set_title(f"MapBiomas irrigação, Coleção 10, {cfg['uso_solo']['ano_irrigacao']} "
                 f"(dentro do PR: {ha_pr / 1e3:.0f} mil ha)".replace(".", ","),
                 loc="left", fontsize=9, color=TINTA2)
    finalizar_raster(fig, ax, pr, "d02_irrigacao_mapbiomas.png")


def d03_altitude(cfg):
    a, ext, nd = ler_raster("altitude", 8)
    pr = pr_4326()
    z = np.ma.masked_where(mascara_pr(a, ext, pr) | (a == nd), a.astype(float))
    fig, ax = ax_raster()
    norm = Normalize(0, 1400)
    ax.imshow(z, extent=ext, cmap=CMAP_T, norm=norm, interpolation="nearest")
    acima = np.ma.masked_where(z.filled(0) <= cfg["restricoes"]["altitude_max_m"], np.ones_like(a))
    ax.imshow(acima, extent=ext, cmap=ListedColormap([S2]), interpolation="nearest")
    barra(fig, ax, norm, "Altitude (m)", extend="max")
    n_acima = int((z.filled(0) > cfg["restricoes"]["altitude_max_m"]).sum())
    rot = (f"> {cfg['restricoes']['altitude_max_m']} m, excluída" if n_acima else
           f"> {cfg['restricoes']['altitude_max_m']} m: nenhum pixel no PR (máx. {int(z.max())} m)")
    ax.legend(handles=[Patch(color=S2, label=rot)],
              loc="upper left", bbox_to_anchor=(0.0, 0.04), frameon=False, fontsize=8)
    ax.set_title("Copernicus DEM GLO-30", loc="left", fontsize=9, color=TINTA2)
    finalizar_raster(fig, ax, pr, "d03_altitude.png")


def d04_declividade(cfg):
    a, ext, nd = ler_raster("declividade", 8)
    pr = pr_4326()
    d = np.ma.masked_where(mascara_pr(a, ext, pr) | (a == nd), a / 10.0)
    lim = cfg["restricoes"]["declividade_max_graus"]
    fig, ax = ax_raster()
    norm = Normalize(0, lim)
    ax.imshow(np.ma.masked_where(d > lim, d), extent=ext, cmap=CMAP_T, norm=norm, interpolation="nearest")
    ax.imshow(np.ma.masked_where(d.filled(0) <= lim, np.ones_like(a)), extent=ext,
              cmap=ListedColormap([S2]), interpolation="nearest")
    barra(fig, ax, norm, "Declividade (graus)")
    frac = float((d > lim).sum() / d.count() * 100)
    ax.legend(handles=[Patch(color=S2, label=f"> {lim} graus, excluída ({frac:.1f}% do PR)".replace(".", ","))],
              loc="upper left", bbox_to_anchor=(0.0, 0.04), frameon=False, fontsize=8)
    ax.set_title("Derivada do Copernicus DEM GLO-30", loc="left", fontsize=9, color=TINTA2)
    finalizar_raster(fig, ax, pr, "d04_declividade.png")


def d05_aptidao(cfg):
    a = gpd.read_file(dados.caminho("aptidao"), columns=["simb_apt"]).to_crs(CRS)
    a["grupo"] = pd.to_numeric(a["simb_apt"].str[0], errors="coerce")
    a = a[a["grupo"].between(1, 6)]
    pr = pr_5880()
    a = gpd.clip(a, pr)
    cores = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]   # 1 (melhor) a 6
    i = cfg["restricoes"]["iasr"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    a.plot(column="grupo", ax=ax, cmap=ListedColormap(cores), norm=BoundaryNorm(np.arange(0.5, 7.5), 6),
           linewidth=0)
    moldura(ax, pr)
    rot = {1: "1 lavoura, nível alto", 2: "2 lavoura, nível médio", 3: "3 lavoura, nível baixo",
           4: "4 pastagem plantada", 5: "5 silvicultura ou pastagem natural", 6: "6 preservação"}
    ax.legend(handles=[Patch(color=c, label=rot[g + 1]) for g, c in enumerate(cores)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7, title="Grupo de aptidão", title_fontsize=7)
    ax.set_title(f"Embrapa, aptidão agrícola. Lavoura: grupos {i['classes_aptas_lavoura']}; "
                 f"pastagem: {i['classes_aptas_pastagem']}", loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "d05_aptidao_agricola.png")
    plt.close(fig)


def d06_awc(cfg):
    s = gpd.read_file(dados.caminho("awc")).to_crs(CRS)
    pr = pr_5880()
    s = gpd.clip(s, pr)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    norm = Normalize(0.05, 0.17)
    s.plot(column="AWC", ax=ax, cmap=CMAP, norm=norm, linewidth=0, missing_kwds={"color": CINZA})
    moldura(ax, pr)
    barra(fig, ax, norm, "AWC (m³ m⁻³)", extend="both")
    ax.legend(handles=[Patch(color=CINZA, label="Sem dado (água, área urbana)")], loc="lower left",
              frameon=False, fontsize=8)
    ax.set_title("ANA, água disponível do solo", loc="left", fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / "d06_awc_solos.png")
    plt.close(fig)


def d07_areas_protegidas(cfg):
    r = cfg["restricoes"]
    pr = pr_5880()
    w = gpd.read_file(dados.caminho("wdpa")).to_crs(CRS)
    uc = gpd.clip(w[w.DESIG.isin(r["uc_pi_desig"])], pr)
    uc = uc[uc.geom_type.str.contains("Polygon")]
    ti_todas = gpd.clip(w[w.DESIG.isin(r["ti_desig"])], pr)
    ti = ti_todas[ti_todas.geom_type.str.contains("Polygon")]
    import shapely
    n_aprox = int((shapely.get_num_coordinates(ti.geometry.values) <= 5).sum())   # geometria aproximada
    qu = gpd.clip(gpd.read_file(dados.caminho("quilombos")).to_crs(CRS), pr)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    pr.plot(ax=ax, color="#f3f3f3", linewidth=0)
    for g, cor in ((uc, S1), (ti, S2), (qu, S3)):
        g.plot(ax=ax, color=cor, linewidth=0.3, edgecolor="white")
    moldura(ax, pr)
    ha = lambda g: g.area.sum() / 1e4 / 1e3  # noqa: E731  mil ha
    ax.legend(handles=[Patch(color=S1, label=f"UC de proteção integral ({len(uc)}; {ha(uc):.0f} mil ha)"),
                       Patch(color=S2, label=f"Terra indígena ({len(ti)}; {ha(ti):.0f} mil ha; {n_aprox} com contorno aproximado no WDPA)"),
                       Patch(color=S3, label=f"Território quilombola ({len(qu)}; {ha(qu):.0f} mil ha)")],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    ax.set_title("Áreas excluídas (WDPA e IBGE). APP de 30 e 50 m não mostrada", loc="left",
                 fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / "d07_areas_protegidas.png")
    plt.close(fig)


def _otto_balanco():
    pr = pr_5880()
    g = gpd.read_file(dados.caminho("balanco"), layer="balanco_hidrico_quantitativo_microbacia_2020",
                      columns=["cotrecho", "disp_q95", "bal_perc", "classe"]).to_crs(CRS)
    g = g[g.intersects(pr.union_all())]
    g["geometry"] = g.geometry.simplify(150)
    return gpd.clip(g, pr), pr


def d08_d09_balanco(cfg):
    g, pr = _otto_balanco()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    v = g["disp_q95"].where(g["disp_q95"] > 0)
    norm = LogNorm(max(np.nanpercentile(v, 1), 1e-3), np.nanpercentile(v, 99.5))
    g.assign(v=v).plot(column="v", ax=ax, cmap=CMAP, norm=norm, linewidth=0, missing_kwds={"color": CINZA})
    moldura(ax, pr)
    barra(fig, ax, norm, "Q95 no exutório da ottobacia (m³ s⁻¹, escala log)", extend="both")
    ax.set_title("ANA, balanço hídrico 2020: disponibilidade (Q95)", loc="left", fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / "d08_disponibilidade_q95.png")
    plt.close(fig)

    ordem = ["baixo", "mediano", "alto", "muito alto", "crítico"]
    cores = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    g["c"] = g["classe"].str.strip().str.lower().map({k: i for i, k in enumerate(ordem)})
    fig, ax = plt.subplots(figsize=(7, 4.6))
    g.plot(column="c", ax=ax, cmap=ListedColormap(cores), norm=BoundaryNorm(np.arange(-0.5, 5.5), 5),
           linewidth=0, missing_kwds={"color": CINZA})
    moldura(ax, pr)
    cont = g["c"].value_counts()
    ax.legend(handles=[Patch(color=c, label=f"{k} ({cont.get(i, 0)})") for i, (k, c) in enumerate(zip(ordem, cores))],
              loc="upper left", bbox_to_anchor=(0.0, 0.04), frameon=False, fontsize=8, title="Comprometimento (nº de ottobacias)",
              title_fontsize=8)
    ax.set_title("ANA, balanço hídrico 2020: demanda acumulada / Q95", loc="left", fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / "d09_comprometimento_ana.png")
    plt.close(fig)


def d10_pam(cfg):
    p = pd.read_csv(dados.caminho("pam"))
    tot = pd.Series({NOMES[c]: p[eixo2.PAM_COL[c]].sum() / 1e6 for c in cfg["culturas"]}).sort_values()
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh(tot.index, tot.values, color=S1, height=0.6)
    for y, v in enumerate(tot.values):
        ax.text(v + 0.06, y, f"{v:.2f}".replace(".", ","), va="center", fontsize=8, color=TINTA2)
    ax.set_xlabel("Área colhida em 2025 (milhões de ha)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("IBGE, PAM 2025, Paraná", loc="left", fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / "d10_pam_area_colhida.png")
    plt.close(fig)


def d11_zarc(cfg):
    j = pd.read_csv(dados.caminho("janelas"))
    j["d"] = [[int(x) for x in str(s).split(",") if x.strip().isdigit()] for s in j["decendios"]]
    culturas = list(cfg["culturas"])
    m = np.zeros((len(culturas), 36))
    for i, c in enumerate(culturas):
        dc = j[j.cultura == c]
        for lista in dc.d:
            for d in lista:
                m[i, d - 1] += 1
        m[i] /= max(len(dc), 1)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    im = ax.imshow(m * 100, aspect="auto", cmap=CMAP, vmin=0, vmax=100, interpolation="nearest")
    ax.set_yticks(range(len(culturas)), [f"{NOMES[c]} ({(j.cultura == c).sum()})" for c in culturas])
    ax.set_xticks(np.arange(1, 36, 3), MESES)
    ax.set_xticks(np.arange(-0.5, 36, 3), minor=True)
    ax.grid(which="minor", axis="x", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Municípios com o decêndio na janela (%)")
    cb.outline.set_visible(False)
    ax.set_title("ZARC: janelas de semeadura (risco de 20%) por decêndio; entre parênteses, nº de municípios",
                 loc="left", fontsize=8, color=TINTA2)
    fig.savefig(SAIDA / "d11_zarc_janelas.png")
    plt.close(fig)


def d12_clima(cfg):
    p = eixo2.CACHE / "clima_celulas.parquet"
    if not p.exists():
        print("  clima: rode antes scripts/rodar_eixo2.py (cache do BR-DWGD)")
        return
    d = pd.read_parquet(p).reset_index()
    d["ano"] = pd.to_datetime(d["inicio"]).dt.year
    anual = d.groupby(["celula", "ano"])[["pr", "ET"]].sum().groupby("celula").mean()
    xy = anual.index.str.split("_", expand=True)
    anual["lat"] = [float(a) for a, _ in xy]
    anual["lon"] = [float(b) for _, b in xy]
    pr = pr_4326()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, rot in ((axs[0], "pr", "Precipitação (mm ano⁻¹)"), (axs[1], "ET", "ETo (mm ano⁻¹)")):
        norm = Normalize(*np.percentile(anual[col], [1, 99]))
        ax.scatter(anual.lon, anual.lat, c=anual[col], cmap=CMAP, norm=norm, s=4.5, marker="s", linewidths=0)
        pr.boundary.plot(ax=ax, color=TINTA2, linewidth=0.5)
        ax.set_axis_off()
        ax.set_aspect(1 / np.cos(np.radians(-24.6)))
        barra(fig, ax, norm, rot, extend="both")
    axs[0].set_title(f"BR-DWGD, médias anuais {cfg['demanda']['periodo'][0][:4]} a "
                     f"{cfg['demanda']['periodo'][1][:4]}, células de 0,1 grau", loc="left", fontsize=9, color=TINTA2)
    fig.savefig(SAIDA / "d12_clima_brdwgd.png")
    plt.close(fig)


FIGS = {"uso": d01_uso_solo, "irrigacao": d02_irrigacao, "altitude": d03_altitude,
        "declividade": d04_declividade, "aptidao": d05_aptidao, "awc": d06_awc,
        "protegidas": d07_areas_protegidas, "balanco": d08_d09_balanco, "pam": d10_pam,
        "zarc": d11_zarc, "clima": d12_clima}


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome in sys.argv[1:] or FIGS:
        print(nome, flush=True)
        FIGS[nome](cfg)
    print("\n".join(sorted(p.name for p in SAIDA.glob("*.png"))))


if __name__ == "__main__":
    main()
