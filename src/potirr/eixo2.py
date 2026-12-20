"""Eixo 2 por ottobacia: ETc de projeto por cultura, qu por cultura e qu média ponderada (PAM).

Unidade espacial: ottobacia BHO 2017 5k do balanço hídrico 2020 da ANA que toca o PR (cotrecho).
Para cada ottobacia são usados:
  - clima BR-DWGD da célula de 0,1 grau que contém o centróide (pr e ETo decendiais, 1991 a 2020);
  - AWC (m3/m3) do asset da ANA no GEE, lida no centróide, e CAD = AWC x raiz da cultura;
  - janela de semeadura ZARC do município do centróide (sem zoneamento no município: janela
    estadual, decêndios presentes em pelo menos metade dos municípios zoneados);
  - pesos da qu média = área colhida PAM 2025 das 5 culturas no município.

Intermediários ficam em ~/.cache/potirr/eixo2 (fora do repositório).
"""
from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import clima, dados, demanda

CACHE = Path(os.environ.get("POTIRR_CACHE", Path.home() / ".cache" / "potirr")) / "eixo2"
MUNICIPIOS_PR = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/41"
                 "?intrarregiao=municipio&formato=application/vnd.geo%2Bjson&qualidade=intermediaria")
LIMITE_PR = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/41"
             "?formato=application/vnd.geo%2Bjson&qualidade=maxima")
PAM_COL = {"soja": "Soja (em grão)", "milho": "Milho (em grão)", "trigo": "Trigo (em grão)",
           "feijao": "Feijão (em grão)", "cana": "Cana-de-açúcar"}


def _cache(nome: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / nome


def ottobacias(cfg: dict) -> pd.DataFrame:
    """cotrecho, lat, lon (centróide), area_ha e geocodigo do município do centróide."""
    p = _cache("ottobacias_pr.parquet")
    if p.exists():
        return pd.read_parquet(p)
    pr = gpd.read_file(LIMITE_PR).to_crs(4674).union_all()
    g = gpd.read_file(dados.caminho("balanco"), layer="balanco_hidrico_quantitativo_microbacia_2020",
                      columns=["cotrecho"])
    g = g[g.intersects(pr)].copy()
    g["cotrecho"] = pd.to_numeric(g["cotrecho"]).astype("int64")
    crs_area = cfg["area_estudo"]["crs_area"]
    gm = g.to_crs(crs_area)
    g["area_ha"] = gm.area / 1e4
    cen = gpd.GeoDataFrame(g[["cotrecho", "area_ha"]], geometry=gm.representative_point(),
                           crs=crs_area).to_crs(4674)
    mun = gpd.read_file(MUNICIPIOS_PR).to_crs(4674)[["codarea", "geometry"]]
    j = gpd.sjoin(cen, mun, how="left", predicate="within").drop(columns="index_right")
    j = j[~j.index.duplicated()]
    fora = j["codarea"].isna()
    if fora.any():                                   # centróide fora do PR: município mais próximo
        prox = gpd.sjoin_nearest(cen[fora].to_crs(crs_area), mun.to_crs(crs_area), how="left")
        j.loc[fora, "codarea"] = prox[~prox.index.duplicated()]["codarea"]
    out = pd.DataFrame({"cotrecho": j["cotrecho"].to_numpy(), "area_ha": j["area_ha"].to_numpy(),
                        "lat": j.geometry.y.to_numpy(), "lon": j.geometry.x.to_numpy(),
                        "geocodigo": j["codarea"].astype("int64").to_numpy()})
    out.to_parquet(p)
    return out


def awc_centroides(cfg: dict, pts: pd.DataFrame) -> pd.Series:
    """AWC (m3/m3) do polígono de solo da ANA que contém o centróide de cada ottobacia."""
    campo = cfg["demanda"]["cad"]["campo"]
    solo = gpd.read_file(dados.caminho("awc"))[[campo, "geometry"]].to_crs(4674)
    solo = solo[solo[campo].notna()]
    p = gpd.GeoDataFrame(pts[["cotrecho"]], geometry=gpd.points_from_xy(pts.lon, pts.lat), crs=4674)
    j = gpd.sjoin(p, solo, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return pd.Series(j[campo].to_numpy(), index=pts.cotrecho.to_numpy(), name="awc")


def preencher_awc(pts: pd.DataFrame) -> pd.Series:
    """Sem solo no centróide (represa, área urbana): mediana do município, depois do estado."""
    awc = pts["awc"].copy()
    med_mun = pts.groupby("geocodigo")["awc"].transform("median")
    return awc.fillna(med_mun).fillna(awc.median())


def clima_celulas(cfg: dict, pts: pd.DataFrame) -> dict:
    """{(lat_c, lon_c): DataFrame decendial pr, ET}, com cache em parquet."""
    p = _cache("clima_celulas.parquet")
    ini, fim = cfg["demanda"]["periodo"]
    latc, lonc = clima.celula(pts["lat"], pts["lon"])
    pedidas = {f"{la:.2f}_{lo:.2f}" for la, lo in zip(np.round(latc, 2), np.round(lonc, 2))}
    d = pd.read_parquet(p) if p.exists() else None
    ok = (d is not None and pedidas <= set(d.index.get_level_values(0))
          and d.index.get_level_values(1).min() <= pd.Timestamp(ini)
          and d.index.get_level_values(1).max() >= pd.Timestamp(fim) - pd.Timedelta(days=11))
    if not ok:                                    # cache ausente, de outro período ou sem todas as células
        series = clima.series_por_celula(pts, ini, fim)
        d = pd.concat({f"{la:.2f}_{lo:.2f}": s[["pr", "ET"]] for (la, lo), s in series.items()},
                      names=["celula", "inicio"])
        d.to_parquet(p)
    return {tuple(float(x) for x in k.split("_")): g.droplevel(0) for k, g in d.groupby(level=0)}


def janelas_zarc(culturas) -> tuple[dict, dict]:
    """({(geocodigo, cultura): [decêndios]}, {cultura: janela estadual})."""
    j = pd.read_csv(dados.caminho("janelas"))
    j["decendios"] = [[int(x) for x in str(s).split(",") if x.strip().isdigit()] for s in j["decendios"]]
    j = j[j["decendios"].str.len() > 0]
    mapa = {(g, c): d for g, c, d in zip(j.geocodigo, j.cultura, j.decendios)}
    estadual = {}
    for c in culturas:
        dc = j[j.cultura == c]
        cont = pd.Series([x for d in dc.decendios for x in d]).value_counts()
        estadual[c] = sorted(cont[cont >= 0.5 * len(dc)].index.tolist()) if len(dc) else None
    return mapa, estadual


def pesos_pam(culturas) -> pd.DataFrame:
    pam = pd.read_csv(dados.caminho("pam")).set_index("cod_ibge")
    return pd.DataFrame({c: pam[PAM_COL[c]] for c in culturas}).fillna(0.0)


def calcular(cfg: dict, pts: pd.DataFrame | None = None, progresso: bool = True) -> pd.DataFrame:
    """Tabela por ottobacia com a ETc de projeto (mm/dia) de cada cultura em todas as variantes.

    Colunas por cultura c (ver demanda.etc_projeto_dist):
      etc_c                         replicação (média, CAD base, limiar base) e qu_c, qu_media (L s-1 ha-1)
      etc_c_media_k{i}_l{j}         média, multiplicador de CAD i e limiar de ISNA j
      etc_c_p{q}_k{i}_l{j}          percentil q entre anos
      etc_c_enso_{media,p80}_{fase} por fase do ENSO (CAD e limiar base)
      etc_c_mensal_{media,p80}_m{mm} por mês do ano (CAD e limiar base)
    """
    from . import enso

    culturas = cfg["culturas"]
    dm = cfg["demanda"]
    sens = dm["sensibilidade"]
    mults = np.asarray(sens["cad_mult"], float)
    lims = np.asarray(sens["isna_limiares"], float)
    percs = tuple(sens["percentis"])
    kb = int(np.argmin(np.abs(mults - 1.0)))
    lb = int(np.argmin(np.abs(lims - dm["isna_critico"])))
    fase_mes = enso.fases()
    pts = ottobacias(cfg) if pts is None else pts
    pts = pts.copy()
    if "awc" not in pts:
        pts["awc"] = awc_centroides(cfg, pts).to_numpy()
    pts["awc_sem_dado"] = pts["awc"].isna()
    pts["awc"] = preencher_awc(pts)
    latc, lonc = clima.celula(pts["lat"], pts["lon"])
    pts["lat_c"], pts["lon_c"] = np.round(latc, 2), np.round(lonc, 2)
    cel = clima_celulas(cfg, pts)
    mapa_j, jan_est = janelas_zarc(culturas)

    cols = {}
    for c, par in culturas.items():
        pts[f"cad_{c}"] = np.round(demanda.cad_mm(pts["awc"], par["raiz_cm"], dm["cad"]["unidade_awc"]))
        pts[f"janela_zarc_{c}"] = [(g, c) in mapa_j for g in pts.geocodigo]
        nomes = ([f"etc_{c}_media_k{i}_l{j}" for i in range(len(mults)) for j in range(len(lims))]
                 + [f"etc_{c}_p{q}_k{i}_l{j}" for q in percs for i in range(len(mults)) for j in range(len(lims))]
                 + [f"etc_{c}_enso_{e}_{f}" for e in ("media", "p80") for f in demanda.FASES_ENSO]
                 + [f"etc_{c}_mensal_{e}_m{m:02d}" for e in ("media", "p80") for m in range(1, 13)])
        for nm in nomes:
            cols[nm] = np.full(len(pts), np.nan, dtype="float32")

    pos = pd.Series(np.arange(len(pts)), index=pts.index)
    grupos = pts.groupby(["lat_c", "lon_c", "geocodigo"]).groups
    for k, ((la, lo, geo), idx) in enumerate(grupos.items()):
        serie = cel.get((float(la), float(lo)))
        if serie is None or serie[["pr", "ET"]].isna().all().any():
            continue
        serie = serie.dropna()
        ii = pos[idx].to_numpy()
        for c, par in culturas.items():
            jan = mapa_j.get((geo, c)) or jan_est.get(c)
            cad0 = pts.loc[idx, f"cad_{c}"].to_numpy(float)
            u = np.unique(cad0)
            todas = np.unique(np.round(np.outer(mults, u).ravel()))
            r = demanda.etc_projeto_dist(serie, par, todas, lims, jan, fase_mes, percs)
            onde = {v: n for n, v in enumerate(r["cads"])}
            for i, mlt in enumerate(mults):
                sel = np.array([onde[v] for v in np.round(mlt * cad0)])
                for j in range(len(lims)):
                    cols[f"etc_{c}_media_k{i}_l{j}"][ii] = r["media"][sel, j]
                    for qi, q in enumerate(percs):
                        cols[f"etc_{c}_p{q}_k{i}_l{j}"][ii] = r["p"][sel, j, qi]
                if i == kb:
                    for fi, f in enumerate(demanda.FASES_ENSO):
                        cols[f"etc_{c}_enso_media_{f}"][ii] = r["enso_media"][sel, lb, fi]
                        cols[f"etc_{c}_enso_p80_{f}"][ii] = r["enso_p80"][sel, lb, fi]
                    for m in range(12):
                        cols[f"etc_{c}_mensal_media_m{m + 1:02d}"][ii] = r["mensal_media"][sel, lb, m]
                        cols[f"etc_{c}_mensal_p80_m{m + 1:02d}"][ii] = r["mensal_p80"][sel, lb, m]
        if progresso and k % 200 == 0:
            print(f"  {k}/{len(grupos)} grupos célula x município", flush=True)

    pts = pd.concat([pts, pd.DataFrame(cols, index=pts.index)], axis=1)
    for c in culturas:
        pts[f"etc_{c}"] = pts[f"etc_{c}_media_k{kb}_l{lb}"].astype(float)
        pts[f"qu_{c}"] = 1000 * demanda.vazao_unitaria(pts[f"etc_{c}"], dm["ea"], dm["horas_dia"])
    qus = pts[[f"qu_{c}" for c in culturas]].set_axis(list(culturas), axis=1)
    if dm.get("qu_media", "ponderada_pam") == "ponderada_pam":
        w = pesos_pam(culturas).reindex(pts.geocodigo.to_numpy()).fillna(0.0)
        w.index = qus.index
        pts["qu_media"] = demanda.qu_media(qus, w).to_numpy()
    else:
        pts["qu_media"] = qus.mean(axis=1)
    return pts
