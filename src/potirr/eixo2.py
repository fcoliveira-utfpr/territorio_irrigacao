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


def awc_centroides(cfg: dict, pts: pd.DataFrame, lote: int = 2500) -> pd.Series:
    """AWC (m3/m3) no centróide de cada ottobacia, do asset de solos da ANA (consulta interativa)."""
    p = _cache("awc_centroides.parquet")
    if p.exists():
        return pd.read_parquet(p)["awc"]
    import ee
    ee.Initialize(project=cfg.get("gee_projeto", "fcoliveira"))
    c = cfg["demanda"]["cad"]
    img = (ee.FeatureCollection(c["asset_gee"]).filter(ee.Filter.notNull([c["campo"]]))
           .reduceToImage([c["campo"]], ee.Reducer.first()).rename("awc"))
    vals = {}
    for i in range(0, len(pts), lote):
        sub = pts.iloc[i:i + lote]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lo, la]), {"cotrecho": int(ct)})
                                   for ct, la, lo in zip(sub.cotrecho, sub.lat, sub.lon)])
        r = img.reduceRegions(fc, ee.Reducer.first(), scale=250, tileScale=4)
        for f in r.getInfo()["features"]:
            vals[f["properties"]["cotrecho"]] = f["properties"].get("first")
    awc = pd.Series(vals, name="awc", dtype=float).reindex(pts.cotrecho.to_numpy())
    pd.DataFrame({"awc": awc}).to_parquet(p)
    return awc


def preencher_awc(pts: pd.DataFrame) -> pd.Series:
    """Sem solo no centróide (represa, área urbana): mediana do município, depois do estado."""
    awc = pts["awc"].copy()
    med_mun = pts.groupby("geocodigo")["awc"].transform("median")
    return awc.fillna(med_mun).fillna(awc.median())


def clima_celulas(cfg: dict, pts: pd.DataFrame) -> dict:
    """{(lat_c, lon_c): DataFrame decendial pr, ET}, com cache em parquet."""
    p = _cache("clima_celulas.parquet")
    ini, fim = cfg["demanda"]["periodo"]
    if p.exists():
        d = pd.read_parquet(p)
    else:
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
    """Tabela por ottobacia: etc_<cultura>, qu_<cultura> (L s-1 ha-1) e qu_media (L s-1 ha-1)."""
    culturas = cfg["culturas"]
    dm = cfg["demanda"]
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

    for c, par in culturas.items():
        pts[f"cad_{c}"] = np.round(demanda.cad_mm(pts["awc"], par["raiz_cm"], dm["cad"]["unidade_awc"]))
        pts[f"etc_{c}"] = np.nan
        pts[f"janela_zarc_{c}"] = [(g, c) in mapa_j for g in pts.geocodigo]

    grupos = pts.groupby(["lat_c", "lon_c", "geocodigo"]).groups
    for k, ((la, lo, geo), idx) in enumerate(grupos.items()):
        serie = cel.get((float(la), float(lo)))
        if serie is None or serie[["pr", "ET"]].isna().all().any():
            continue
        serie = serie.dropna()
        sub = pts.loc[idx]
        for c, par in culturas.items():
            jan = mapa_j.get((geo, c)) or jan_est.get(c)
            r = demanda.etc_projeto_lote(serie, par, sub[f"cad_{c}"].to_numpy(), dm["isna_critico"], jan)
            pts.loc[idx, f"etc_{c}"] = r["etc_proj_mm_dia"].reindex(sub[f"cad_{c}"].to_numpy()).to_numpy()
        if progresso and k % 200 == 0:
            print(f"  {k}/{len(grupos)} grupos célula x município", flush=True)

    for c in culturas:
        pts[f"qu_{c}"] = 1000 * demanda.vazao_unitaria(pts[f"etc_{c}"], dm["ea"], dm["horas_dia"])
    qus = pts[[f"qu_{c}" for c in culturas]].set_axis(list(culturas), axis=1)
    if dm.get("qu_media", "ponderada_pam") == "ponderada_pam":
        w = pesos_pam(culturas).reindex(pts.geocodigo.to_numpy()).fillna(0.0)
        w.index = qus.index
        pts["qu_media"] = demanda.qu_media(qus, w).to_numpy()
    else:
        pts["qu_media"] = qus.mean(axis=1)
    return pts
