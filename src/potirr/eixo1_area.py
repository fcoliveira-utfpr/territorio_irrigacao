"""Eixo 1: áreas agricultáveis por ottobacia, processadas localmente a partir do Release dados-v1.

Grade: a do MapBiomas (EPSG:4326, ~30 m) recortada no retângulo do PR. Em blocos, cada pixel recebe
o índice da ottobacia, as máscaras de restrição e a área do pixel (ha, esfera autálica), e as
áreas são somadas por ottobacia (np.bincount).

Restrições (Cap. 7): altitude > 1800 m, declividade > 25 graus, APP (30 m dos trechos de drenagem,
50 m das nascentes), UC de proteção integral, terras indígenas, territórios quilombolas e baixa
aptidão agrícola (Embrapa, no lugar do IASR; lavoura: grupos 1 a 3, pastagem: 1 a 4).

Saídas por ottobacia (ha):
  a_agri      agricultura não irrigada, sem restrição e apta para lavoura (intensificação)
  a_past      pastagem sem restrição e apta para pastagem (expansão)
  ai          área irrigada atual (MapBiomas irrigação)
  agri_total, past_total   totais sem restrição; area_pr  área da ottobacia dentro do PR
  (pixels fora do limite estadual do IBGE não entram em nenhuma soma)
  awc_media   AWC média ponderada pela área (m3/m3)
Desdobramentos (incrementos do projeto; todos somam dentro de a_agri ou a_past):
  a_cana, a_soja_2s, a_soja_1s, a_temp_2s, a_temp_1s, a_outras
              a_agri por classe MapBiomas (20 cana, 39 soja, 41 outras temporárias, demais) e
              presença de segunda safra (MapBiomas Col. 11, segunda safra)
  a_agri_g12  a_agri só com aptidão dos grupos 1 e 2 (sensibilidade do limite de aptidão)
  a_mos_lav, a_mos_past   mosaico de usos (classe 21) apto para lavoura e para pastagem
  a_past_v1, a_past_v2, a_past_v3   a_past por vigor (MapBiomas Col. 11: baixo, médio, alto)
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window

from . import dados

LIMITE_PR = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/41"
             "?formato=application/vnd.geo%2Bjson&qualidade=maxima")
R_AUTALICO = 6371007.181          # m
BLOCO = 2048


def _area_linha_ha(y_topo: float, res: float, n: int) -> np.ndarray:
    """Área (ha) de um pixel de res graus em cada uma das n linhas a partir da latitude y_topo."""
    lat = np.radians(y_topo - res * np.arange(n + 1))
    return (R_AUTALICO ** 2 * np.radians(res) * np.abs(np.diff(np.sin(lat)))) / 1e4


def ottobacias() -> gpd.GeoDataFrame:
    pr = gpd.read_file(LIMITE_PR).to_crs(4674).union_all()
    g = gpd.read_file(dados.caminho("balanco"), layer="balanco_hidrico_quantitativo_microbacia_2020",
                      columns=["cotrecho"])
    g = g[g.intersects(pr)].copy()
    g["cotrecho"] = pd.to_numeric(g["cotrecho"]).astype("int64")
    g["geometry"] = shapely.force_2d(g.geometry.values)
    return g.to_crs(4326).reset_index(drop=True)


def exclusoes(cfg: dict) -> gpd.GeoSeries:
    """APP (trechos e nascentes), UC de proteção integral, TI e quilombos, em EPSG:4326."""
    r = cfg["restricoes"]
    crs_m = cfg["area_estudo"]["crs_area"]
    buf = r["app_buffer_m"]
    t = gpd.read_file(dados.caminho("trechos"), columns=["cotrecho", "nuareacont", "nuareamont"])
    t = t.set_geometry(shapely.force_2d(t.geometry.values)).to_crs(crs_m)
    cab = t[(t["nuareamont"] - t["nuareacont"]).abs() < 1e-6]
    # trecho digitalizado de montante para jusante: o primeiro vértice é a nascente
    nasc = shapely.points(np.array([shapely.get_coordinates(gm)[0] for gm in cab.geometry]))
    partes = [t.geometry.buffer(buf["rio"]), gpd.GeoSeries(nasc, crs=crs_m).buffer(buf["nascente"])]
    uc = gpd.read_file(dados.caminho("cnuc"))
    partes.append(uc[uc["grupo"] == r["uc_grupo"]].to_crs(crs_m).geometry)
    partes.append(gpd.read_file(dados.caminho("funai")).to_crs(crs_m).geometry)
    partes.append(gpd.read_file(dados.caminho("quilombos")).to_crs(crs_m).geometry)
    geo = pd.concat([p.to_crs(4326) for p in partes], ignore_index=True)
    return gpd.GeoSeries(shapely.force_2d(geo.values), crs=4326)


def aptidao() -> gpd.GeoDataFrame:
    a = gpd.read_file(dados.caminho("aptidao"), columns=["simb_apt"])
    a["grupo"] = pd.to_numeric(a["simb_apt"].str[0], errors="coerce").fillna(0).astype("uint8")
    a = a[a["grupo"] > 0]
    return a.set_geometry(shapely.force_2d(a.geometry.values)).to_crs(4326).reset_index(drop=True)


def solos(cfg: dict) -> gpd.GeoDataFrame:
    campo = cfg["demanda"]["cad"]["campo"]
    s = gpd.read_file(dados.caminho("awc"))
    s = s[s[campo].notna()].copy()
    s["awc_mil"] = (s[campo] * 1000).round().astype("uint16")
    return s.to_crs(4326).reset_index(drop=True)


def _queimar(geo: gpd.GeoSeries, valores, limites, transf, forma, dtype):
    """Rasteriza só as geometrias que tocam o bloco (valor 1 se valores for None)."""
    idx = geo.sindex.query(shapely.box(*limites))
    if len(idx) == 0:
        return np.zeros(forma, dtype=dtype)
    vals = np.ones(len(idx)) if valores is None else np.asarray(valores)[idx]
    return rasterize(zip(geo.values[idx], vals.tolist()), out_shape=forma, transform=transf,
                     fill=0, dtype=dtype)


def areas_por_ottobacia(cfg: dict, progresso: bool = True) -> pd.DataFrame:
    u, r = cfg["uso_solo"], cfg["restricoes"]
    iasr = r["iasr"]
    otto = ottobacias()
    pr = gpd.GeoSeries([gpd.read_file(LIMITE_PR).to_crs(4326).union_all()], crs=4326)
    excl = exclusoes(cfg)
    apt = aptidao()
    sol = solos(cfg)
    n_otto = len(otto)
    ids = np.arange(1, n_otto + 1, dtype="int32")
    nomes = ("a_agri", "a_past", "ai", "agri_total", "past_total", "area_pr", "ha_awc", "awc_ha",
             "a_cana", "a_soja_2s", "a_soja_1s", "a_temp_2s", "a_temp_1s", "a_outras", "a_agri_g12",
             "a_mos_lav", "a_mos_past", "a_past_v1", "a_past_v2", "a_past_v3")
    acum = {k: np.zeros(n_otto + 1) for k in nomes}

    srcs = {k: rasterio.open(dados.caminho(k))
            for k in ("cobertura", "irrigacao", "altitude", "declividade", "segunda_safra", "vigor")}
    base = srcs["cobertura"]
    res, x0, y0 = base.transform.a, base.transform.c, base.transform.f
    classes_agri = np.array(u["classes_agricultura"])
    classes_past = np.array(u["classes_pastagem"])
    grupos = np.arange(7)
    apt_lav = np.isin(grupos, iasr["classes_aptas_lavoura"]) if iasr.get("usar") else np.ones(7, bool)
    apt_pas = np.isin(grupos, iasr["classes_aptas_pastagem"]) if iasr.get("usar") else np.ones(7, bool)
    apt_g12 = np.isin(grupos, [1, 2])
    mosaico = u.get("classe_mosaico", 21)
    alt_max = r["altitude_max_m"]
    decl_max = r["declividade_max_graus"] * 10            # raster em décimos de grau

    janelas = [Window(c, l, min(BLOCO, base.width - c), min(BLOCO, base.height - l))
               for l in range(0, base.height, BLOCO) for c in range(0, base.width, BLOCO)]
    for k, win in enumerate(janelas):
        c0, l0, w, h = int(win.col_off), int(win.row_off), int(win.width), int(win.height)
        tx, ty = x0 + c0 * res, y0 - l0 * res
        transf = Affine(res, 0, tx, 0, -res, ty)
        limites = (tx, ty - h * res, tx + w * res, ty)
        forma = (h, w)
        oid = _queimar(otto.geometry, ids, limites, transf, forma, "int32")
        oid *= _queimar(pr, None, limites, transf, forma, "uint8").astype("int32")   # só dentro do PR
        if oid.any():
            cob = srcs["cobertura"].read(1, window=win)
            irr = srcs["irrigacao"].read(1, window=win) > 0
            s2 = srcs["segunda_safra"].read(1, window=win)
            s2 = (s2 > 1)                                  # 0 sem dado, 1 só primeira safra, >1 classe da 2ª safra
            vig = srcs["vigor"].read(1, window=win)
            alt = srcs["altitude"].read(1, window=win)
            dec = srcs["declividade"].read(1, window=win)
            fora = _queimar(excl, None, limites, transf, forma, "uint8").astype(bool)
            grp = _queimar(apt.geometry, apt["grupo"].to_numpy(), limites, transf, forma, "uint8")
            awc = _queimar(sol.geometry, sol["awc_mil"].to_numpy(), limites, transf, forma, "uint16")

            ha = np.broadcast_to(_area_linha_ha(ty, res, h)[:, None], forma)
            fis = (alt != -32768) & (alt <= alt_max) & (dec != 65535) & (dec <= decl_max) & ~fora
            agri = np.isin(cob, classes_agri)
            past = np.isin(cob, classes_past)
            a_ok = agri & fis & apt_lav[grp] & ~irr
            p_ok = past & fis & apt_pas[grp]
            mos = (cob == mosaico) & fis & ~irr
            pesos = {
                "a_agri": ha * a_ok,
                "a_cana": ha * (a_ok & (cob == 20)),
                "a_soja_2s": ha * (a_ok & (cob == 39) & s2),
                "a_soja_1s": ha * (a_ok & (cob == 39) & ~s2),
                "a_temp_2s": ha * (a_ok & (cob == 41) & s2),
                "a_temp_1s": ha * (a_ok & (cob == 41) & ~s2),
                "a_outras": ha * (a_ok & ~np.isin(cob, [20, 39, 41])),
                "a_agri_g12": ha * (a_ok & apt_g12[grp]),
                "a_mos_lav": ha * (mos & apt_lav[grp]),
                "a_mos_past": ha * (mos & apt_pas[grp]),
                "a_past_v1": ha * (p_ok & (vig == 1)),
                "a_past_v2": ha * (p_ok & (vig == 2)),
                "a_past_v3": ha * (p_ok & (vig == 3)),
                "a_past": ha * p_ok,
                "ai": ha * irr,
                "agri_total": ha * agri,
                "past_total": ha * past,
                "area_pr": ha,
                "ha_awc": ha * (awc > 0),
                "awc_ha": ha * awc / 1000.0,
            }
            o = oid.ravel()
            for nome, p in pesos.items():
                acum[nome] += np.bincount(o, weights=p.ravel(), minlength=n_otto + 1)
        if progresso and (k + 1) % 10 == 0:
            print(f"  bloco {k + 1}/{len(janelas)}", flush=True)
    for s in srcs.values():
        s.close()

    out = pd.DataFrame({nome: v[1:] for nome, v in acum.items()})
    out.insert(0, "cotrecho", otto["cotrecho"].to_numpy())
    out["awc_media"] = out["awc_ha"] / out["ha_awc"].where(out["ha_awc"] > 0)
    out["ano_mapbiomas"] = int(Path(dados.ARQUIVOS["cobertura"]).stem[-4:])
    return out.drop(columns=["awc_ha", "ha_awc"])
