"""Índices de vazão das estações fluviométricas do CAMELS-BR v1.2 no PR e entorno (para o Release).

Fonte: Chagas et al. (2020), CAMELS-BR, Zenodo 10.5281/zenodo.15025488 (v1.2, séries até 02/2025,
obtidas do HidroWeb/ANA). Usados os arquivos 02_CAMELS_BR_streamflow_all_catchments e
13_CAMELS_BR_gauge_location.

Seleção das estações:
  - a até 30 km do limite do PR;
  - área de drenagem entre 50 e 20.000 km2 (exclui as calhas reguladas do Paraná, Paranapanema
    e baixo Iguaçu);
  - 1961 a 2024, sem dias com qual_flag 3 (duvidoso); ano válido com >= 330 dias;
    pelo menos 15 anos válidos.

Índices por estação (razões sobre a Q95 da própria série, para regionalizar sobre a Q95 da ANA):
  q95, qmlt, q710 (mínima anual de 7 dias, Weibull de 2 parâmetros, tempo de retorno 10 anos);
  r_q710 = q710/q95; r_qmlt = qmlt/q95;
  r_m01..r_m12 = Q95 dos dias do mês / q95 (Q95 mensal);
  r_el_nino, r_la_nina, r_neutra = Q95 dos dias de cada fase do ENSO (ONI, NOAA) / q95;
  qwet = vazão média de outubro a março (período úmido), r_qwet = qwet/q95.

Uso: python scripts/preparar_vazoes_camels.py PASTA_CAMELS SAIDA.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import enso  # noqa: E402

LIMITE_PR = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/41"
             "?formato=application/vnd.geo%2Bjson&qualidade=intermediaria")


def q710(q: pd.Series) -> float:
    m7 = q.rolling(7, min_periods=7).mean()
    anual = m7.groupby(m7.index.year).min().dropna()
    anual = anual[anual > 0]
    if len(anual) < 10:
        return np.nan
    try:
        c, _, esc = stats.weibull_min.fit(anual.to_numpy(), floc=0)
        return float(stats.weibull_min.ppf(0.1, c, 0, esc))
    except Exception:          # noqa: BLE001
        return float(anual.quantile(0.1))


def indices(q: pd.Series, fase: np.ndarray) -> dict:
    q95 = float(q.quantile(0.05))
    out = {"q95": q95, "qmlt": float(q.mean()), "q710": q710(q),
           "qwet": float(q[q.index.month.isin([10, 11, 12, 1, 2, 3])].mean())}
    for m in range(1, 13):
        out[f"q95_m{m:02d}"] = float(q[q.index.month == m].quantile(0.05))
    for f in ("el_nino", "la_nina", "neutra"):
        sel = q[fase == f]
        out[f"q95_{f}"] = float(sel.quantile(0.05)) if len(sel) > 365 else np.nan
    return out


def main():
    pasta, saida = Path(sys.argv[1]), Path(sys.argv[2])
    loc = gpd.read_file(next(pasta.rglob("location_gauges_streamflow.gpkg")))
    pr = gpd.read_file(LIMITE_PR).to_crs(5880).buffer(30_000).to_crs(loc.crs).union_all()
    est = loc[loc.within(pr) & loc["area_ana"].between(50, 20_000)].copy()
    est["gauge_id"] = est["gauge_id"].astype("int64")
    print(f"estações candidatas: {len(est)}")
    fases = enso.fases()

    linhas = []
    for _, e in est.iterrows():
        arq = next(pasta.rglob(f"{e.gauge_id:08d}_streamflow.txt"), None)
        if arq is None:
            continue
        d = pd.read_csv(arq, sep=r"\s+")
        d.index = pd.to_datetime(d[["year", "month", "day"]])
        d = d.loc["1961":"2024"]
        q = d["streamflow_m3s"].where(d["qual_flag"] != 3)
        dias = q.groupby(q.index.year).count()
        anos = dias[dias >= 330].index
        if len(anos) < 15:
            continue
        q = q[q.index.year.isin(anos)].dropna()
        if q.quantile(0.05) <= 0:
            continue
        r = {"gauge_id": e.gauge_id, "nome": e.gauge_name, "lat": e.gauge_lat, "lon": e.gauge_lon,
             "area_km2": e.area_ana, "anos": len(anos), "ano_ini": int(anos.min()), "ano_fim": int(anos.max())}
        r.update(indices(q, enso.fase_diaria(q.index, fases)))
        linhas.append(r)
    t = pd.DataFrame(linhas)
    for c in ["q710", "qmlt", "qwet", *[f"q95_m{m:02d}" for m in range(1, 13)],
              "q95_el_nino", "q95_la_nina", "q95_neutra"]:
        t["r_" + c.removeprefix("q95_")] = t[c] / t["q95"]
    t.to_csv(saida, index=False, float_format="%.6g")
    print(f"estações usadas: {len(t)}; anos (mediana) {t.anos.median():.0f}")
    print(t[["r_q710", "r_qmlt", "r_qwet", "r_el_nino", "r_la_nina", "r_neutra"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
