"""Fases do ENSO pelo Oceanic Niño Index (ONI) da NOAA CPC.

ONI = média móvel de 3 meses da anomalia de TSM na região Niño 3.4 (ERSST v5, climatologia
de 30 anos centrada e atualizada a cada 5 anos). Critério operacional da NOAA: El Niño (La Niña)
quando o ONI fica >= +0,5 (<= -0,5) por pelo menos 5 estações sobrepostas consecutivas.
Cada mês recebe a fase da estação centrada nele (DJF -> janeiro, JFM -> fevereiro...).
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL_ONI = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
CACHE = Path(os.environ.get("POTIRR_CACHE", Path.home() / ".cache" / "potirr")) / "enso"
ESTACAO_MES = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
               "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def oni() -> pd.Series:
    """ONI mensal (índice = primeiro dia do mês central da estação)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "oni.ascii.txt"
    if not p.exists():
        urllib.request.urlretrieve(URL_ONI, p)
    t = pd.read_csv(p, sep=r"\s+")
    datas = pd.to_datetime({"year": t["YR"], "month": t["SEAS"].map(ESTACAO_MES), "day": 1})
    return pd.Series(t["ANOM"].to_numpy(float), index=datas, name="oni").sort_index()


def fases(serie: pd.Series | None = None, limiar: float = 0.5, persistencia: int = 5) -> pd.Series:
    """'el_nino', 'la_nina' ou 'neutra' por mês, com a regra de persistência da NOAA."""
    s = oni() if serie is None else serie
    out = pd.Series("neutra", index=s.index, name="fase")
    for nome, cond in (("el_nino", s >= limiar), ("la_nina", s <= -limiar)):
        grupo = (cond != cond.shift()).cumsum()
        tam = cond.groupby(grupo).transform("size")
        out[cond & (tam >= persistencia)] = nome
    return out


def fase_do_periodo(inicio: pd.Timestamp, n_meses: int, f: pd.Series) -> str:
    """Fase predominante (moda) nos meses de um período, por exemplo o ciclo de uma cultura."""
    meses = pd.date_range(pd.Timestamp(inicio).to_period("M").to_timestamp(), periods=n_meses, freq="MS")
    v = f.reindex(meses).dropna()
    if v.empty:
        return "neutra"
    c = v.value_counts()
    return str(c.index[0]) if c.iloc[0] > len(v) / 2 else ("neutra" if "neutra" in c.index else str(c.index[0]))


def fase_diaria(datas: pd.DatetimeIndex, f: pd.Series | None = None) -> np.ndarray:
    f = fases() if f is None else f
    m = pd.DatetimeIndex(datas).to_period("M").to_timestamp()
    return f.reindex(m).fillna("neutra").to_numpy()
