"""Clima por ottobacia via brdwgd: uma consulta por célula de 0,1 grau (não por ottobacia)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def celula(lat, lon, passo: float = 0.1):
    """Centro da célula BR-DWGD que contém o ponto."""
    return (np.floor(np.asarray(lat) / passo) * passo + passo / 2,
            np.floor(np.asarray(lon) / passo) * passo + passo / 2)


def series_por_celula(centroides: pd.DataFrame, inicio: str, fim: str) -> dict:
    """centroides: colunas lat, lon. Retorna {(lat_c, lon_c): DataFrame decendial pr, ET}."""
    import brdwgd as bd

    latc, lonc = celula(centroides["lat"], centroides["lon"])
    out = {}
    for la, lo in sorted(set(zip(np.round(latc, 2), np.round(lonc, 2)))):
        out[(la, lo)] = bd.ponto(la, lo, inicio, fim, ["pr", "ET"], escala="decendial")
    return out
