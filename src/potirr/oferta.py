"""Oferta hídrica por ottobacia nos cenários C1 a C5 e nas fases do ENSO.

A ANA fornece só a Q95 anual por trecho (balanço hídrico 2020). As demais vazões de referência são
obtidas multiplicando essa Q95 por razões calculadas nas estações fluviométricas do CAMELS-BR
(scripts/preparar_vazoes_camels.py) e regionalizadas por inverso do quadrado da distância
(5 estações mais próximas do centróide da ottobacia, média dos logaritmos das razões):
  r_q710  = Q7,10 / Q95            (C3)
  r_qwet  = Q média de out a mar / Q95   (C4, volume de cheia para reservação)
  r_m01..12 = Q95 do mês / Q95     (C5, Q95 mensal)
  r_el_nino, r_la_nina, r_neutra = Q95 da fase / Q95   (oferta por fase do ENSO)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAZOES = (["r_q710", "r_qwet", "r_qmlt"] + [f"r_m{m:02d}" for m in range(1, 13)]
          + ["r_el_nino", "r_la_nina", "r_neutra"])


def _xy_km(lat, lon, lat0: float):
    return (np.asarray(lon) * 111.32 * np.cos(np.radians(lat0)), np.asarray(lat) * 110.57)


def regionalizar(est: pd.DataFrame, lat, lon, k: int = 5, potencia: float = 2.0) -> pd.DataFrame:
    """Razões de vazão em cada ponto (lat, lon) por IDW das k estações mais próximas."""
    from scipy.spatial import cKDTree

    lat0 = float(np.mean(est["lat"]))
    xe, ye = _xy_km(est["lat"], est["lon"], lat0)
    xp, yp = _xy_km(lat, lon, lat0)
    d, i = cKDTree(np.c_[xe, ye]).query(np.c_[xp, yp], k=k)
    w = 1.0 / np.maximum(d, 1.0) ** potencia
    w /= w.sum(axis=1, keepdims=True)
    out = {}
    for c in RAZOES:
        v = np.log(np.clip(est[c].to_numpy(float), 1e-3, None))
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        out[c] = np.exp((w * v[i]).sum(axis=1))
    out["dist_estacao_km"] = d[:, 0]
    return pd.DataFrame(out)


def disponibilidade(q95: np.ndarray, r: pd.DataFrame, cenario: str, fracao: float = 0.5,
                    f_reserv: float = 0.1) -> np.ndarray:
    """Disp_t (m3/s) por ottobacia. Retorna (n,) ou (n, 12) no cenário mensal.

    fracao: escalar ou vetor por ottobacia (Modelo.fracao: 0,5 nos trechos estaduais, 1,0 nos federais).
    C1: Q95. C2: fracao x Q95 (0,5 = critério do PR). C3: Q7,10 = r_q710 x Q95.
    C4: C2 mais a reservação de uma fração f_reserv do excedente do período úmido
        (Qwet - Q95, 6 meses), liberada ao longo do ano: + f x (Qwet - Q95) x 6/12.
    C5: fracao x Q95 mensal (12 colunas).
    Fases do ENSO: 'enso_<fase>' = fracao x Q95 x r_<fase>.
    """
    q95 = np.asarray(q95, float)
    fracao = np.asarray(fracao, float)   # escalar ou uma fração por ottobacia
    if cenario == "C1":
        return q95.copy()
    if cenario == "C2":
        return fracao * q95
    if cenario == "C3":
        return q95 * r["r_q710"].to_numpy()
    if cenario == "C4":
        excedente = np.clip(r["r_qwet"].to_numpy() - 1.0, 0, None) * q95
        return fracao * q95 + f_reserv * excedente * 6 / 12
    if cenario == "C5":
        return (fracao * q95)[:, None] * r[[f"r_m{m:02d}" for m in range(1, 13)]].to_numpy()
    if cenario.startswith("enso_"):
        return fracao * q95 * r["r_" + cenario.removeprefix("enso_")].to_numpy()
    raise ValueError(cenario)
