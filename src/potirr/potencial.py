"""Eixo 3 e cálculo da área adicional irrigável (Cap. 7, eq. 1 a 4).

Sequência do capítulo:
  1. NC dos usos consuntivos (2030, irrigação atual) acumulados na rede sobre a disponibilidade.
  2. Disponibilidade remanescente: Disp_r = Disp_t (100 - NC) / 100            (eq. 2)
  3. Intensificação: demanda A_agri * qu acumulada sobre Disp_r -> NC -> Ax    (eq. 3 e 4)
  4. Expansão: mesma lógica sobre pastagem com a água que sobra após a intensificação.

Disp_t é a vazão de referência do cenário: fração * Q95 (ou Q7,10).
Limitação herdada do capítulo: a regra inversa (eq. 3) é aplicada trecho a trecho, e a mesma
água de montante pode ser contada em mais de uma ottobacia de jusante.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rede_bho import acumular, ordem_topologica


def nivel_comprometimento(demanda_acum: np.ndarray, disp: np.ndarray) -> np.ndarray:
    """NC (%) = 100 * demanda acumulada / disponibilidade. Disponibilidade nula -> NC infinito."""
    with np.errstate(divide="ignore", invalid="ignore"):
        nc = 100.0 * demanda_acum / disp
    nc = np.where(disp > 0, nc, np.where(demanda_acum > 0, np.inf, 0.0))
    return nc


def area_maxima(area: np.ndarray, nc: np.ndarray) -> np.ndarray:
    """Eq. 3 e 4: Ax = A * 100/NC se NC >= 100; Ax = A se NC < 100."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ax = np.where(nc >= 100.0, area * 100.0 / nc, area)
    return np.nan_to_num(ax, nan=0.0, posinf=0.0)


def calcular(
    df: pd.DataFrame,
    fracao: float = 1.0,
    col_disp: str = "q95",
    col_id: str = "cotrecho",
    col_jus: str = "nutrjus",
) -> pd.DataFrame:
    """Calcula AAII e AAIE para um cenário de oferta.

    Colunas exigidas em df (uma linha por ottobacia/trecho):
      q95 (m3/s, vazão no exutório do trecho), uct (m3/s, retirada local, eq. 1) ou
      dem_acm (m3/s, retirada acumulada da ANA),
      a_agri (ha, agricultura de sequeiro agricultável), a_past (ha, pastagem agricultável),
      qu (m3/s/ha, vazão unitária de projeto média).
    """
    ordem = ordem_topologica(df[col_id], df[col_jus])
    disp_t = fracao * df[col_disp].to_numpy(dtype=float)
    qu = df["qu"].to_numpy(dtype=float)

    # passo 1 e 2: usos consuntivos. Se houver dem_acm (ANA, já acumulada em toda a rede nacional,
    # inclusive fora do PR), usa ela; senão acumula uct dentro da rede fornecida.
    if "dem_acm" in df:
        dem_usos = df["dem_acm"].to_numpy(dtype=float)
    else:
        dem_usos = acumular(df[col_id], df[col_jus], df["uct"].to_numpy(), ordem)
    nc_usos = nivel_comprometimento(dem_usos, disp_t)
    disp_r = np.clip(disp_t * (100.0 - nc_usos) / 100.0, 0.0, None)
    disp_r = np.nan_to_num(disp_r, nan=0.0)

    # passo 3: intensificação
    a_agri = df["a_agri"].to_numpy(dtype=float)
    nc_int = nivel_comprometimento(acumular(df[col_id], df[col_jus], a_agri * qu, ordem), disp_r)
    aaii = area_maxima(a_agri, nc_int)

    # passo 4: expansão com a água restante
    disp_r2 = np.clip(disp_r - acumular(df[col_id], df[col_jus], aaii * qu, ordem), 0.0, None)
    a_past = df["a_past"].to_numpy(dtype=float)
    nc_exp = nivel_comprometimento(acumular(df[col_id], df[col_jus], a_past * qu, ordem), disp_r2)
    aaie = area_maxima(a_past, nc_exp)

    out = df[[col_id]].copy()
    out["cenario"] = f"{col_disp}_x{fracao:g}"
    out["disp_t"] = disp_t
    out["nc_usos"] = nc_usos
    out["disp_r"] = disp_r
    out["nc_int"] = nc_int
    out["aaii_ha"] = aaii
    out["nc_exp"] = nc_exp
    out["aaie_ha"] = aaie
    out["aai_total_ha"] = aaii + aaie
    return out


def cenarios(df: pd.DataFrame, fracoes, col_disp: str = "q95", **kw) -> pd.DataFrame:
    """Roda todas as frações de disponibilidade e empilha os resultados."""
    return pd.concat([calcular(df, f, col_disp, **kw) for f in fracoes], ignore_index=True)
