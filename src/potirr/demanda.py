"""Eixo 2: balanço hídrico climatológico decendial, ISNA e vazão unitária de projeto (qu).

Procedimento (Cap. 7, Figura 7, com parâmetros não publicados assumidos no config.yaml):
  - ETc = Kc * ETo por decêndio do ciclo, para cada data de semeadura da janela ZARC e cada ano;
  - balanço hídrico de Thornthwaite e Mather (1955) com CAD, solo na capacidade de campo na semeadura;
  - ISNA = ETr / ETc por decêndio;
  - período crítico = decêndios (por semeadura e posição no ciclo) com ISNA mediano entre anos abaixo
    do limiar (se nenhum, o de menor ISNA);
  - ETc de projeto = maior ETc média (mm/dia) no período crítico;
  - qu = ETc * 10 / (Ea * T * 3600)   [m3 s-1 ha-1]                                  (eq. 1 do plano)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def decendio_do_ano(datas: pd.DatetimeIndex) -> np.ndarray:
    """1 a 36 a partir da data de início do decêndio."""
    return (datas.month.to_numpy() - 1) * 3 + np.minimum((datas.day.to_numpy() - 1) // 10, 2) + 1


def dias_no_decendio(datas: pd.DatetimeIndex) -> np.ndarray:
    dia = datas.day.to_numpy()
    fim_mes = datas.days_in_month.to_numpy()
    return np.where(dia < 21, 10, fim_mes - 20)


def curva_kc(n_dec: int, kc, fases) -> np.ndarray:
    """Kc por decêndio do ciclo: inicial constante, subida até o pico, pico, queda até o final."""
    k0, k1, k2 = kc
    f1, f2, _ = fases
    xs = [0.0, f1, f1 + 0.4 * f2, f1 + f2, 1.0]
    ys = [k0, k0, k1, k1, k2]
    meio = (np.arange(n_dec) + 0.5) / n_dec
    return np.interp(meio, xs, ys)


def balanco_ciclo(p: np.ndarray, etc: np.ndarray, cad: float) -> np.ndarray:
    """ETr por decêndio (Thornthwaite e Mather), partindo de ARM = CAD."""
    arm, neg = cad, 0.0
    etr = np.empty_like(etc)
    for i in range(len(p)):
        d = p[i] - etc[i]
        if d < 0:
            neg += d
            novo = cad * np.exp(neg / cad)
        else:
            novo = min(cad, arm + d)
            neg = cad * np.log(novo / cad) if novo < cad else 0.0
        etr[i] = etc[i] if d >= 0 else p[i] + (arm - novo)
        arm = novo
    return np.minimum(etr, etc)


def etc_projeto_cultura(dec: pd.DataFrame, cult: dict, cad: float, isna_lim: float,
                        janela: list[int] | None = None) -> dict:
    """dec: DataFrame decendial (índice = início do decêndio) com colunas pr e ET (somas, mm)."""
    datas = pd.DatetimeIndex(dec.index)
    ndias = dias_no_decendio(datas)
    ndec_ano = decendio_do_ano(datas)
    p_all = dec["pr"].to_numpy(float)
    eto_all = dec["ET"].to_numpy(float)
    n = max(1, round(cult["ciclo_dias"] / 10))
    kc = curva_kc(n, cult["kc"], cult["fases_frac"])
    if not janela:   # janela do município (ZARC); senão a janela padrão do config
        d_ini, d_fim = cult["semeadura_dec"]
        janela = range(d_ini, d_fim + 1) if d_ini <= d_fim else [*range(d_ini, 37), *range(1, d_fim + 1)]

    isna_reg, etc_reg = [], []          # (decêndio do ano, valor)
    for s in janela:
        for i0 in np.flatnonzero(ndec_ano == s):
            if i0 + n > len(p_all):
                continue
            sl = slice(i0, i0 + n)
            etc = kc * eto_all[sl]
            etr = balanco_ciclo(p_all[sl], etc, cad)
            with np.errstate(divide="ignore", invalid="ignore"):
                isna = np.where(etc > 0, etr / etc, 1.0)
            isna_reg.append(pd.DataFrame({"sem": s, "pos": np.arange(n), "dec": ndec_ano[sl],
                                          "isna": isna, "etc_dia": etc / ndias[sl]}))
    if not isna_reg:
        raise ValueError("série curta para o ciclo")
    reg = pd.concat(isna_reg)
    # climatologia por data de semeadura e posição no ciclo (não mistura fases de semeaduras diferentes)
    clim = reg.groupby(["sem", "pos"]).agg(isna_med=("isna", "median"), etc_dia=("etc_dia", "mean"),
                                           dec=("dec", "first"))
    criticos = clim[clim["isna_med"] < isna_lim]
    if criticos.empty:
        criticos = clim.nsmallest(1, "isna_med")
    return {
        "etc_proj_mm_dia": float(criticos["etc_dia"].max()),
        "dec_criticos": sorted(set(criticos["dec"].tolist())),
        "isna_min": float(clim["isna_med"].min()),
    }


def cad_mm(awc, profundidade_raiz_cm: float, unidade: str = "m3/m3"):
    """CAD (mm) = AWC x profundidade efetiva de raiz."""
    fator = {"mm/cm": profundidade_raiz_cm, "mm/m": profundidade_raiz_cm / 100.0,
             "m3/m3": profundidade_raiz_cm * 10.0}[unidade]
    return np.asarray(awc, dtype=float) * fator


def vazao_unitaria(etc_mm_dia, ea: float, horas: float):
    """qu em m3 s-1 ha-1 (multiplicar por 1000 para L s-1 ha-1)."""
    return np.asarray(etc_mm_dia) * 10.0 / (ea * horas * 3600.0)


def qu_media(qu_culturas: pd.DataFrame, pesos: pd.DataFrame | None = None) -> pd.Series:
    """Vazão unitária média por unidade espacial.

    qu_culturas: linhas = unidade, colunas = culturas. pesos: mesma forma (área PAM), ou None
    para média simples.
    """
    if pesos is None:
        return qu_culturas.mean(axis=1)
    w = pesos.reindex_like(qu_culturas).fillna(0.0)
    soma = w.sum(axis=1)
    media = (qu_culturas * w).sum(axis=1) / soma
    return media.where(soma > 0, qu_culturas.mean(axis=1))
