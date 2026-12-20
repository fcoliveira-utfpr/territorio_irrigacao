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


def balanco_lote(p: np.ndarray, etc: np.ndarray, cad) -> np.ndarray:
    """ETr (Thornthwaite e Mather) para várias séries de uma vez, partindo de ARM = CAD.

    p, etc: (..., n) com o tempo no último eixo; cad: escalar ou array que faz broadcast com p[..., 0].
    """
    p, etc, cad = np.broadcast_arrays(np.asarray(p, float), np.asarray(etc, float),
                                      np.asarray(cad, float)[..., None])
    cad = np.maximum(cad[..., 0], 1.0)
    arm = cad.copy()
    neg = np.zeros_like(cad)
    etr = np.empty_like(etc)
    for i in range(p.shape[-1]):
        d = p[..., i] - etc[..., i]
        seco = d < 0
        neg_s = neg + d
        novo = np.where(seco, cad * np.exp(np.where(seco, neg_s, 0.0) / cad),
                        np.minimum(cad, arm + d))
        with np.errstate(divide="ignore"):
            neg = np.where(seco, neg_s, np.where(novo < cad, cad * np.log(novo / cad), 0.0))
        etr[..., i] = np.where(seco, p[..., i] + (arm - novo), etc[..., i])
        arm = novo
    return np.minimum(etr, etc)


def balanco_ciclo(p: np.ndarray, etc: np.ndarray, cad: float) -> np.ndarray:
    """ETr por decêndio (Thornthwaite e Mather), partindo de ARM = CAD."""
    return balanco_lote(p, etc, cad)


def janela_padrao(cult: dict) -> list[int]:
    d_ini, d_fim = cult["semeadura_dec"]
    return list(range(d_ini, d_fim + 1)) if d_ini <= d_fim else [*range(d_ini, 37), *range(1, d_fim + 1)]


def etc_projeto_lote(dec: pd.DataFrame, cult: dict, cads, isna_lim: float,
                     janela: list[int] | None = None) -> pd.DataFrame:
    """Mesmo procedimento de etc_projeto_cultura, vetorizado para vários valores de CAD.

    Retorna DataFrame indexado pela CAD com etc_proj_mm_dia, isna_min e n_criticos.
    """
    datas = pd.DatetimeIndex(dec.index)
    ndias = dias_no_decendio(datas)
    ndec_ano = decendio_do_ano(datas)
    p_all = dec["pr"].to_numpy(float)
    eto_all = dec["ET"].to_numpy(float)
    cads = np.unique(np.asarray(cads, float))
    n = max(1, round(cult["ciclo_dias"] / 10))
    kc = curva_kc(n, cult["kc"], cult["fases_frac"])
    janela = list(janela) if janela else janela_padrao(cult)

    isna_med, etc_dia = [], []
    for s in janela:
        i0 = np.flatnonzero(ndec_ano == s)
        i0 = i0[i0 + n <= len(p_all)]
        if i0.size == 0:
            continue
        idx = i0[:, None] + np.arange(n)                   # (anos, n)
        etc = kc * eto_all[idx]
        etr = balanco_lote(p_all[idx][None], etc[None], cads[:, None])   # (K, anos, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            isna = np.where(etc[None] > 0, etr / etc[None], 1.0)
        isna_med.append(np.median(isna, axis=1))            # (K, n)
        etc_dia.append((etc / ndias[idx]).mean(axis=0))      # (n,)
    if not isna_med:
        raise ValueError("série curta para o ciclo")
    im = np.stack(isna_med, axis=1)                          # (K, S, n)
    ed = np.broadcast_to(np.stack(etc_dia)[None], im.shape)
    crit = im < isna_lim
    sem_crit = ~crit.any(axis=(1, 2))
    if sem_crit.any():                                       # nenhum crítico: o de menor ISNA
        flat = im.reshape(len(cads), -1)
        m = np.zeros_like(flat, dtype=bool)
        m[np.arange(len(cads)), flat.argmin(axis=1)] = True
        crit = np.where(sem_crit[:, None, None], m.reshape(im.shape), crit)
    etc_proj = np.where(crit, ed, -np.inf).max(axis=(1, 2))
    return pd.DataFrame({"etc_proj_mm_dia": etc_proj, "isna_min": im.min(axis=(1, 2)),
                         "n_criticos": crit.sum(axis=(1, 2))}, index=pd.Index(cads, name="cad_mm"))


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
        janela = janela_padrao(cult)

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
