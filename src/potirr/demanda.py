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
    """Kc por decêndio do ciclo (FAO-56): inicial constante, subida linear no desenvolvimento,
    pico na fase intermediária e queda linear na final.

    fases: frações do ciclo (inicial, desenvolvimento, intermediária, final). Com três frações
    (formato antigo), o desenvolvimento ocupa 40% da segunda.
    """
    k0, k1, k2 = kc
    if len(fases) == 4:
        f1, f2, f3, _ = fases
        xs = [0.0, f1, f1 + f2, f1 + f2 + f3, 1.0]
    else:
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


FASES_ENSO = ("el_nino", "neutra", "la_nina")


def etc_projeto_dist(dec: pd.DataFrame, cult: dict, cads, limiares, janela: list[int] | None = None,
                     fase_mes: pd.Series | None = None, percentis=(50, 80, 90)) -> dict:
    """ETc de projeto (mm/dia) determinística e probabilística, numa passada só.

    Para cada data de semeadura s da janela e cada ano y, ETc diária média por decêndio do ciclo
    E[s, y, pos]. O período crítico (s, pos) é o de ISNA mediano entre anos abaixo do limiar
    (se nenhum, o de menor ISNA), como no Cap. 7. A partir dele:
      media    maior ETc média entre anos no período crítico (replicação do Cap. 7);
      p<q>     percentil q, entre anos, da maior ETc do ano no período crítico (demanda probabilística);
      enso     média e P80 da maior ETc do ano em cada fase do ENSO (fase do ciclo semeado no meio da janela);
      mensal   o mesmo que media e p80, mas só com os decêndios críticos de cada mês do ano (12 valores).

    cads: CADs (mm) a avaliar (eixo K); limiares: limiares de ISNA (eixo L).
    Retorna dict de arrays: media (K, L), p (K, L, Q), enso_media/enso_p80 (K, L, 3),
    mensal_media/mensal_p80 (K, L, 12); e "cads", "limiares".
    """
    datas = pd.DatetimeIndex(dec.index)
    ndias = dias_no_decendio(datas)
    ndec_ano = decendio_do_ano(datas)
    anos_dec = datas.year.to_numpy()
    p_all = dec["pr"].to_numpy(float)
    eto_all = dec["ET"].to_numpy(float)
    cads = np.asarray(cads, float)
    lim = np.asarray(limiares, float)
    n = max(1, round(cult["ciclo_dias"] / 10))
    kc = curva_kc(n, cult["kc"], cult["fases_frac"])
    janela = list(janela) if janela else janela_padrao(cult)
    anos = np.unique(anos_dec)
    ia = {a: i for i, a in enumerate(anos)}
    S, Y, K = len(janela), len(anos), len(cads)

    E = np.full((S, Y, n), np.nan)
    im = np.full((K, S, n), np.inf)
    mes = np.zeros((S, n), int)
    for j, s in enumerate(janela):
        mes[j] = ((s - 1 + np.arange(n)) % 36) // 3 + 1
        i0 = np.flatnonzero(ndec_ano == s)
        i0 = i0[i0 + n <= len(p_all)]
        if i0.size == 0:
            continue
        idx = i0[:, None] + np.arange(n)
        etc = kc * eto_all[idx]
        etr = balanco_lote(p_all[idx][None], etc[None], cads[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            isna = np.where(etc[None] > 0, etr / etc[None], 1.0)
        im[:, j] = np.median(isna, axis=1)
        E[j, [ia[a] for a in anos_dec[i0]]] = etc / ndias[idx]
    if not np.isfinite(im).any():
        raise ValueError("série curta para o ciclo")

    crit = im[:, None] < lim[None, :, None, None]                 # (K, L, S, n)
    flat = im.reshape(K, -1)
    menor = np.zeros_like(flat, dtype=bool)
    menor[np.arange(K), flat.argmin(axis=1)] = True
    menor = menor.reshape(K, 1, S, n)
    sem = ~crit.any(axis=(2, 3), keepdims=True)
    crit = np.where(sem, menor, crit)

    with np.errstate(all="ignore"):
        Em = np.nanmean(E, axis=1)                                 # (S, n)
        media = np.where(crit, Em, -np.inf).max(axis=(2, 3))
        # (K, L, Y): maior ETc do ano no período crítico
        D = np.where(crit[:, :, :, None, :], E[None, None], np.nan)
        Dy = np.nanmax(D, axis=(2, 4))
        p = np.stack([np.nanpercentile(Dy, q, axis=-1) for q in percentis], axis=-1)

        # fase do ENSO do ciclo semeado no decêndio central da janela, por ano
        if fase_mes is None:
            from .enso import fases as _f
            fase_mes = _f()
        s_c = janela[len(janela) // 2]
        m_ini = (s_c - 1) // 3 + 1
        n_meses = max(1, round(cult["ciclo_dias"] / 30))
        fase_ano = np.array([_fase_ciclo(a, m_ini, n_meses, fase_mes) for a in anos])
        enso_media = np.full((K, len(lim), 3), np.nan)
        enso_p80 = np.full((K, len(lim), 3), np.nan)
        for i, f in enumerate(FASES_ENSO):
            sel = fase_ano == f
            if sel.sum() >= 3:
                enso_media[..., i] = np.nanmean(Dy[..., sel], axis=-1)
                enso_p80[..., i] = np.nanpercentile(Dy[..., sel], 80, axis=-1)

        mensal_media = np.zeros((K, len(lim), 12))
        mensal_p80 = np.zeros((K, len(lim), 12))
        for m in range(1, 13):
            cm = crit & (mes == m)[None, None]
            if not cm.any():
                continue
            mensal_media[..., m - 1] = np.maximum(np.where(cm, Em, -np.inf).max(axis=(2, 3)), 0)
            Dm = np.nanmax(np.where(cm[:, :, :, None, :], E[None, None], np.nan), axis=(2, 4))
            mensal_p80[..., m - 1] = np.nan_to_num(np.nanpercentile(Dm, 80, axis=-1), nan=0.0)
    return {"media": media, "p": p, "percentis": np.asarray(percentis), "enso_media": enso_media,
            "enso_p80": enso_p80, "mensal_media": mensal_media, "mensal_p80": mensal_p80,
            "cads": cads, "limiares": lim, "n_anos_fase": np.array([(fase_ano == f).sum() for f in FASES_ENSO])}


def _fase_ciclo(ano: int, mes_ini: int, n_meses: int, fase_mes: pd.Series) -> str:
    meses = pd.date_range(pd.Timestamp(int(ano), int(mes_ini), 1), periods=n_meses, freq="MS")
    v = fase_mes.reindex(meses).dropna()
    if v.empty:
        return "neutra"
    c = v.value_counts()
    return str(c.index[0]) if c.iloc[0] > len(v) / 2 else "neutra"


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
