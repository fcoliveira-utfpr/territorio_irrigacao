import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from potirr import demanda, potencial, rede_bho  # noqa: E402


def rede_exemplo():
    # 1 e 2 são cabeceiras que drenam para 3; 3 drena para 4 (foz)
    return pd.DataFrame({
        "cotrecho": [1, 2, 3, 4],
        "nutrjus": [3, 3, 4, 0],
        "q95": [1.0, 1.0, 2.5, 3.0],
        "uct": [0.1, 0.0, 0.2, 0.0],
        "a_agri": [1000.0, 0.0, 2000.0, 500.0],
        "a_past": [0.0, 3000.0, 0.0, 0.0],
        "qu": [0.5e-3] * 4,
    })


def test_acumular():
    df = rede_exemplo()
    ac = rede_bho.acumular(df.cotrecho, df.nutrjus, df.uct.to_numpy())
    assert np.allclose(ac, [0.1, 0.0, 0.3, 0.3])


def test_ciclo_detectado():
    df = pd.DataFrame({"cotrecho": [1, 2], "nutrjus": [2, 1]})
    try:
        rede_bho.ordem_topologica(df.cotrecho, df.nutrjus)
    except ValueError:
        return
    raise AssertionError("ciclo não detectado")


def test_area_maxima_eq3_eq4():
    assert np.allclose(potencial.area_maxima(np.array([100.0, 100.0]), np.array([50.0, 200.0])), [100.0, 50.0])


def test_calcular_limites():
    r = potencial.calcular(rede_exemplo(), fracao=1.0)
    assert (r.aaii_ha <= rede_exemplo().a_agri + 1e-9).all()
    assert (r.aai_total_ha >= 0).all()
    r50 = potencial.calcular(rede_exemplo(), fracao=0.5)
    assert r50.aai_total_ha.sum() <= r.aai_total_ha.sum()


def test_qu_unidades():
    # 6 mm/dia, Ea 0,85, 21 h -> cerca de 0,93 L/s/ha
    assert abs(demanda.vazao_unitaria(6.0, 0.85, 21) * 1000 - 0.934) < 0.01


def test_balanco_sem_chuva():
    etr = demanda.balanco_ciclo(np.zeros(5), np.full(5, 30.0), 75.0)
    assert (etr <= 30).all() and etr[0] > etr[-1]


def test_etc_projeto_sintetico():
    idx = pd.date_range("2000-01-01", "2004-12-31", freq="D")
    d = pd.DataFrame({"pr": 2.0, "ET": 4.0}, index=idx)
    ini = d.index.to_period("M").to_timestamp() + pd.to_timedelta(np.minimum((d.index.day - 1) // 10, 2) * 10, "D")
    dec = d.groupby(ini).sum()
    cult = {"ciclo_dias": 120, "kc": [0.4, 1.15, 0.5], "fases_frac": [0.2, 0.5, 0.3], "semeadura_dec": [28, 30]}
    r = demanda.etc_projeto_cultura(dec, cult, 75.0, 0.55)
    # ETc de projeto fica entre a ETo e o pico Kc*ETo, dentro do período crítico
    assert 4.0 <= r["etc_proj_mm_dia"] <= 4.0 * 1.15 + 1e-9
    assert r["isna_min"] < 0.55


def test_dem_acm_ana_igual_acumulado():
    df = rede_exemplo()
    a = potencial.calcular(df)
    df2 = df.copy()
    df2["dem_acm"] = rede_bho.acumular(df.cotrecho, df.nutrjus, df.uct.to_numpy())
    b = potencial.calcular(df2.drop(columns="uct"))
    assert np.allclose(a.aai_total_ha, b.aai_total_ha)


def test_cad_m3m3():
    assert abs(demanda.cad_mm(0.12, 50) - 60.0) < 1e-9


def test_etc_projeto_lote_igual_ao_escalar():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1995-01-01", "2004-12-31", freq="D")
    d = pd.DataFrame({"pr": rng.gamma(0.5, 8.0, len(idx)), "ET": rng.uniform(2, 6, len(idx))}, index=idx)
    ini = d.index.to_period("M").to_timestamp() + pd.to_timedelta(np.minimum((d.index.day - 1) // 10, 2) * 10, "D")
    dec = d.groupby(ini).sum()
    cult = {"ciclo_dias": 120, "kc": [0.4, 1.15, 0.5], "fases_frac": [0.2, 0.5, 0.3], "semeadura_dec": [28, 33]}
    cads = [20.0, 45.0, 90.0]
    lote = demanda.etc_projeto_lote(dec, cult, cads, 0.8, janela=[30, 31, 34])
    for c in cads:
        r = demanda.etc_projeto_cultura(dec, cult, c, 0.8, janela=[30, 31, 34])
        assert abs(lote.loc[c, "etc_proj_mm_dia"] - r["etc_proj_mm_dia"]) < 1e-9
        assert abs(lote.loc[c, "isna_min"] - r["isna_min"]) < 1e-9


def _dec_aleatorio(seed=1, ini="1995-01-01", fim="2010-12-31"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(ini, fim, freq="D")
    d = pd.DataFrame({"pr": rng.gamma(0.5, 8.0, len(idx)), "ET": rng.uniform(2, 6, len(idx))}, index=idx)
    i0 = d.index.to_period("M").to_timestamp() + pd.to_timedelta(np.minimum((d.index.day - 1) // 10, 2) * 10, "D")
    return d.groupby(i0).sum()


def _fases_fixas(dec):
    meses = pd.date_range("1990-01-01", "2015-12-01", freq="MS")
    f = np.array(["neutra", "el_nino", "la_nina"])[meses.year % 3]
    return pd.Series(f, index=meses)


def test_curva_kc_quatro_fases():
    k = demanda.curva_kc(100, [0.3, 1.2, 0.4], [0.2, 0.3, 0.3, 0.2])
    assert abs(k[5] - 0.3) < 1e-9 and abs(k[65] - 1.2) < 1e-9 and k[-1] < 0.5


def test_etc_dist_media_igual_lote():
    dec = _dec_aleatorio()
    cult = {"ciclo_dias": 120, "kc": [0.4, 1.15, 0.5], "fases_frac": [0.15, 0.22, 0.45, 0.18], "semeadura_dec": [28, 33]}
    cads = np.array([20.0, 45.0, 90.0])
    r = demanda.etc_projeto_dist(dec, cult, cads, [0.6, 0.8], janela=[30, 31, 34], fase_mes=_fases_fixas(dec))
    lote = demanda.etc_projeto_lote(dec, cult, cads, 0.8, janela=[30, 31, 34])
    assert np.allclose(r["media"][:, 1], lote["etc_proj_mm_dia"].to_numpy())
    p = r["p"][:, 1]                       # P50 <= P80 <= P90
    assert np.all(np.diff(p, axis=1) >= -1e-9)
    assert r["mensal_media"].max() <= r["media"].max() + 1e-9


def test_acumulador_igual_ao_laco():
    df = rede_exemplo()
    v = np.array([1.0, 2.0, 3.0, 4.0])
    a = rede_bho.Acumulador(df.cotrecho, df.nutrjus)
    assert np.allclose(a(v), rede_bho.acumular(df.cotrecho, df.nutrjus, v))
    assert np.allclose(a(np.c_[v, 2 * v])[:, 1], 2 * a(v))


def test_fases_enso_persistencia():
    from potirr import enso
    s = pd.Series([0.6, 0.6, 0.6, 0.6, 0.0, 0.6, 0.6, 0.6, 0.6, 0.6, -0.6],
                  index=pd.date_range("2000-01-01", periods=11, freq="MS"))
    f = enso.fases(s)
    assert list(f[:4]) == ["neutra"] * 4          # só 4 meses: não é episódio
    assert list(f[5:10]) == ["el_nino"] * 5


def test_disponibilidade_cenarios():
    from potirr import oferta
    q95 = np.array([1.0, 2.0])
    r = pd.DataFrame({"r_q710": [0.5, 0.6], "r_qwet": [5.0, 1.0], "r_qmlt": [4.0, 1.0],
                      **{f"r_m{m:02d}": [1.0 + m / 10, 1.0] for m in range(1, 13)},
                      "r_el_nino": [1.2, 1.0], "r_la_nina": [0.9, 1.0], "r_neutra": [1.0, 1.0]})
    assert np.allclose(oferta.disponibilidade(q95, r, "C2"), [0.5, 1.0])
    assert np.allclose(oferta.disponibilidade(q95, r, "C3"), [0.5, 1.2])
    assert np.allclose(oferta.disponibilidade(q95, r, "C4", 0.5, 0.1), [0.5 + 0.1 * 4 * 0.5, 1.0])
    assert oferta.disponibilidade(q95, r, "C5").shape == (2, 12)
