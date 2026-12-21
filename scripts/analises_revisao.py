"""Análises pedidas na revisão simulada (rodada 1): M1, M3 e M5.

M1  decomposição da diferença para o Cap. 7
    R0           replicação (5 culturas, ETc média, Q95 integral, regra trecho a trecho)
    R0_cap7cult  R0 com a qu média PAM das culturas do capítulo presentes nos dados (milho, feijão,
                 cana; o arroz não tem ETc calculada e ocupa área pequena no PR)
    R0_local     R0 sem acumular a nova demanda na rede: cada ottobacia compara só a própria
                 demanda com a disponibilidade remanescente do seu trecho
    R0_terra     R0 sem limite de água (área de terra apta: lavoura e pastagem)
    base de terra antes e depois das restrições do Eixo 1
M3  máximo de área por programação linear (SciPy HiGHS) contra a regra coerente e a do capítulo,
    em C1 (Q95) e C2 (0,5 Q95): intensificação primeiro, depois expansão (mesma ordem do modelo)
M5  potencial em ottobacias de trecho federal (dedominial da ANA) e de reservatório, e variantes de C2
    com outra fração da Q95 nos trechos federais (0,7 e 1,0)

Grava resultados/revisao_m1_m3_m5.csv.
Uso: python scripts/analises_revisao.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from scipy.optimize import linprog

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))
from potirr import dados, oferta  # noqa: E402
from potirr.modelo import Modelo  # noqa: E402
from rodar_cenarios import ler  # noqa: E402


def matriz_rede(m: Modelo) -> sparse.csc_matrix:
    """I - M, com M[j, i] = 1 se jus(i) = j."""
    jus = m._jus
    ok = ~np.isnan(jus)
    M = sparse.csc_matrix((np.ones(ok.sum()), (jus[ok].astype(int), np.flatnonzero(ok))), shape=(m.n, m.n))
    return (sparse.identity(m.n, format="csc") - M).tocsc()


def lp_max(IM, area, qu, cap):
    """max sum(area f) s.a. acumulado(area qu f) <= cap, 0 <= f <= 1.

    Variáveis [f, W]: (I - M) W - diag(area qu) f = 0, 0 <= W <= cap (W = retirada acumulada)."""
    n = len(area)
    c = np.r_[-area, np.zeros(n)]
    A = sparse.hstack([-sparse.diags(area * qu), IM]).tocsc()
    b = [(0, 1)] * n + [(0, max(x, 0.0)) for x in cap]
    r = linprog(c, A_eq=A, b_eq=np.zeros(n), bounds=b, method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    return np.clip(r.x[:n], 0, 1)


def alocar_lp(m: Modelo, IM, disp, a_int, qu_int, a_exp, qu_exp):
    disp_r = np.clip(disp - m.dem_usos, 0, None)
    fi = lp_max(IM, a_int, qu_int, disp_r)
    uso_i = m.acc(a_int * fi * qu_int)
    fe = lp_max(IM, a_exp, qu_exp, np.clip(disp_r - uso_i, 0, None))
    return a_int * fi, a_exp * fe


def alocar_local(m: Modelo, disp, a_int, qu_int, a_exp, qu_exp):
    """Sem acumulação da nova demanda: cada ottobacia usa até a disponibilidade do seu trecho."""
    disp_r = np.clip(disp - m.dem_usos, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        fi = np.nan_to_num(np.minimum(1, disp_r / (a_int * qu_int)), nan=0, posinf=1)
        r2 = np.clip(disp_r - a_int * fi * qu_int, 0, None)
        fe = np.nan_to_num(np.minimum(1, r2 / (a_exp * qu_exp)), nan=0, posinf=1)
    return a_int * fi, a_exp * fe


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    e1 = ler("eixo1", "eixo1_areas_ottobacia.csv")
    m = Modelo(cfg, e1, ler("eixo2_dist", "eixo2_demanda_ottobacia.parquet"))
    ea, h = cfg["demanda"]["ea"], cfg["demanda"]["horas_dia"]
    IM = matriz_rede(m)
    linhas = []

    def reg(bloco, nome, aaii, aaie, **extra):
        linhas.append(dict(bloco=bloco, cenario=nome, aaii_mha=aaii.sum() / 1e6, aaie_mha=aaie.sum() / 1e6,
                           total_mha=(aaii.sum() + aaie.sum()) / 1e6, **extra))
        print(f"{bloco:3s} {nome:22s} AAII {aaii.sum() / 1e6:6.3f}  AAIE {aaie.sum() / 1e6:6.3f}  "
              f"total {(aaii.sum() + aaie.sum()) / 1e6:6.3f} Mha", flush=True)

    # ---------------------------------------------------------------- M1
    qu5 = m.qu_culturas(m.etc("media"), ea, h)
    a_int, qu_int, a_exp, qu_exp = m.areas_e_qu(qu5, sucessao=False)
    disp = m.q95.copy()
    r = m.alocar(disp, a_int, qu_int, a_exp, qu_exp, rede="cap7")
    reg("M1", "R0", r["aaii"][:, 0], r["aaie"][:, 0], qu_ls_ha=1000 * np.average(qu_int, weights=a_int))
    w = m.w_all[:, [1, 3, 4]]
    s = w.sum(axis=1, keepdims=True)
    est = w.sum(axis=0) / w.sum()
    w = np.where(s > 0, w / np.where(s > 0, s, 1), est)
    qu_c7 = (w * qu5[:, [1, 3, 4]]).sum(axis=1)
    r = m.alocar(disp, a_int, qu_c7, a_exp, qu_c7, rede="cap7")
    reg("M1", "R0_cap7cult", r["aaii"][:, 0], r["aaie"][:, 0], qu_ls_ha=1000 * np.average(qu_c7, weights=a_int))
    ai, ae = alocar_local(m, disp, a_int, qu_int, a_exp, qu_exp)
    reg("M1", "R0_local", ai, ae)
    ai, ae = alocar_local(m, disp, a_int, qu_c7, a_exp, qu_c7)
    reg("M1", "R0_local_cap7cult", ai, ae)
    reg("M1", "R0_terra", a_int, a_exp)
    reg("M1", "terra_bruta", e1["agri_total"].to_numpy(), e1["past_total"].to_numpy())
    print(f"     sobra média de Q95 sem nova demanda: dem_acm/Q95 mediana "
          f"{np.nanmedian(np.where(m.q95 > 0, m.dem_usos / m.q95, np.nan)):.3f}")

    # ---------------------------------------------------------------- M3
    qu = m.qu_culturas(m.etc("p80"), ea, h)
    a_int, qu_int, a_exp, qu_exp = m.areas_e_qu(qu, sucessao=True)
    for nome, fr in (("C1", 1.0), ("C2", 0.5)):
        disp = fr * m.q95
        for regra in ("cap7", "consistente"):
            r = m.alocar(disp, a_int, qu_int, a_exp, qu_exp, rede=regra)
            ii, ie = r["aaii"][:, 0], r["aaie"][:, 0]
            uso = m.acc(ii * qu_int + ie * qu_exp)
            dr = np.clip(disp - m.dem_usos, 0, None)
            exc = 100 * np.mean(uso > dr * 1.0001 + 1e-9)
            reg("M3", f"{nome}_{regra}", ii, ie, otto_acima_disp_pct=exc)
        t = time.time()
        ii, ie = alocar_lp(m, IM, disp, a_int, qu_int, a_exp, qu_exp)
        uso = m.acc(ii * qu_int + ie * qu_exp)
        dr = np.clip(disp - m.dem_usos, 0, None)
        exc = 100 * np.mean(uso > dr * 1.0001 + 1e-6)
        reg("M3", f"{nome}_lp", ii, ie, otto_acima_disp_pct=exc, segundos=time.time() - t)

    # ---------------------------------------------------------------- M5
    bal = gpd.read_file(dados.caminho(cfg["oferta"]["arquivo_balanco"]), layer=cfg["oferta"]["camada_balanco"],
                        columns=["cotrecho", "dedominial", "nmres"], ignore_geometry=True)
    bal["cotrecho"] = pd.to_numeric(bal["cotrecho"]).astype("int64")
    bal = bal.drop_duplicates("cotrecho").set_index("cotrecho").reindex(m.df["cotrecho"])
    fed = (bal["dedominial"] == "Federal").to_numpy()
    res = bal["nmres"].fillna("").str.strip().ne("").to_numpy()
    print(f"     ottobacias de trecho federal: {fed.sum()} ({100 * fed.mean():.1f}%); de reservatório: {res.sum()}")
    regra = cfg["oferta"].get("regra_rede", "consistente")
    for af in (0.5, 0.7, 1.0):
        disp = np.where(fed, af, 0.5) * m.q95
        r = m.alocar(disp, a_int, qu_int, a_exp, qu_exp, rede=regra)
        ii, ie = r["aaii"][:, 0], r["aaie"][:, 0]
        tot = ii + ie
        reg("M5", f"C2_federal_{af:g}", ii, ie,
            pct_em_trecho_federal=100 * tot[fed].sum() / tot.sum(),
            pct_em_reservatorio=100 * tot[res].sum() / tot.sum(),
            area_terra_federal_pct=100 * (a_int + a_exp)[fed].sum() / (a_int + a_exp).sum())

    saida = RAIZ / "resultados"
    saida.mkdir(exist_ok=True)
    pd.DataFrame(linhas).to_csv(saida / "revisao_m1_m3_m5.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
