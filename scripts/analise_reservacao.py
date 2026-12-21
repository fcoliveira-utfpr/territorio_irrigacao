"""Tradução física do cenário C4 (reservação de uma fração do excedente do período úmido).

Na eq. 8, a vazão regularizada f x (Qwet - Q95) x 6/12 é somada à oferta de todos os trechos, inclusive
os federais (rio Paraná, Paranapanema, Iguaçu na divisa), onde ela equivale à operação dos reservatórios
das usinas. Este script separa os dois efeitos e expressa a reservação em volume:

  C2       50% da Q95 nos trechos estaduais, 100% nos federais (referência)
  C4       C2 mais a reservação em todos os trechos (como no artigo)
  C4-est   C2 mais a reservação só nos trechos estaduais fora de reservatórios de usinas
           (barramentos nas bacias do estado; braços de reservatório têm a Q95 do rio principal)

Volume reservado nos rios estaduais: f x (Qwet - Q95) x 182,6 d no último trecho estadual livre antes de um
trecho federal, de um reservatório ou da saída do estado (exutórios estaduais), que soma toda a água gerada nas bacias
estaduais. Lâmina equivalente: volume / área de drenagem no estado. Volume por hectare ganho: volume /
(área de C4-est - área de C2). A evaporação dos reservatórios não é descontada.

Grava resultados/reservacao_resumo.csv. Uso: python scripts/analise_reservacao.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))
from potirr.modelo import Modelo  # noqa: E402
from rodar_cenarios import ler  # noqa: E402

DIAS_UMIDOS = 365.25 / 2


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    m = Modelo(cfg, ler("eixo1", "eixo1_areas_ottobacia.csv"), ler("eixo2_dist", "eixo2_demanda_ottobacia.parquet"))
    h = cfg["demanda"]["horas_dia"]
    ea = cfg["demanda"]["ea"]
    f_res = cfg["oferta"].get("fracao_reservacao", 0.1)
    rede = cfg["oferta"].get("regra_rede", "consistente")

    etc = m.etc("p80")
    qu = m.qu_culturas(etc, ea, h)
    a_int, qu_int, a_exp, qu_exp = m.areas_e_qu(qu, sucessao=True)
    exc = np.clip(m.r["r_qwet"].to_numpy() - 1.0, 0, None) * m.q95     # Qwet - Q95 (m3/s)
    base = m.fracao(0.5) * m.q95
    reg = f_res * exc * 6 / 12                                          # vazão regularizada (m3/s)
    livre = ~m.fed & ~m.res                                             # trecho estadual fora de reservatório
    ofertas = {"C2": base, "C4": base + reg, "C4-est": base + np.where(livre, reg, 0.0)}

    res = {}
    for nome, disp in ofertas.items():
        r = m.alocar(disp, a_int, qu_int, a_exp, qu_exp, rede=rede)
        res[nome] = (r["aaii"][:, 0] + r["aaie"][:, 0])

    # ganho por domínio do trecho da própria ottobacia
    linhas = []
    for nome in ("C4", "C4-est"):
        d = res[nome] - res["C2"]
        linhas.append({"cenario": nome, "area_Mha": res[nome].sum() / 1e6, "ganho_Mha": d.sum() / 1e6,
                       "ganho_estadual_Mha": d[~m.fed].sum() / 1e6, "ganho_federal_Mha": d[m.fed].sum() / 1e6,
                       "ganho_reservatorio_Mha": d[m.res].sum() / 1e6})

    # exutórios estaduais: trecho estadual cujo jusante é federal ou fica fora do estado
    jus = m._jus
    exut = np.zeros(m.n, bool)
    for i in range(m.n):
        if not livre[i]:
            continue
        j = jus[i]
        exut[i] = np.isnan(j) or not livre[int(j)]
    area_ha = m.df["area_pr"].to_numpy(float)
    area_dren = m.acc(np.where(livre, area_ha, 0.0))                    # drenagem estadual fora de reservatórios
    # exutórios aninhados (rio que passa por um reservatório e volta a ser trecho livre): cada exutório
    # recebe só o incremento sobre os exutórios de montante, para não contar a mesma água duas vezes
    prox = np.full(m.n, -1)
    for i in np.flatnonzero(exut):
        j = jus[i]
        while not np.isnan(j):
            j = int(j)
            if exut[j]:
                prox[i] = j
                break
            j = jus[j]
    exc_inc, area_inc = exc.copy(), area_dren.copy()
    for i in np.flatnonzero(exut & (prox >= 0)):
        exc_inc[prox[i]] -= exc[i]
        area_inc[prox[i]] -= area_dren[i]
    exc_inc = np.clip(exc_inc, 0, None)
    vol = f_res * exc_inc[exut] * DIAS_UMIDOS * 86400                   # m3 por ano
    v_tot = vol.sum()
    a_dren = area_inc[exut].sum()
    ganho_est = (res["C4-est"] - res["C2"]).sum()
    q_reg_est = f_res * exc_inc[exut].sum() * 6 / 12
    linhas.append({"cenario": "volume_estadual", "exutorios": int(exut.sum()),
                   "vol_hm3": v_tot / 1e6, "area_drenagem_Mha": a_dren / 1e6,
                   "lamina_mm": 1000 * v_tot / (a_dren * 1e4),
                   "q_regularizada_m3s": q_reg_est,
                   "excedente_umido_hm3": exc_inc[exut].sum() * DIAS_UMIDOS * 86400 / 1e6, "exutorios_aninhados": int((exut & (prox >= 0)).sum()),
                   "m3_por_ha_ganho": v_tot / ganho_est if ganho_est > 0 else np.nan})
    out = pd.DataFrame(linhas)
    (RAIZ / "resultados").mkdir(exist_ok=True)
    out.to_csv(RAIZ / "resultados" / "reservacao_resumo.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(out.T.to_string())
    print("área C2 (Mha):", round(res["C2"].sum() / 1e6, 3))


if __name__ == "__main__":
    main()
