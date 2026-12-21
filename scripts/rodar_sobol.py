"""Sensibilidade e incerteza da área adicional irrigável (incremento 4): índices de Sobol (SALib).

Parâmetros e faixas (distribuição uniforme):
  ea          0,70 a 0,90      eficiência de aplicação
  horas       16 a 24 h        tempo de funcionamento diário
  percentil   50 a 90          percentil da demanda de projeto entre anos
  limiar      0,45 a 0,65      limiar de ISNA do período crítico
  kc_mult     0,9 a 1,1        multiplicador do Kc (ETc proporcional ao Kc)
  cad_mult    0,7 a 1,3        multiplicador da CAD
  iasr        grupos 1 a 3 ou 1 e 2 de aptidão para lavoura (discreto)
  mosaico     mosaico de usos fora, como lavoura ou como pastagem (discreto)
  fracao_q95  0,3 a 1,0        fração da Q95 outorgável nos trechos estaduais (federais: 1,0, Res. ANA 236/2024)
  f_reserv    0 a 0,3          fração reservada do excedente do período úmido
Saída: área adicional irrigável total, AAII e AAIE (soma no PR). Amostragem de Saltelli com
N = 1024 (índices de primeira ordem e totais), análise de Sobol com 1000 reamostragens bootstrap.

Com o argumento "fixa", a política fica fixa no cenário C2 (fracao_q95 = 0,5 e f_reserv = 0) e só os
8 parâmetros agronômicos, climáticos e de base de terra variam (incerteza em torno de uma política).
Com "fixa q95", entra também q95_mult (0,8 a 1,2), um viés uniforme da Q95 regionalizada da ANA em todo o
estado (as retiradas atuais ficam fixas), e as saídas levam o sufixo _politica_fixa_q95.

Grava resultados/sobol_indices[_politica_fixa].csv e resultados/sobol_amostras[_politica_fixa].parquet.
Uso: python scripts/rodar_sobol.py [N] [fixa]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from SALib.analyze import sobol
from SALib.sample import saltelli

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr.modelo import CULTURAS, Modelo, _interp  # noqa: E402
from rodar_cenarios import ler  # noqa: E402

PROBLEMA = {
    "num_vars": 10,
    "names": ["ea", "horas", "percentil", "limiar", "kc_mult", "cad_mult", "iasr", "mosaico",
              "fracao_q95", "f_reserv"],
    "bounds": [[0.70, 0.90], [16, 24], [50, 90], [0.45, 0.65], [0.9, 1.1], [0.7, 1.3],
               [0, 1], [0, 3], [0.3, 1.0], [0.0, 0.3]],
}
MOSAICO = ("fora", "lavoura", "pastagem")
POLITICA_C2 = (0.5, 0.0)
PROBLEMA_FIXA = {"num_vars": 8, "names": PROBLEMA["names"][:8], "bounds": PROBLEMA["bounds"][:8]}
PROBLEMA_FIXA_Q95 = {"num_vars": 9, "names": PROBLEMA["names"][:8] + ["q95_mult"],
                     "bounds": PROBLEMA["bounds"][:8] + [[0.8, 1.2]]}


def grades(m: Modelo) -> np.ndarray:
    """P (n, 5, K, L, Q) com a ETc percentil de cada cultura."""
    K, L = len(m.mults), len(m.lims)
    g = np.empty((m.n, 5, K, L, len(m.percs)))
    for ci, c in enumerate(CULTURAS):
        for i in range(K):
            for j in range(L):
                for qi, q in enumerate(m.percs):
                    g[:, ci, i, j, qi] = m.e2[f"etc_{c}_p{int(q)}_k{i}_l{j}"].to_numpy(float)
    return g


def etc_amostra(m: Modelo, g: np.ndarray, cad: float, lim: float, q: float) -> np.ndarray:
    ik, fk = _interp(m.mults, cad)
    il, fl = _interp(m.lims, lim)
    iq, fq = _interp(m.percs, q)
    out = 0.0
    for a, wa in ((0, 1 - fk), (1, fk)):
        for b, wb in ((0, 1 - fl), (1, fl)):
            for c, wc in ((0, 1 - fq), (1, fq)):
                w = wa * wb * wc
                if w > 0:
                    out = out + w * g[:, :, ik + a, il + b, iq + c]
    return out


def avaliar(m: Modelo, g: np.ndarray, X: np.ndarray, lote: int = 256, rede: str = "consistente") -> np.ndarray:
    excedente = np.clip(m.r["r_qwet"].to_numpy() - 1.0, 0, None) * m.q95
    Y = np.empty((len(X), 3))
    for ini in range(0, len(X), lote):
        bloco = X[ini:ini + lote]
        cols = {k: [] for k in ("a_int", "qu_int", "a_exp", "qu_exp", "disp")}
        for x in bloco:
            ea, h, q, lim, kc, cad, iasr, mos, fr, fres = x[:10]
            qm = x[10] if len(x) > 10 else 1.0
            etc = etc_amostra(m, g, cad, lim, q)
            qu = m.qu_culturas(etc, ea, h, kc)
            a_int, qu_int, a_exp, qu_exp = m.areas_e_qu(
                qu, sucessao=True, iasr="g123" if iasr < 0.5 else "g12",
                mosaico=MOSAICO[min(int(mos), 2)])
            for k, v in zip(cols, (a_int, qu_int, a_exp, qu_exp, qm * (m.fracao(fr) * m.q95 + fres * excedente * 6 / 12))):
                cols[k].append(np.broadcast_to(v, (m.n,)))
        st = {k: np.stack(v, axis=1) for k, v in cols.items()}
        r = m.alocar(st["disp"], st["a_int"], st["qu_int"], st["a_exp"], st["qu_exp"], rede=rede)
        Y[ini:ini + len(bloco), 0] = r["aaii"].sum(axis=0)
        Y[ini:ini + len(bloco), 1] = r["aaie"].sum(axis=0)
        Y[ini:ini + len(bloco), 2] = Y[ini:ini + len(bloco), 0] + Y[ini:ini + len(bloco), 1]
        print(f"  {ini + len(bloco)}/{len(X)}", flush=True)
    return Y


def main():
    args = sys.argv[1:]
    fixa = "fixa" in args
    com_q95 = fixa and "q95" in args
    nums = [a for a in args if a.isdigit()]
    N = int(nums[0]) if nums else 1024
    prob = PROBLEMA_FIXA_Q95 if com_q95 else PROBLEMA_FIXA if fixa else PROBLEMA
    suf = "_politica_fixa_q95" if com_q95 else "_politica_fixa" if fixa else ""
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    m = Modelo(cfg, ler("eixo1", "eixo1_areas_ottobacia.csv"),
               ler("eixo2_dist", "eixo2_demanda_ottobacia.parquet"))
    g = grades(m)
    X = saltelli.sample(prob, N, calc_second_order=False)   # sequência de Sobol: determinística
    if com_q95:
        Xm = np.c_[X[:, :8], np.tile(POLITICA_C2, (len(X), 1)), X[:, 8]]
    elif fixa:
        Xm = np.c_[X, np.tile(POLITICA_C2, (len(X), 1))]
    else:
        Xm = X
    t = time.time()
    Y = avaliar(m, g, Xm, rede=cfg["oferta"].get("regra_rede", "consistente"))
    print(f"{len(X)} avaliações em {(time.time() - t) / 60:.1f} min")
    linhas = []
    for j, saida in enumerate(("aaii_ha", "aaie_ha", "aai_total_ha")):
        s = sobol.analyze(prob, Y[:, j], calc_second_order=False, num_resamples=1000, seed=2027)
        for i, nome in enumerate(prob["names"]):
            linhas.append({"saida": saida, "parametro": nome, "S1": s["S1"][i], "S1_ic": s["S1_conf"][i],
                           "ST": s["ST"][i], "ST_ic": s["ST_conf"][i]})
    ind = pd.DataFrame(linhas)
    saida = RAIZ / "resultados"
    saida.mkdir(exist_ok=True)
    ind.to_csv(saida / f"sobol_indices{suf}.csv", index=False, float_format="%.4g")
    am = pd.DataFrame(X, columns=prob["names"])
    am[["aaii_ha", "aaie_ha", "aai_total_ha"]] = Y
    am.to_parquet(saida / f"sobol_amostras{suf}.parquet", index=False)
    print(ind[ind.saida == "aai_total_ha"].sort_values("ST", ascending=False).round(3).to_string(index=False))
    q = np.percentile(Y[:, 2], [5, 25, 50, 75, 95]) / 1e6
    print("área total (Mha) P5, P25, P50, P75, P95:", np.round(q, 3))


if __name__ == "__main__":
    main()
