"""Validação das razões de vazão regionalizadas (revisão, M2).

1. Validação cruzada deixando uma estação de fora: a razão de cada estação do CAMELS-BR é prevista
   pelo IDW das 5 estações mais próximas entre as demais (oferta.regionalizar). Métricas em log:
   erro absoluto mediano (%), viés mediano (%) e ganho sobre a mediana das demais estações
   (1 - EQM_idw / EQM_mediana).
2. Bootstrap das razões do ENSO: anos civis reamostrados com reposição em cada estação (o rótulo de
   fase de cada dia fica com o ano), 1000 réplicas. Intervalo de 90% da mediana estadual de
   r_el_nino, r_la_nina, r_neutra e das diferenças entre fases, e fração de estações em que o
   intervalo de 90% da diferença exclui o zero.

As séries diárias vêm do CAMELS-BR v1.2 (Zenodo 10.5281/zenodo.15025488, arquivo
02_CAMELS_BR_streamflow_all_catchments); as estações e os anos válidos são os do arquivo do Release.

Grava resultados/validacao_vazoes_loo.csv e resultados/validacao_vazoes_enso.csv.
Uso: python scripts/validar_vazoes.py PASTA_CAMELS
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import dados, enso, oferta  # noqa: E402

FASES = ("el_nino", "la_nina", "neutra")
B = 1000


def loo(est: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    prev = {c: np.empty(len(est)) for c in oferta.RAZOES}
    for i in range(len(est)):
        outras = est.drop(index=est.index[i])
        r = oferta.regionalizar(outras, [est["lat"].iloc[i]], [est["lon"].iloc[i]])
        for c in oferta.RAZOES:
            prev[c][i] = r[c].iloc[0]
    for c in oferta.RAZOES:
        obs = np.log(np.clip(est[c].to_numpy(float), 1e-3, None))
        p = np.log(prev[c])
        ok = np.isfinite(obs)
        e = p[ok] - obs[ok]
        med = np.array([np.median(np.delete(obs[ok], j)) for j in range(ok.sum())])
        linhas.append({"razao": c, "n": int(ok.sum()), "obs_mediana": float(np.exp(np.median(obs[ok]))),
                       "erro_abs_mediano_pct": 100 * float(np.median(np.abs(np.expm1(e)))),
                       "vies_mediano_pct": 100 * float(np.expm1(np.median(e))),
                       "ganho_sobre_mediana": 1 - float(np.mean(e ** 2) / np.mean((med - obs[ok]) ** 2))})
    return pd.DataFrame(linhas)


def bootstrap(est: pd.DataFrame, pasta: Path, rng: np.random.Generator):
    fases_m = enso.fases()
    reps = np.full((len(est), B, 3), np.nan)
    anos_fase = np.full((len(est), 3), np.nan)
    for k, (_, e) in enumerate(est.iterrows()):
        arq = next(pasta.rglob(f"{int(e.gauge_id):08d}_streamflow.txt"))
        d = pd.read_csv(arq, sep=r"\s+")
        d.index = pd.to_datetime(d[["year", "month", "day"]])
        d = d.loc["1961":"2024"]
        q = d["streamflow_m3s"].where(d["qual_flag"] != 3)
        dias = q.groupby(q.index.year).count()
        anos = dias[dias >= 330].index
        q = q[q.index.year.isin(anos)].dropna()
        f = enso.fase_diaria(q.index, fases_m)
        por_ano = {a: (q.to_numpy()[q.index.year == a], f[q.index.year == a]) for a in anos}
        anos_fase[k] = [(f == ph).sum() / 365.25 for ph in FASES]
        lista = np.asarray(anos)
        for b in range(B):
            sel = rng.choice(lista, len(lista), replace=True)
            v = np.concatenate([por_ano[a][0] for a in sel])
            fv = np.concatenate([por_ano[a][1] for a in sel])
            q95 = np.quantile(v, 0.05)
            if q95 <= 0:
                continue
            for j, ph in enumerate(FASES):
                x = v[fv == ph]
                if len(x) > 365:
                    reps[k, b, j] = np.quantile(x, 0.05) / q95
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(est)} estações", flush=True)
    return reps, anos_fase


def main():
    pasta = Path(sys.argv[1])
    est = pd.read_csv(dados.caminho("vazoes"))
    v = loo(est)
    print(v.round(3).to_string(index=False))
    saida = RAIZ / "resultados"
    saida.mkdir(exist_ok=True)
    v.to_csv(saida / "validacao_vazoes_loo.csv", index=False, float_format="%.4g")

    reps, anos_fase = bootstrap(est, pasta, np.random.default_rng(2027))
    med = np.nanmedian(reps, axis=0)                      # (B, 3) mediana estadual por réplica
    obs = est[[f"r_{f}" for f in FASES]].median().to_numpy()
    linhas = []
    for j, ph in enumerate(FASES):
        lo, hi = np.nanpercentile(med[:, j], [5, 95])
        linhas.append({"estatistica": f"r_{ph}", "mediana_obs": obs[j], "ic90_inf": lo, "ic90_sup": hi,
                       "anos_mediana": float(np.median(anos_fase[:, j]))})
    for a, b in ((0, 2), (1, 2), (0, 1)):
        dif = reps[:, :, a] - reps[:, :, b]
        lo_e, hi_e = np.nanpercentile(dif, [5, 95], axis=1)
        dm = med[:, a] - med[:, b]
        lo, hi = np.nanpercentile(dm, [5, 95])
        linhas.append({"estatistica": f"{FASES[a]}-{FASES[b]}", "mediana_obs": obs[a] - obs[b],
                       "ic90_inf": lo, "ic90_sup": hi,
                       "estacoes_sig_pos_pct": 100 * float(np.mean(lo_e > 0)),
                       "estacoes_sig_neg_pct": 100 * float(np.mean(hi_e < 0))})
    t = pd.DataFrame(linhas)
    print(t.round(3).to_string(index=False))
    t.to_csv(saida / "validacao_vazoes_enso.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
