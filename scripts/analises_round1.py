"""Análises acrescentadas na revisão (round 1), todas sobre o C2 e o C5 do artigo.

decomposicao   qu e área do C2 com demanda média ou P80 e com média PAM ou sucessão (2 x 2)
bacias         área por bacia, fração irrigável, limitação por terra e mês limitante (C5)
ordem          outorga por ordem de chegada: cada ottobacia recebe tudo o que pede ou o que resta a jusante
maxmin         repartição equitativa sem folga ociosa (enchimento progressivo)
c5             separação do ganho do C5 entre demanda mensal e vazão mensal
enso           efeito da composição mensal das fases sobre a razão da Q95
Grava resultados/round1_*.csv. Uso: python scripts/analises_round1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ / "src"), str(RAIZ / "scripts")]
from potirr import dados, enso  # noqa: E402
from potirr.modelo import Modelo  # noqa: E402
from rodar_cenarios import ler  # noqa: E402

SAIDA = RAIZ / "resultados"
BACIAS = (("862", "Iguaçu"), ("8632", "Piquiri"), ("8636", "Ivaí"), ("8642", "Tibagi"), ("8644", "Cinzas"),
          ("8648", "Itararé"), ("864", "Paranapanema"), ("863", "Paraná"))   # prefixo Otto; ordem importa
MESES = {"nov": [10, 11], "dez_fev": [12, 1, 2], "mar_mai": [3, 4, 5], "jun_set": [6, 7, 8, 9]}


def bacia(c: str) -> str:
    return next((n for p, n in BACIAS if c.startswith(p)), "Atlantic and Uruguay")


def maxmin(m, disp_r, ai, qi, ae, qe):
    """Enchimento progressivo: a fração irrigada sobe igual em todas as ottobacias; quando um nó satura, as de
    montante param e as demais continuam. Intensificação antes da expansão, como nas outras regras."""
    jus, filhos = m._jus, [[] for _ in range(m.n)]
    for i, j in enumerate(jus):
        if not np.isnan(j):
            filhos[int(j)].append(i)

    def encher(dem, disp):
        ativo, resto, f = m.acc(dem).astype(float), disp.astype(float).copy(), np.full(m.n, -1.0)
        while True:
            lam = np.where(ativo > 1e-12, resto / np.where(ativo > 1e-12, ativo, 1), np.inf)
            j = int(lam.argmin())
            if lam[j] >= 1:
                break
            nivel, soma, pilha = max(lam[j], 0), 0.0, [j]
            while pilha:
                k = pilha.pop()
                if f[k] < 0:
                    f[k] = nivel
                    soma += dem[k]
                    pilha.extend(c for c in filhos[k] if f[c] < 0)
                ativo[k] = 0
            k = jus[j]
            while not np.isnan(k):
                k = int(k)
                ativo[k] -= soma
                resto[k] -= nivel * soma
                k = jus[k]
        return np.where(f < 0, 1.0, f)

    fi = encher(ai * qi, disp_r)
    uso = m.acc(ai * fi * qi)
    fe = encher(ae * qe, np.clip(disp_r - uso, 0, None))
    uso = uso + m.acc(ae * fe * qe)
    return (ai * fi, ae * fe), int((uso > disp_r * 1.0001 + 1e-6).sum())


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    m = Modelo(cfg, ler("eixo1", "eixo1_areas_ottobacia.csv"), ler("eixo2_dist", "eixo2_demanda_ottobacia.parquet"))
    ea, h0 = cfg["demanda"]["ea"], cfg["demanda"]["horas_dia"]
    disp_t = m.fracao(0.5) * m.q95

    def c2(estat="p80", suc=True, h=h0):
        a = m.areas_e_qu(m.qu_culturas(m.etc(estat), ea, h), sucessao=suc)
        r = m.alocar(disp_t, *a, rede="consistente")
        return a, r["aaii"][:, 0], r["aaie"][:, 0], r["nc_int"][:, 0]

    linhas = []
    for estat in ("media", "p80"):
        for suc in (False, True):
            a, i, e, _ = c2(estat, suc)
            linhas.append(dict(estatistica=estat, sucessao=suc, horas=h0, qu=1000 * np.average(a[1], weights=a[0]),
                               area_mha=(i + e).sum() / 1e6))
    for h in (16, 18, 24):
        a, i, e, _ = c2(h=h)
        linhas.append(dict(estatistica="p80", sucessao=True, horas=h, qu=1000 * np.average(a[1], weights=a[0]),
                           area_mha=(i + e).sum() / 1e6))
    t = pd.DataFrame(linhas)
    t.to_csv(SAIDA / "round1_decomposicao.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))

    (ai, qi, ae, qe), aaii, aaie, _ = c2()
    c5 = ler("cenarios", "cenarios_ottobacia.parquet")
    c5 = c5[(c5.horas == h0) & (c5.cenario == "C5")].set_index("cotrecho").reindex(m.df["cotrecho"])
    bal = gpd.read_file(dados.caminho("balanco"), layer=cfg["oferta"]["camada_balanco"],
                        columns=["cotrecho", "cobacia"], ignore_geometry=True)
    bal["cotrecho"] = pd.to_numeric(bal["cotrecho"]).astype("int64")
    cob = bal.drop_duplicates("cotrecho").set_index("cotrecho")["cobacia"].reindex(m.df["cotrecho"]).astype(str)
    d = pd.DataFrame(dict(bacia=[bacia(c) for c in cob], ai=ai, ae=ae, aaii=aaii, aaie=aaie,
                          area=m.df["area_pr"].to_numpy(), res=m.res, mes=c5["mes_limitante"].to_numpy(),
                          nc5=c5["nc_int"].to_numpy(), c5=(c5["aaii_ha"] + c5["aaie_ha"]).to_numpy()))
    d["terra"], d["pot"] = d.ai + d.ae, d.aaii + d.aaie
    d["cheia"] = (d.terra > 0) & (d.pot >= 0.999 * d.terra)      # toda a terra arável cabe na água: limite é a terra
    linhas = []
    for nome, g in [*d.groupby("bacia"), ("State", d)]:
        v = g[(g.ai > 0) & np.isfinite(g.nc5)]
        linhas.append(dict(bacia=nome, n=len(g), lavoura_kha=g.ai.sum() / 1e3, pasto_kha=g.ae.sum() / 1e3,
                           aaii_kha=g.aaii.sum() / 1e3, aaie_kha=g.aaie.sum() / 1e3,
                           irrigavel_pct=100 * g.pot.sum() / g.terra.sum(), c5_kha=g.c5.sum() / 1e3,
                           reservatorio_pct=100 * g.pot[g.res].sum() / g.pot.sum(),
                           limite_terra_pct_pot=100 * g.pot[g.cheia].sum() / g.pot.sum(),
                           **{f"lav_{k}": 100 * v.ai[v.mes.isin(ms)].sum() / v.ai.sum() for k, ms in MESES.items()},
                           **{f"n_{k}": 100 * v.mes.isin(ms).mean() for k, ms in MESES.items()}))
    t = pd.DataFrame(linhas)
    t.to_csv(SAIDA / "round1_bacias.csv", index=False, float_format="%.2f")
    print(t.round(1).to_string(index=False))
    arav = d.terra > 0
    print(f"limite terra: {100 * d.cheia.sum() / arav.sum():.1f}% das ottobacias com terra arável, "
          f"{100 * d.pot[d.cheia].sum() / d.pot.sum():.1f}% do C2 ({100 * d.pot[d.cheia & ~d.res].sum() / d.pot.sum():.1f}% fora de reservatórios), "
          f"{100 * d.terra[d.cheia].sum() / d.terra.sum():.1f}% da terra")
    dif = 255485 - 29836
    print(f"Atlas - MapBiomas {dif} ha = {100 * dif / d.pot.sum():.1f}% do C2 (máximo); "
          f"pro rata na lavoura {100 * dif * d.aaii.sum() / d.ai.sum() / d.pot.sum():.1f}%")

    # ordem de chegada
    disp_r = np.clip(disp_t - m.dem_usos, 0, None)
    jus, cam = m._jus, []
    for i in range(m.n):
        p, j = [i], jus[i]
        while not np.isnan(j):
            p.append(int(j))
            j = jus[int(j)]
        cam.append(np.array(p))
    cabec = m.acc(np.ones(m.n)) < 1.5

    def sequencial(oi, oe):
        resto, tot = disp_r.copy(), np.zeros(m.n)
        for ordem, a, q in ((oi, ai, qi), (oe, ae, qe)):
            for i in ordem:
                if a[i] > 0:
                    x = min(a[i] * q[i], resto[cam[i]].min())
                    if x > 0:
                        resto[cam[i]] -= x
                        tot[i] += x / q[i]
        assert resto.min() > -1e-6
        return tot

    prof = np.array([len(p) for p in cam])
    rng = np.random.default_rng(2027)
    ordens = {"maior_qu": (np.argsort(-qi), np.argsort(-qe)), "menor_qu": (np.argsort(qi), np.argsort(qe)),
              "jusante_primeiro": (np.argsort(prof),) * 2, "montante_primeiro": (np.argsort(-prof),) * 2}
    ordens |= {f"sorteio_{k:02d}": (rng.permutation(m.n),) * 2 for k in range(30)}
    x, viol = maxmin(m, disp_r, ai, qi, ae, qe)
    print(f"max-min: AAII {x[0].sum() / 1e6:.3f}, nós acima da vazão restante {viol}")
    casos = {"proporcional": d.pot.to_numpy()} | {k: sequencial(*o) for k, o in ordens.items()} | {"max_min": x[0] + x[1]}
    t = pd.DataFrame([dict(regra=k, total_mha=v.sum() / 1e6, cabeceira_mha=v[cabec].sum() / 1e6,
                           sem_area_pct=100 * (v[arav] < 1e-6 * d.terra[arav]).mean()) for k, v in casos.items()])
    t.to_csv(SAIDA / "round1_ordem.csv", index=False, float_format="%.4f")
    print(t[~t.regra.str.startswith("sorteio")].round(3).to_string(index=False))
    print(t[t.regra.str.startswith("sorteio")].describe().round(3).to_string())
    print("ottobacias de cabeceira", int(cabec.sum()))

    # ganho do C5: demanda mensal x vazão mensal
    mes = m.areas_e_qu(m.qu_culturas(m.etc("p80", mensal=True), ea, h0))
    pico, rm = (ai, qi, ae, qe), m.r[[f"r_m{k:02d}" for k in range(1, 13)]].to_numpy()
    anual12, mensal12 = np.repeat(disp_t[:, None], 12, axis=1), disp_t[:, None] * rm

    def total(disp, a):
        r = m.alocar(disp, *a, reduzir=True, rede="consistente")
        return (r["aaii"] + r["aaie"]).sum() / 1e6

    t = pd.DataFrame([dict(demanda="pico", q95="anual", total_mha=d.pot.sum() / 1e6),
                      dict(demanda="mensal", q95="anual", total_mha=total(anual12, mes)),
                      dict(demanda="pico", q95="mensal", total_mha=total(mensal12, pico)),
                      dict(demanda="mensal", q95="mensal", total_mha=total(mensal12, mes))])
    t.to_csv(SAIDA / "round1_c5.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))

    # composição mensal das fases do ENSO
    f = enso.fases().loc["1961":"2024"]
    tab = pd.crosstab(f.index.month, f)
    est = pd.read_csv(dados.caminho("vazoes"))
    logr = np.log(est[[f"r_m{k:02d}" for k in range(1, 13)]].clip(lower=1e-3).to_numpy())
    comp = {p: np.exp(logr @ (tab[p] / tab[p].sum()).to_numpy()) for p in tab}
    t = pd.DataFrame([dict(fase=p, obs=est[f"r_{p}"].median(), obs_sobre_neutra=(est[f"r_{p}"] / est["r_neutra"]).median(),
                           composicao_sobre_neutra=np.median(comp[p] / comp["neutra"]),
                           meses_out_mar_pct=100 * tab[p].loc[[10, 11, 12, 1, 2, 3]].sum() / tab[p].sum()) for p in tab])
    t.to_csv(SAIDA / "round1_enso_composicao.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
    print("Q95 mensal / anual, mediana das estações", {k: round(float(np.exp(np.median(logr[:, k - 1]))), 2) for k in range(1, 13)})


if __name__ == "__main__":
    main()
