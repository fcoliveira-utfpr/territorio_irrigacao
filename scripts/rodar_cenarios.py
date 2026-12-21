"""Cenários de área adicional irrigável (replicação do Cap. 7 e modelo aprimorado).

Cenários (todos com T = 21 h e repetidos com as horas de sensibilidade do config):
  R0        replicação do Cap. 7: ETc média, qu média PAM das 5 culturas, Q95 integral
  R1        R0 com sucessão de culturas (incremento 1)
  R2        R1 com demanda P80 (incremento 2), ainda com a regra trecho a trecho do Cap. 7
  C1        R2 com a alocação coerente na rede (oferta.regra_rede) e Q95 integral
  C2        50% da Q95 (critério de outorga do PR, cenário principal)
  C3        Q7,10 integral (razão Q7,10/Q95 regionalizada do CAMELS-BR)
  C4        C2 mais reservação de 10% do excedente do período úmido (incremento 7)
  C5        50% da Q95 mensal contra a demanda mensal da sucessão
  F<x>      x vezes a Q95 (varredura da fração de outorga)
  E_<fase>  C2 com demanda P80 e Q95 da fase do ENSO; E_<fase>_dem só com a demanda da fase

Grava resultados/cenarios_ottobacia.parquet e resultados/cenarios_resumo.csv.
Uso: python scripts/rodar_cenarios.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import dados, oferta  # noqa: E402
from potirr.demanda import FASES_ENSO  # noqa: E402
from potirr.modelo import Modelo  # noqa: E402


def ler(chave: str, nome: str) -> pd.DataFrame:
    local = RAIZ / "resultados" / nome
    p = local if local.exists() else dados.caminho(chave)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def definicoes(cfg: dict) -> list[dict]:
    f_res = cfg["oferta"].get("fracao_reservacao", 0.1)
    base = dict(estat="p80", sucessao=True, oferta="C2", fracao=0.5, f_res=f_res, mensal=False, fase=None,
                rede=cfg["oferta"].get("regra_rede", "consistente"))
    cen = [
        dict(base, nome="R0", estat="media", sucessao=False, oferta="C1", fracao=1.0, rede="cap7"),
        dict(base, nome="R1", estat="media", oferta="C1", fracao=1.0, rede="cap7"),
        dict(base, nome="R2", oferta="C1", fracao=1.0, rede="cap7"),
        dict(base, nome="C1", oferta="C1", fracao=1.0),
        dict(base, nome="C2"),
        dict(base, nome="C3", oferta="C3", fracao=1.0),
        dict(base, nome="C4", oferta="C4"),
        dict(base, nome="C5", oferta="C5", mensal=True),
    ]
    cen += [dict(base, nome=f"F{x:g}", oferta="C2", fracao=x) for x in cfg["oferta"]["fracoes_q95"]]
    for f in FASES_ENSO:
        cen.append(dict(base, nome=f"E_{f}", oferta=f"enso_{f}", fase=f))
        cen.append(dict(base, nome=f"E_{f}_dem", fase=f))
    return cen


def rodar(m: Modelo, c: dict, ea: float, horas: float) -> pd.DataFrame:
    etc = m.etc(c["estat"], fase=c["fase"], mensal=c["mensal"])
    qu = m.qu_culturas(etc, ea, horas)
    a_int, qu_int, a_exp, qu_exp = m.areas_e_qu(qu, sucessao=c["sucessao"])
    disp = oferta.disponibilidade(m.q95, m.r, c["oferta"], m.fracao(c["fracao"]), c["f_res"])
    r = m.alocar(disp, a_int, qu_int, a_exp, qu_exp, reduzir=c["mensal"], rede=c["rede"])
    if not c["mensal"]:
        r = {k: v[:, 0] for k, v in r.items()}
    qu_rep = qu_int.max(axis=1) if c["mensal"] else qu_int
    out = pd.DataFrame({"cotrecho": m.df["cotrecho"], "cenario": c["nome"], "horas": horas,
                        "a_int": a_int, "a_exp": a_exp, "qu_int_ls_ha": 1000 * qu_rep,
                        "disp_t": disp.max(axis=1) if disp.ndim == 2 else disp,
                        "aaii_ha": r["aaii"], "aaie_ha": r["aaie"], "nc_int": r["nc_int"],
                        "nc_final": r["nc_final"], "remanescente": r["remanescente"], "disp_r": r["disp_r"]})
    dt = out["disp_t"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["nc_usos"] = np.where(dt > 0, 100 * m.dem_usos / dt, np.nan)
    if "mes_limitante" in r:
        out["mes_limitante"] = r["mes_limitante"]
    return pd.concat([out, m.vigor(r["aaie"])], axis=1)


def resumo(r: pd.DataFrame) -> pd.DataFrame:
    def ind(g):
        com_agua = g["disp_t"] > 0
        nc = g.loc[com_agua, "nc_final"]
        a = g["a_int"]
        return pd.Series({
            "aaii_ha": g["aaii_ha"].sum(), "aaie_ha": g["aaie_ha"].sum(),
            "aai_total_ha": g["aaii_ha"].sum() + g["aaie_ha"].sum(),
            "qu_media_ls_ha": float((g["qu_int_ls_ha"] * a).sum() / a.sum()),
            "otto_nc_usos_gt100_pct": 100 * (g.loc[com_agua, "nc_usos"] > 100.01).mean(),
            "otto_nc_gt50_pct": 100 * (nc > 50).mean(), "otto_nc_gt80_pct": 100 * (nc > 80).mean(),
            "otto_nc_gt100_pct": 100 * (nc > 100.01).mean(),
            "otto_limitadas_agua_pct": 100 * (g.loc[g["a_int"] > 0, "nc_int"] >= 100).mean(),
            "remanescente_mediana": g.loc[com_agua, "remanescente"].median(),
            "aaie_vigor_baixo_pct": 100 * g["aaie_v1"].sum() / max(g["aaie_ha"].sum(), 1e-9),
            "aaie_vigor_medio_pct": 100 * g["aaie_v2"].sum() / max(g["aaie_ha"].sum(), 1e-9),
            "otto_sem_agua_pct": 100 * (g["disp_r"] <= 0).mean(),
        })
    return r.groupby(["horas", "cenario"], sort=False).apply(ind).reset_index()


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    e1 = ler("eixo1", "eixo1_areas_ottobacia.csv")
    e2 = ler("eixo2_dist", "eixo2_demanda_ottobacia.parquet")
    m = Modelo(cfg, e1, e2)
    dm = cfg["demanda"]
    partes = []
    for h in [dm["horas_dia"]] + list(dm.get("horas_dia_sensibilidade", [])):
        for c in definicoes(cfg):
            partes.append(rodar(m, c, dm["ea"], h))
    r = pd.concat(partes, ignore_index=True)
    saida = RAIZ / "resultados"
    saida.mkdir(exist_ok=True)
    r.to_parquet(saida / "cenarios_ottobacia.parquet", index=False)
    s = resumo(r)
    s.to_csv(saida / "cenarios_resumo.csv", index=False, float_format="%.4g")
    v = cfg["saida"]["validacao_cap7_ha"]
    t = s.copy()
    for c in ("aaii_ha", "aaie_ha", "aai_total_ha"):
        t[c] = (t[c] / 1e6).round(3)
    print(t.round(2).to_string(index=False))
    print(f"Cap. 7 (PR): AAII {v['AAII'] / 1e6:.3f} Mha; AAIE {v['AAIE'] / 1e6:.3f} Mha")
    print(f"irrigada atual (MapBiomas): {e1['ai'].sum():,.0f} ha")


if __name__ == "__main__":
    main()
