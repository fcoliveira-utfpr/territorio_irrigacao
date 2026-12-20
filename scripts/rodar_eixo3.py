"""Eixo 3: área adicional irrigável por ottobacia nos cenários de fração da Q95.

Junta, por cotrecho:
  balanço hídrico ANA 2020 (disp_q95 e dem_acm, m3/s), topologia BHO 2017 5k (nutrjus),
  áreas do Eixo 1 (a_agri, a_past, ai, ha; só dentro do PR) e qu média do Eixo 2 (L s-1 ha-1).
Grava resultados/eixo3_potencial_ottobacia.csv (um registro por ottobacia e cenário) e
resultados/eixo3_resumo_cenarios.csv.

Uso: python scripts/rodar_eixo3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import dados, potencial  # noqa: E402


def ler_resultado(chave: str, nome: str) -> pd.DataFrame:
    local = RAIZ / "resultados" / nome
    return pd.read_csv(local if local.exists() else dados.caminho(chave))


def montar(cfg: dict) -> pd.DataFrame:
    o = cfg["oferta"]
    bal = gpd.read_file(dados.caminho(o["arquivo_balanco"]), layer=o["camada_balanco"],
                        columns=["cotrecho", "disp_q95", "dem_acm", "bal_perc"], ignore_geometry=True)
    bal["cotrecho"] = pd.to_numeric(bal["cotrecho"]).astype("int64")
    top = gpd.read_file(dados.caminho(o["arquivo_topologia"]), columns=["cotrecho", "nutrjus"],
                        ignore_geometry=True)
    top["cotrecho"] = pd.to_numeric(top["cotrecho"]).astype("int64")
    top["nutrjus"] = pd.to_numeric(top["nutrjus"], errors="coerce").fillna(0).astype("int64")
    e1 = ler_resultado("eixo1", "eixo1_areas_ottobacia.csv")
    e2 = ler_resultado("eixo2", "eixo2_qu_ottobacia.csv")[["cotrecho", "qu_media"]]

    df = (e1.merge(bal, on="cotrecho", how="left")
            .merge(top.drop_duplicates("cotrecho"), on="cotrecho", how="left")
            .merge(e2, on="cotrecho", how="left"))
    sem_top = df["nutrjus"].isna().sum()
    df["nutrjus"] = df["nutrjus"].fillna(0).astype("int64")
    df["q95"] = df["disp_q95"].fillna(0.0)
    df["dem_acm"] = df["dem_acm"].fillna(0.0)
    df["qu"] = df["qu_media"] / 1000.0                       # L s-1 ha-1 -> m3 s-1 ha-1
    print(f"ottobacias: {len(df)}; sem topologia BHO: {sem_top}; sem qu: {df['qu'].isna().sum()}")
    df["qu"] = df["qu"].fillna(df["qu"].median())
    return df


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    df = montar(cfg)
    fr = cfg["oferta"]["fracoes_q95"]
    h_base = cfg["demanda"]["horas_dia"]
    qu_base = df["qu"].copy()                       # qu do Eixo 2, calculada com h_base
    partes = []
    for h in [h_base] + list(cfg["demanda"].get("horas_dia_sensibilidade", [])):
        df["qu"] = qu_base * h_base / h             # qu = ETc*10/(Ea*T*3600): inversamente proporcional a T
        p = potencial.cenarios(df, fr, col_disp="q95")
        p["horas"] = h
        p["cenario"] = p["cenario"] + f"_{h}h"
        partes.append(p.merge(df[["cotrecho", "a_agri", "a_past", "ai", "qu"]], on="cotrecho"))
    r = pd.concat(partes, ignore_index=True)
    saida = RAIZ / "resultados"
    saida.mkdir(exist_ok=True)
    r.to_csv(saida / "eixo3_potencial_ottobacia.csv", index=False, float_format="%.6g")

    res = r.groupby("cenario", sort=False).agg(
        aaii_ha=("aaii_ha", "sum"), aaie_ha=("aaie_ha", "sum"), aai_total_ha=("aai_total_ha", "sum"),
        otto_limitadas_int=("nc_int", lambda x: int((x >= 100).sum())),
        otto_sem_agua=("disp_r", lambda x: int((x <= 0).sum())))
    res["a_agri_ha"] = df["a_agri"].sum()
    res["a_past_ha"] = df["a_past"].sum()
    res["ai_atual_ha"] = df["ai"].sum()
    res.to_csv(saida / "eixo3_resumo_cenarios.csv", float_format="%.0f")
    v = cfg["saida"]["validacao_cap7_ha"]
    print((res[["aaii_ha", "aaie_ha", "aai_total_ha", "otto_limitadas_int", "otto_sem_agua"]] / [1e6, 1e6, 1e6, 1, 1])
          .round(3).to_string())
    print(f"Cap. 7 (PR): AAII {v['AAII'] / 1e6:.3f} Mha; AAIE {v['AAIE'] / 1e6:.3f} Mha; AI {v['AI'] / 1e3:.0f} mil ha")


if __name__ == "__main__":
    main()
