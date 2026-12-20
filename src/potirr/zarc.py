"""Janelas de semeadura por município a partir da tábua de risco do ZARC (MAPA).

A tábua traz, para cada município, cultura, ciclo e tipo de solo (Cod_Solo 11 a 16), o risco
indicado em cada decêndio (20, 30 ou 40%; 0 = não indicado). A janela adotada é o conjunto
de decêndios com risco de 20% na maioria das combinações solo x ciclo do município, em sequeiro.
Se nenhum decêndio atender à maioria, usa os decêndios com risco de 20% em qualquer combinação.
"""
from __future__ import annotations

import pandas as pd

DEC = [f"dec{i}" for i in range(1, 37)]

SELECAO = {   # (arquivo de origem, nome no ZARC) -> cultura do projeto
    ("zarc_2026_2027.csv", "Soja"): "soja",
    ("zarc_2026_2027.csv", "Milho 2ª Safra"): "milho",
    ("zarc_2026_2027.csv", "Trigo"): "trigo",
    ("zarc_2026_2027.csv", "Feijão"): "feijao",
    ("zarc_perene.csv", "Cana-de-Açúcar (açúcar e álcool)"): "cana",
}


def janelas(zarc_pr: pd.DataFrame, risco: int = 20, maioria: float = 0.5) -> pd.DataFrame:
    """Retorna colunas geocodigo, cultura, decendios (lista de 1 a 36)."""
    d = zarc_pr.copy()
    d["cultura"] = [SELECAO.get((a, b)) for a, b in zip(d["arquivo"], d["Nome_cultura"])]
    d = d[d["cultura"].notna() & ~d["Nome_Outros_Manejos"].str.contains("Irrig", na=False)]
    d[DEC] = d[DEC].astype(int)
    linhas = []
    for (geo, cult), g in d.groupby(["geocodigo", "cultura"]):
        frac = (g[DEC] == risco).mean()
        sel = [i + 1 for i, v in enumerate(frac) if v >= maioria]
        if not sel:
            sel = [i + 1 for i, v in enumerate(frac) if v > 0]
        linhas.append({"geocodigo": geo, "cultura": cult, "decendios": sel})
    return pd.DataFrame(linhas)
