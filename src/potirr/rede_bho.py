"""Acumulação de valores de montante para jusante na rede da BHO (substitui a ferramenta da ANA).

Cada ottobacia da BHO 2017 tem um trecho (cotrecho) e aponta para o trecho de jusante (nutrjus).
O valor acumulado de um trecho é a soma do valor local dele com o de todos os trechos a montante.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def ordem_topologica(ids: pd.Series, jusante: pd.Series) -> np.ndarray:
    """Posições dos trechos da cabeceira para a foz (algoritmo de Kahn).

    ids: identificador do trecho. jusante: id do trecho de jusante; fora da rede (foz,
    saída do estado) quando ausente, 0 ou não encontrado em ids.
    """
    pos = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
    if not pos.index.is_unique:
        raise ValueError("ids de trecho repetidos")
    jus = pos.reindex(jusante.to_numpy()).to_numpy()   # NaN = sem jusante na rede
    n = len(ids)
    grau = np.zeros(n, dtype=int)
    validos = ~np.isnan(jus)
    np.add.at(grau, jus[validos].astype(int), 1)
    fila = deque(np.flatnonzero(grau == 0))
    ordem = []
    while fila:
        i = fila.popleft()
        ordem.append(i)
        if validos[i]:
            j = int(jus[i])
            grau[j] -= 1
            if grau[j] == 0:
                fila.append(j)
    if len(ordem) != n:
        raise ValueError(f"rede com ciclo: {n - len(ordem)} trechos não ordenados")
    return np.asarray(ordem), jus


def acumular(ids: pd.Series, jusante: pd.Series, valor: np.ndarray, ordem=None) -> np.ndarray:
    """Soma do valor local com todos os trechos de montante."""
    if ordem is None:
        ordem = ordem_topologica(ids, jusante)
    seq, jus = ordem
    acum = np.asarray(valor, dtype=float).copy()
    for i in seq:
        j = jus[i]
        if not np.isnan(j):
            acum[int(j)] += acum[i]
    return acum


class Acumulador:
    """Acumulação rápida por sistema triangular esparso: (I - M) acum = valor, M[j, i] = 1 se
    jus(i) = j. A fatoração é feita uma vez; cada chamada aceita (n,) ou (n, B) colunas."""

    def __init__(self, ids: pd.Series, jusante: pd.Series):
        from scipy import sparse
        from scipy.sparse.linalg import splu

        _, jus = ordem_topologica(ids, jusante)
        n = len(ids)
        ok = ~np.isnan(jus)
        m = sparse.csc_matrix((np.ones(ok.sum()), (jus[ok].astype(int), np.flatnonzero(ok))), shape=(n, n))
        self._lu = splu((sparse.identity(n, format="csc") - m).tocsc())
        self.n = n

    def __call__(self, valor) -> np.ndarray:
        v = np.asarray(valor, dtype=float)
        return self._lu.solve(np.ascontiguousarray(v))
