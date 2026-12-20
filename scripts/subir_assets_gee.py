"""Cria no GEE os assets do PR usados no Eixo 1 (sem Cloud Storage).

Cada camada é enviada em lotes de GeoJSON (~3 MB) com Export.table.toAsset; depois os lotes
são unidos num único asset e apagados. Processamento no projeto fcoliveira; assets
gravados em projects/fcoliveira/assets/territorio_irrigacao/.

Assets:
  otto_pr       ottobacias BHO 2017 5k do PR com o balanço hídrico 2020 da ANA
  trechos_pr    trechos de drenagem (base para a APP de 30 m)
  nascentes_pr  ponto inicial dos trechos de cabeceira (APP de 50 m)
  aptidao_pr    aptidão agrícola Embrapa, campo grupo (1 a 6)
  quilombos_pr  territórios quilombolas IBGE Censo 2022

Uso: python scripts/subir_assets_gee.py [camada ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from potirr import dados  # noqa: E402

PROJETO = "fcoliveira"
PASTA = "projects/fcoliveira/assets/territorio_irrigacao"
LIMITE_PR = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/41"
             "?formato=application/vnd.geo%2Bjson&qualidade=maxima")
MAX_MB = 3.0


def limite_pr():
    return gpd.read_file(LIMITE_PR).to_crs(4674).union_all()


def preparar(nome: str) -> gpd.GeoDataFrame:
    pr = limite_pr()
    if nome == "otto_pr":
        g = gpd.read_file(dados.caminho("balanco"), layer="balanco_hidrico_quantitativo_microbacia_2020")
        g = g[g.intersects(pr)].copy()
        g["cotrecho"] = pd.to_numeric(g["cotrecho"]).astype("int64")
        g["classe"] = g["classe"].str.strip()
        g = g[["cotrecho", "cobacia", "disp_q95", "dem_ret20", "dem_acm", "bal_perc", "classe", "geometry"]]
        tol = 0.0002
    elif nome in ("trechos_pr", "nascentes_pr"):
        g = gpd.read_file(dados.caminho("trechos"))
        g = g[g.intersects(pr.buffer(0.05))].copy()
        g = g[["cotrecho", "nutrjus", "cobacia", "nuareacont", "nuareamont", "nustrahler", "geometry"]]
        tol = 0.0001
        if nome == "nascentes_pr":
            # cabeceira: área de montante igual à área de contribuição do próprio trecho
            cab = g[(g["nuareamont"] - g["nuareacont"]).abs() < 1e-6].copy()
            # trecho digitalizado de montante (noorigem) para jusante: primeiro vértice
            cab["geometry"] = [shapely.Point(shapely.get_coordinates(geom)[0]) for geom in cab.geometry]
            g, tol = cab[["cotrecho", "geometry"]], 0
    elif nome == "aptidao_pr":
        g = gpd.read_file(dados.caminho("aptidao"))
        g["grupo"] = pd.to_numeric(g["simb_apt"].str[0], errors="coerce").fillna(0).astype(int)
        g = g[["grupo", "simb_apt", "geometry"]]
        tol = 0.0002
    elif nome == "quilombos_pr":
        g = gpd.read_file(dados.caminho("quilombos"))[["cd_tq", "nm_tq", "status", "geometry"]]
        tol = 0.0001
    else:
        raise ValueError(nome)
    if tol:
        g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    g["geometry"] = shapely.force_2d(g.geometry.values)          # GEE recusa coordenada Z
    g["geometry"] = shapely.set_precision(g.geometry.values, 1e-6)
    return g[~g.geometry.is_empty].to_crs(4326)


def lotes(g: gpd.GeoDataFrame):
    feats = json.loads(g.to_json(drop_id=True))["features"]
    atual, tam = [], 0
    for f in feats:
        n = len(json.dumps(f))
        if atual and tam + n > MAX_MB * 1e6:
            yield atual
            atual, tam = [], 0
        atual.append(f)
        tam += n
    if atual:
        yield atual


def esperar(tarefas):
    while True:
        estados = [t.status()["state"] for t in tarefas]
        if all(s in ("COMPLETED", "FAILED", "CANCELLED") for s in estados):
            falhas = [t.status() for t in tarefas if t.status()["state"] != "COMPLETED"]
            if falhas:
                raise RuntimeError(falhas)
            return
        time.sleep(20)


def apagar_se_existe(asset_id: str):
    try:
        ee.data.deleteAsset(asset_id)
    except ee.EEException:
        pass


def subir(nome: str):
    g = preparar(nome)
    destino = f"{PASTA}/{nome}"
    partes, tarefas = [], []
    for k, fs in enumerate(lotes(g)):
        pid = f"{destino}_parte{k:02d}"
        apagar_se_existe(pid)
        fc = ee.FeatureCollection({"type": "FeatureCollection", "features": fs})
        t = ee.batch.Export.table.toAsset(collection=fc, description=f"{nome}_p{k:02d}", assetId=pid)
        t.start()
        partes.append(pid)
        tarefas.append(t)
    print(f"{nome}: {len(g)} feições em {len(partes)} lotes")
    esperar(tarefas)
    apagar_se_existe(destino)
    uniao = ee.FeatureCollection([ee.FeatureCollection(p) for p in partes]).flatten()
    t = ee.batch.Export.table.toAsset(collection=uniao, description=f"{nome}_uniao", assetId=destino)
    t.start()
    esperar([t])
    n = ee.FeatureCollection(destino).size().getInfo()
    if n != len(g):
        raise RuntimeError(f"{nome}: {n} feições no asset, esperado {len(g)}")
    for p in partes:
        apagar_se_existe(p)
    print(f"{destino}: {n} feições OK")


def main(camadas):
    ee.Initialize(project=PROJETO)
    try:
        ee.data.createAsset({"type": "FOLDER"}, PASTA)
    except ee.EEException:
        pass
    for c in camadas:
        subir(c)


if __name__ == "__main__":
    main(sys.argv[1:] or ["quilombos_pr", "nascentes_pr", "trechos_pr", "aptidao_pr", "otto_pr"])
