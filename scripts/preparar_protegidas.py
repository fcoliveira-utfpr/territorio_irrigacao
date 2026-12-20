"""Recortes do PR das unidades de conservação (CNUC/MMA) e terras indígenas (FUNAI) para o Release.

  mma_cnuc_2025_08_pr.gpkg              CNUC 2025_08, polígonos com limite = UC (sem zona de amortecimento)
  funai_terras_indigenas_2025_pr.gpkg   FUNAI 2025, redistribuído pelo geobr (IPEA), todas as fases

Uso: python scripts/preparar_protegidas.py PASTA_SAIDA
"""
from __future__ import annotations

import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import geobr
import geopandas as gpd
import shapely

BBOX_PR = shapely.box(-54.7, -26.8, -47.9, -22.4)
CNUC = ("https://dados.mma.gov.br/dataset/44b6dc8a-dc82-4a84-8d95-1b0da7c85dac/resource/"
        "6ba9a557-87e8-4882-acb7-b3e0f0ea192d/download/shp_cnuc_2025_08.zip")


def cnuc(saida: Path):
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "cnuc.zip"
        req = urllib.request.Request(CNUC, headers={"User-Agent": "Mozilla/5.0"})
        z.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        zipfile.ZipFile(z).extractall(tmp)
        # o .dbf é UTF-8 com um byte truncado: lê como latin1 e recodifica
        c = gpd.read_file(Path(tmp) / "cnuc_2025_08.shp", encoding="latin1").to_crs(4674)
    for k in c.columns:
        if c[k].dtype == object:
            c[k] = c[k].map(lambda v: v.encode("latin1").decode("utf-8", "replace") if isinstance(v, str) else v)
    c = c[c.intersects(BBOX_PR) & (c["limite"].str.lower() == "uc")]
    c = c[["cd_cnuc", "nome_uc", "esfera", "uf", "grupo", "categoria", "cria_ano", "quali_pol", "ha_total", "geometry"]]
    c["geometry"] = shapely.force_2d(c.geometry.values)
    c.to_file(saida / "mma_cnuc_2025_08_pr.gpkg")


def funai(saida: Path):
    t = geobr.read_indigenous_land(year=2025, simplified=False, show_progress=False).to_crs(4674)
    t = t[t.intersects(BBOX_PR)].copy()
    t["geometry"] = shapely.force_2d(t.geometry.values)
    t.to_file(saida / "funai_terras_indigenas_2025_pr.gpkg")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cnuc(out)
    funai(out)
