"""Baixa do GEE (consulta interativa, sem fila de exportação) os recortes do PR para o Release.

Rasters na grade nativa do MapBiomas (EPSG:4326, ~30 m), retângulo do PR:
  mapbiomas_c11_cobertura_pr_2025.tif     uso e cobertura, Coleção 11, último ano (uint8)
  mapbiomas_c11_irrigacao_pr_2025.tif     sistemas de irrigação, Coleção 11 (uint8, 0 = sem)
  mapbiomas_c11_segunda_safra_pr_2025.tif presença de segunda safra, Coleção 11 (uint8, 0 = sem dado)
  mapbiomas_c11_vigor_pastagem_pr_2025.tif vigor da pastagem, Coleção 11 (1 baixo, 2 médio, 3 alto)
  copernicus_dem30_altitude_pr.tif        altitude (m, int16)
  copernicus_dem30_declividade_pr.tif     declividade (décimos de grau, uint16)
Vetores:
  ana_awc_pr.gpkg                         água disponível (AWC, m3/m3) da ANA, asset do autor

Uso: python scripts/preparar_rasters_gee.py PASTA_SAIDA [camada ...]
"""
from __future__ import annotations

import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.transform import Affine
from rasterio.windows import Window

RAIZ = Path(__file__).resolve().parents[1]
BBOX_PR = (-54.7, -26.8, -47.9, -22.4)
RES = 0.00026949458523585647                       # grade MapBiomas
X0, Y0 = -74.02073025380652, 5.405791885246045
BLOCO = 4096


def grade():
    c0 = int(np.floor((BBOX_PR[0] - X0) / RES))
    c1 = int(np.ceil((BBOX_PR[2] - X0) / RES))
    r0 = int(np.floor((Y0 - BBOX_PR[3]) / RES))
    r1 = int(np.ceil((Y0 - BBOX_PR[1]) / RES))
    transf = Affine(RES, 0, X0 + c0 * RES, 0, -RES, Y0 - r0 * RES)
    return transf, c1 - c0, r1 - r0


def imagens(cfg):
    u, r = cfg["uso_solo"], cfg["restricoes"]
    dem = ee.ImageCollection(r["dem_gee"]).select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    return {
        "mapbiomas_c11_cobertura_pr_2025.tif":
            (ee.Image(u["asset_gee"]).select("classification_2025").unmask(0).toUint8(), "uint8"),
        "mapbiomas_c11_irrigacao_pr_2025.tif":
            (ee.Image(u["asset_irrigacao"]).select(f"classification_{u['ano_irrigacao']}").unmask(0).toUint8(),
             "uint8"),
        "mapbiomas_c11_segunda_safra_pr_2025.tif":
            (ee.Image(u["asset_segunda_safra"]).select("classification_2025").unmask(0).toUint8(), "uint8"),
        "mapbiomas_c11_vigor_pastagem_pr_2025.tif":
            (ee.Image(u["asset_vigor_pastagem"]).select("classification_2025").unmask(0).toUint8(), "uint8"),
        "copernicus_dem30_altitude_pr.tif": (dem.round().unmask(-32768).toInt16(), "int16"),
        "copernicus_dem30_declividade_pr.tif":
            (ee.Terrain.slope(dem).multiply(10).round().unmask(65535).toUint16(), "uint16"),
    }


def baixar_raster(img, dtype, destino: Path):
    transf, w, h = grade()
    nodata = {"uint8": None, "int16": -32768, "uint16": 65535}[dtype]
    perfil = dict(driver="GTiff", width=w, height=h, count=1, dtype=dtype, crs="EPSG:4326",
                  transform=transf, tiled=True, blockxsize=512, blockysize=512, compress="deflate",
                  predictor=2, nodata=nodata, BIGTIFF="IF_SAFER")
    janelas = [Window(c, r, min(BLOCO, w - c), min(BLOCO, h - r))
               for r in range(0, h, BLOCO) for c in range(0, w, BLOCO)]

    def pedir(win):
        tx = transf.c + win.col_off * RES          # origem do bloco (sem multiplicar Affine)
        ty = transf.f - win.row_off * RES
        for tentativa in range(4):
            try:
                b = ee.data.computePixels({
                    "expression": img, "fileFormat": "GEO_TIFF",
                    "grid": {"dimensions": {"width": int(win.width), "height": int(win.height)},
                             "affineTransform": {"scaleX": RES, "shearX": 0, "translateX": tx,
                                                 "shearY": 0, "scaleY": -RES, "translateY": ty},
                             "crsCode": "EPSG:4326"}})
                with rasterio.open(io.BytesIO(b)) as src:
                    return win, src.read(1)
            except Exception as e:          # noqa: BLE001
                if tentativa == 3:
                    raise
                print(f"  repetindo bloco {win.col_off},{win.row_off}: {str(e)[:80]}", flush=True)

    with rasterio.open(destino, "w", **perfil) as dst, ThreadPoolExecutor(6) as ex:
        for i, (win, arr) in enumerate(ex.map(pedir, janelas), 1):
            dst.write(arr.astype(dtype), 1, window=win)
            print(f"  {destino.name}: {i}/{len(janelas)}", flush=True)


def baixar_vetor(fc: ee.FeatureCollection, destino: Path, lote: int = 500):
    n = fc.size().getInfo()
    feats = []
    for i in range(0, n, lote):
        feats += ee.FeatureCollection(fc.toList(lote, i)).getInfo()["features"]
        print(f"  {destino.name}: {len(feats)}/{n}", flush=True)
    g = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")
    g.to_file(destino, driver="GPKG")


def main():
    saida = Path(sys.argv[1])
    saida.mkdir(parents=True, exist_ok=True)
    pedidas = set(sys.argv[2:])
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    ee.Initialize(project=cfg.get("gee_projeto", "fcoliveira"))
    caixa = ee.Geometry.Rectangle(list(BBOX_PR))
    for nome, (img, dtype) in imagens(cfg).items():
        if not pedidas or nome in pedidas:
            baixar_raster(img, dtype, saida / nome)
    vet = {
        "ana_awc_pr.gpkg": ee.FeatureCollection(cfg["demanda"]["cad"]["asset_gee"]).filterBounds(caixa),
    }
    for nome, fc in vet.items():
        if not pedidas or nome in pedidas:
            baixar_vetor(fc, saida / nome)


if __name__ == "__main__":
    main()
