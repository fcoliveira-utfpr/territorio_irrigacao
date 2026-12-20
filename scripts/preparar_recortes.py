"""Baixa as bases nacionais das fontes oficiais, recorta para o PR e grava em data/release/.

Os recortes são publicados no GitHub Releases (tag dados-v1). Os arquivos nacionais podem ser
apagados depois; este script os baixa de novo quando necessário.

Uso: python scripts/preparar_recortes.py
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
OUT = RAIZ / "data" / "release"
BBOX_PR = (-54.7, -26.8, -47.9, -22.4)   # SIRGAS 2000, folga em torno do PR

FONTES = {
    "ana/balanco_hidrico_quantitativo_microbacia.gpkg":
        "https://metadados.snirh.gov.br/files/35f247ac-b5c4-419e-9bdb-dcb20defb1f4/balanco_hidrico_quantitativo_microbacia.gpkg",
    "ana/geoft_bho_2017_5k_trecho_drenagem.gpkg":
        "https://metadados.snirh.gov.br/files/f7b1fc91-f5bc-4d0d-9f4f-f4e5061e5d8f/geoft_bho_2017_5k_trecho_drenagem.gpkg",
    "embrapa/aptidao_pr.geojson":
        "https://geoinfo.dados.embrapa.br/geoserver/ows?service=WFS&version=1.0.0&request=GetFeature"
        "&typename=geonode%3Aaptidao_agr_bra&outputFormat=json&srsName=EPSG%3A4674"
        "&bbox=-54.7,-26.8,-47.9,-22.4",
    "ibge/territorios_quilombolas.json":
        "https://geoservicos.ibge.gov.br/geoserver/ows?service=WFS&version=1.0.0&request=GetFeature"
        "&typeName=CGMAT:qg_2022_620_territorioquilombola__v02&outputFormat=application/json"
        "&srsName=EPSG:4674&bbox=-54.7,-26.8,-47.9,-22.4",
}


def baixar(rel: str) -> Path:
    destino = RAW / rel
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sL", "--http1.1", "--retry", "5", "-C", "-", "-o", str(destino),
                        FONTES[rel]], check=True)
    return destino


def recortar_gpkg(arq: Path, saida: Path) -> None:
    """Recorta todas as camadas do GeoPackage pela caixa do PR."""
    if saida.exists():
        saida.unlink()
    for camada, _ in pyogrio.list_layers(arq):
        g = gpd.read_file(arq, layer=camada, bbox=BBOX_PR, engine="pyogrio")
        g.to_file(saida, layer=camada, driver="GPKG", engine="pyogrio")
        print(f"{saida.name}:{camada} {len(g)} feições")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recortar_gpkg(baixar("ana/balanco_hidrico_quantitativo_microbacia.gpkg"),
                  OUT / "ana_balanco_hidrico_microbacia_pr.gpkg")
    recortar_gpkg(baixar("ana/geoft_bho_2017_5k_trecho_drenagem.gpkg"),
                  OUT / "ana_bho2017_trecho_drenagem_pr.gpkg")
    apt = gpd.read_file(baixar("embrapa/aptidao_pr.geojson"))
    apt.to_file(OUT / "embrapa_aptidao_agricola_pr.gpkg", driver="GPKG", engine="pyogrio")

    tq = gpd.read_file(baixar("ibge/territorios_quilombolas.json"))
    tq[tq["sg_uf"] == "PR"].drop(columns="id").to_file(
        OUT / "ibge_territorios_quilombolas_pr.gpkg", driver="GPKG", engine="pyogrio")

    zarc = RAW / "zarc" / "zarc_pr.parquet"          # gerado a partir das tábuas do MAPA
    if zarc.exists():
        pd.read_parquet(zarc).to_parquet(OUT / "zarc_tabua_risco_pr.parquet")
    pam = RAW / "ibge" / "pam_pr_2025_area_colhida.csv"
    if pam.exists():
        pd.read_csv(pam).to_csv(OUT / "ibge_pam_pr_2025_area_colhida.csv", index=False)

    with open(OUT / "SHA256SUMS.txt", "w") as f:
        for p in sorted(OUT.iterdir()):
            if p.name != "SHA256SUMS.txt":
                f.write(f"{sha256(p)}  {p.name}\n")
    print((OUT / "SHA256SUMS.txt").read_text())


if __name__ == "__main__":
    main()
