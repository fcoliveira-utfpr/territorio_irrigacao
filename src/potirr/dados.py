"""Acesso aos recortes do PR publicados no GitHub Releases (tag dados-v1).

Os arquivos são baixados na primeira chamada para um cache local (~/.cache/potirr) e conferidos
pelo sha256. Nada fica dentro do repositório.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

REPO = "fcoliveira-utfpr/territorio_irrigacao"
TAG = "dados-v1"
BASE = f"https://github.com/{REPO}/releases/download/{TAG}/"
CACHE = Path(os.environ.get("POTIRR_CACHE", Path.home() / ".cache" / "potirr")) / TAG

ARQUIVOS = {
    "balanco": "ana_balanco_hidrico_microbacia_pr.gpkg",
    "trechos": "ana_bho2017_trecho_drenagem_pr.gpkg",
    "aptidao": "embrapa_aptidao_agricola_pr.gpkg",
    "zarc": "zarc_tabua_risco_pr.parquet",
    "janelas": "zarc_janelas_semeadura_pr.csv",
    "pam": "ibge_pam_pr_2025_area_colhida.csv",
    "quilombos": "ibge_territorios_quilombolas_pr.gpkg",
    "wdpa": "wdpa_pr.gpkg",                       # WDPA (BRA) no retângulo do PR
    "awc": "ana_awc_pr.gpkg",                     # AWC (m3/m3) da ANA
    "cobertura": "mapbiomas_c11_cobertura_pr_2025.tif",
    "irrigacao": "mapbiomas_c10_irrigacao_pr_2024.tif",
    "altitude": "copernicus_dem30_altitude_pr.tif",
    "declividade": "copernicus_dem30_declividade_pr.tif",   # décimos de grau
    "eixo1": "eixo1_areas_ottobacia.csv",         # resultado do Eixo 1 (scripts/rodar_eixo1.py)
    "eixo2": "eixo2_qu_ottobacia.csv",            # resultado do Eixo 2 (scripts/rodar_eixo2.py)
}


def _somas(atualizar: bool = False) -> dict[str, str]:
    p = CACHE / "SHA256SUMS.txt"
    if atualizar or not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + "SHA256SUMS.txt", p)
    return {nome: h for h, nome in (l.split() for l in p.read_text().splitlines() if l.strip())}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def caminho(chave: str) -> Path:
    """Caminho local do arquivo (baixa e confere se necessário)."""
    nome = ARQUIVOS.get(chave, chave)
    destino = CACHE / nome
    somas = _somas()
    if nome not in somas:          # release ganhou arquivo novo depois do cache
        somas = _somas(atualizar=True)
    esperado = somas[nome]
    if not destino.exists() or _sha256(destino) != esperado:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(destino.suffix + ".part")
        urllib.request.urlretrieve(BASE + nome, tmp)
        if _sha256(tmp) != esperado:
            tmp.unlink()
            raise IOError(f"sha256 não confere: {nome}")
        tmp.replace(destino)
    return destino
