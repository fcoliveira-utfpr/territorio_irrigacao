"""Roda o Eixo 1 (áreas por ottobacia) localmente, com os dados do Release dados-v1.

Grava resultados/eixo1_areas_ottobacia.csv (publicado depois no Release).
Uso: python scripts/rodar_eixo1.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import eixo1_area  # noqa: E402


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    t = time.time()
    r = eixo1_area.areas_por_ottobacia(cfg)
    saida = RAIZ / "resultados" / "eixo1_areas_ottobacia.csv"
    saida.parent.mkdir(exist_ok=True)
    r.to_csv(saida, index=False, float_format="%.6g")
    print(f"gravado {saida.relative_to(RAIZ)} em {(time.time() - t) / 60:.1f} min")
    tot = r.drop(columns=["cotrecho", "awc_media", "ano_mapbiomas"]).sum()
    print((tot / 1e6).round(3).rename("milhões de ha").to_string())


if __name__ == "__main__":
    main()
