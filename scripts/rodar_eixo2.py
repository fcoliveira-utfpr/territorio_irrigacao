"""Roda o Eixo 2 (demanda) por ottobacia.

Grava resultados/eixo2_qu_ottobacia.csv (replicação: ETc média e qu por cultura) e
resultados/eixo2_demanda_ottobacia.parquet (todas as variantes de ETc de projeto: média, percentis,
fases do ENSO, meses, multiplicadores de CAD e limiares de ISNA).

Uso: python scripts/rodar_eixo2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from potirr import eixo2  # noqa: E402


def main():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text())
    pts = eixo2.ottobacias(cfg)
    print(f"ottobacias: {len(pts)}; municípios: {pts.geocodigo.nunique()}", flush=True)
    r = eixo2.calcular(cfg, pts)
    saida = RAIZ / "resultados" / "eixo2_qu_ottobacia.csv"
    saida.parent.mkdir(exist_ok=True)
    cols = (["cotrecho", "geocodigo", "lat", "lon", "area_ha", "awc", "awc_sem_dado"]
            + [f"{p}_{c}" for c in cfg["culturas"] for p in ("cad", "etc", "qu", "janela_zarc")]
            + ["qu_media"])
    r[cols].to_csv(saida, index=False, float_format="%.5g")
    print(f"gravado {saida.relative_to(RAIZ)}")
    etc = [c for c in r.columns if c.startswith("etc_") and c.count("_") >= 3]
    r[["cotrecho", "geocodigo", "awc"] + etc].to_parquet(saida.with_name("eixo2_demanda_ottobacia.parquet"))
    print(r[[f"qu_{c}" for c in cfg["culturas"]] + ["qu_media"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
