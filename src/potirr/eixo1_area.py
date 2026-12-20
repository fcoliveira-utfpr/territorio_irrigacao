"""Eixo 1: área agricultável de agricultura de sequeiro e de pastagem por ottobacia (GEE).

Filtros do capítulo: altitude > 1.800 m e declividade > 25 graus removidas; APP, UC de proteção
integral, terras indígenas e quilombolas removidas; área irrigada atual separada (AI).
IASR do GPP não é público: substituído pela aptidão agrícola da Embrapa (config.restricoes.iasr).
Também extrai a AWC média por ottobacia (asset da ANA) para a CAD do balanço hídrico.

Pré-requisitos: `earthengine authenticate`; ottobacias do PR e camadas de exclusão enviadas
como assets do GEE (caminhos em ASSETS).
"""
from __future__ import annotations

import ee

ASSETS = {
    "ottobacias": "projects/[CONFIRMAR]/assets/bho2017_otto5k_pr",
    "exclusoes": "projects/[CONFIRMAR]/assets/exclusoes_pr",   # APP + UC PI + TI + quilombos (união)
}


def ultimo_ano(img_lulc: ee.Image) -> int:
    """Último ano disponível no asset MapBiomas (bandas classification_AAAA)."""
    bandas = img_lulc.bandNames().getInfo()
    return max(int(b.split("_")[-1]) for b in bandas if b.startswith("classification_"))


def mascara_aptidao(cfg: dict) -> ee.Image:
    r = cfg["restricoes"]
    dem = ee.ImageCollection(r["dem_gee"]).select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    decl = ee.Terrain.slope(dem)
    apto = dem.lte(r["altitude_max_m"]).And(decl.lte(r["declividade_max_graus"]))
    excl = ee.FeatureCollection(ASSETS["exclusoes"])
    fora_excl = ee.Image(1).paint(excl, 0)
    return apto.And(fora_excl)


def mascara_iasr(cfg: dict, uso: str) -> ee.Image:
    """Aptidão agrícola Embrapa: uso = 'lavoura' ou 'pastagem'."""
    i = cfg["restricoes"]["iasr"]
    if not i.get("usar"):
        return ee.Image(1)
    classes = i[f"classes_aptas_{uso}"]
    apt = ee.Image(i["asset_gee"]).select(0)   # [CONFIRMAR banda e codificação dos grupos]
    return apt.remap(classes, [1] * len(classes), 0).unmask(0)


def areas_por_ottobacia(cfg: dict, escala: int = 30) -> ee.FeatureCollection:
    u = cfg["uso_solo"]
    lulc = ee.Image(u["asset_gee"])
    ano = ultimo_ano(lulc)
    cls = lulc.select(f"classification_{ano}")
    agri = cls.remap(u["classes_agricultura"], [1] * len(u["classes_agricultura"]), 0)
    past = cls.remap(u["classes_pastagem"], [1] * len(u["classes_pastagem"]), 0)
    irrig = ee.Image(u["asset_irrigacao"]).select(f"classification_{ano}").gt(0).unmask(0)  # [CONFIRMAR banda]
    apto = mascara_aptidao(cfg)

    ha = ee.Image.pixelArea().divide(1e4)
    img = ee.Image.cat(
        ha.updateMask(agri.And(apto).And(mascara_iasr(cfg, "lavoura")).And(irrig.Not())).rename("a_agri"),
        ha.updateMask(past.And(apto).And(mascara_iasr(cfg, "pastagem"))).rename("a_past"),
        ha.updateMask(irrig).rename("ai"),
        ha.updateMask(agri).rename("agri_total"),
        ha.updateMask(past).rename("past_total"),
    ).unmask(0)
    otto = ee.FeatureCollection(ASSETS["ottobacias"])
    fc = img.reduceRegions(collection=otto, reducer=ee.Reducer.sum(), scale=escala, tileScale=4)
    awc = ee.Image(cfg["demanda"]["cad"]["asset_gee"]).select(0).rename("awc")   # [CONFIRMAR banda]
    fc = awc.reduceRegions(collection=fc, reducer=ee.Reducer.mean().setOutputs(["awc_media"]),
                           scale=awc.projection().nominalScale(), tileScale=4)
    return fc.map(lambda f: f.set("ano_mapbiomas", ano))


def exportar(cfg: dict, nome: str = "eixo1_areas_pr") -> ee.batch.Task:
    t = ee.batch.Export.table.toDrive(collection=areas_por_ottobacia(cfg), description=nome,
                                      fileFormat="CSV", selectors=None)
    t.start()
    return t
