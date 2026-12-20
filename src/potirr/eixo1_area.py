"""Eixo 1: área agricultável de agricultura de sequeiro e de pastagem por ottobacia (GEE).

Filtros do capítulo: altitude > 1.800 m e declividade > 25 graus removidas; APP, UC de proteção
integral, terras indígenas e quilombolas removidas; área irrigada atual separada (AI).
IASR do GPP não é público: substituído pela aptidão agrícola da Embrapa (grupos no config).
Também extrai a AWC média por ottobacia (asset da ANA) para a CAD do balanço hídrico.

Assets criados por scripts/subir_assets_gee.py em projects/fcoliveira/assets/territorio_irrigacao.
Processamento no projeto GEE do config (gee_projeto).
"""
from __future__ import annotations

import ee

PASTA = "projects/fcoliveira/assets/territorio_irrigacao"
ASSETS = {
    "ottobacias": f"{PASTA}/otto_pr",
    "trechos": f"{PASTA}/trechos_pr",
    "nascentes": f"{PASTA}/nascentes_pr",
    "aptidao": f"{PASTA}/aptidao_pr",
    "quilombos": f"{PASTA}/quilombos_pr",
}


BBOX_PR = [-54.7, -26.8, -47.9, -22.4]


def caixa_pr() -> ee.Geometry:
    return ee.Geometry.Rectangle(BBOX_PR)


def iniciar(cfg: dict) -> None:
    ee.Initialize(project=cfg.get("gee_projeto", "fcoliveira"))


def ultimo_ano(img: ee.Image) -> int:
    """Último ano disponível num asset MapBiomas (bandas classification_AAAA)."""
    bandas = img.bandNames().getInfo()
    return max(int(b.split("_")[-1]) for b in bandas if b.startswith("classification_"))


def exclusoes(cfg: dict) -> ee.FeatureCollection:
    """União das áreas excluídas: APP (rios e nascentes), UC de proteção integral, TI, quilombos."""
    r = cfg["restricoes"]
    buf = r["app_buffer_m"]
    app_rio = ee.FeatureCollection(ASSETS["trechos"]).map(lambda f: f.buffer(buf["rio"]))
    app_nasc = ee.FeatureCollection(ASSETS["nascentes"]).map(lambda f: f.buffer(buf["nascente"]))
    wdpa = (ee.FeatureCollection(r["uc_ti_fonte"]).filterBounds(caixa_pr())
            .filter(ee.Filter.eq("ISO3", "BRA")))
    uc_pi = wdpa.filter(ee.Filter.inList("DESIG", r["uc_pi_desig"]))
    ti = wdpa.filter(ee.Filter.inList("DESIG", r["ti_desig"]))
    quil = ee.FeatureCollection(ASSETS["quilombos"])
    return ee.FeatureCollection([app_rio, app_nasc, uc_pi, ti, quil]).flatten()


def mascara_fisica(cfg: dict) -> ee.Image:
    """1 onde altitude, declividade e exclusões permitem uso agrícola."""
    r = cfg["restricoes"]
    dem = ee.ImageCollection(r["dem_gee"]).select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    decl = ee.Terrain.slope(dem)
    apto = dem.lte(r["altitude_max_m"]).And(decl.lte(r["declividade_max_graus"]))
    fora_excl = ee.Image(1).paint(exclusoes(cfg), 0)
    return apto.And(fora_excl)


def mascara_iasr(cfg: dict, uso: str) -> ee.Image:
    """Aptidão agrícola Embrapa: uso = 'lavoura' ou 'pastagem'."""
    i = cfg["restricoes"]["iasr"]
    if not i.get("usar"):
        return ee.Image(1)
    classes = i[f"classes_aptas_{uso}"]
    grupo = ee.FeatureCollection(ASSETS["aptidao"]).reduceToImage(["grupo"], ee.Reducer.first())
    return grupo.remap(classes, [1] * len(classes), 0).unmask(0)


def awc_imagem(cfg: dict) -> ee.Image:
    c = cfg["demanda"]["cad"]
    fc = (ee.FeatureCollection(c["asset_gee"]).filterBounds(caixa_pr())
          .filter(ee.Filter.notNull([c["campo"]])))
    return fc.reduceToImage([c["campo"]], ee.Reducer.first()).rename("awc")


def areas_por_ottobacia(cfg: dict, escala: int = 30, otto=None) -> ee.FeatureCollection:
    u = cfg["uso_solo"]
    lulc = ee.Image(u["asset_gee"])
    ano = ultimo_ano(lulc)
    cls = lulc.select(f"classification_{ano}")
    agri = cls.remap(u["classes_agricultura"], [1] * len(u["classes_agricultura"]), 0)
    past = cls.remap(u["classes_pastagem"], [1] * len(u["classes_pastagem"]), 0)
    irr = ee.Image(u["asset_irrigacao"])
    irrig = irr.select(f"classification_{u.get('ano_irrigacao', ultimo_ano(irr))}").gt(0).unmask(0)
    fis = mascara_fisica(cfg)

    ha = ee.Image.pixelArea().divide(1e4)
    img = ee.Image.cat(
        ha.updateMask(agri.And(fis).And(mascara_iasr(cfg, "lavoura")).And(irrig.Not())).rename("a_agri"),
        ha.updateMask(past.And(fis).And(mascara_iasr(cfg, "pastagem"))).rename("a_past"),
        ha.updateMask(irrig).rename("ai"),
        ha.updateMask(agri).rename("agri_total"),
        ha.updateMask(past).rename("past_total"),
        awc_imagem(cfg).multiply(ha),          # soma ponderada por área -> média depois
        ha.updateMask(awc_imagem(cfg).mask()).rename("ha_awc"),
    ).unmask(0)
    otto = ee.FeatureCollection(ASSETS["ottobacias"]) if otto is None else otto
    fc = img.reduceRegions(collection=otto, reducer=ee.Reducer.sum(), scale=escala, tileScale=8)

    def finalizar(f):
        ha_awc = ee.Number(f.get("ha_awc"))
        media = ee.Algorithms.If(ha_awc.gt(0), ee.Number(f.get("awc")).divide(ha_awc), None)
        return f.set({"awc_media": media, "ano_mapbiomas": ano}).setGeometry(None)

    return fc.map(finalizar)


def exportar(cfg: dict, nome: str = "eixo1_areas_pr") -> ee.batch.Task:
    """Exporta a tabela para o Google Drive (pasta territorio_irrigacao)."""
    t = ee.batch.Export.table.toDrive(collection=areas_por_ottobacia(cfg), description=nome,
                                      folder="territorio_irrigacao", fileFormat="CSV")
    t.start()
    return t
