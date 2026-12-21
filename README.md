# territorio_irrigacao

Potencial de irrigação com água superficial no Paraná por ottobacia (BHO 2017), replicando o método do Capítulo 7 de *Agricultura irrigada no Brasil: políticas públicas* (Dourado Neto et al., GPP/Esalq), com dados do MapBiomas, BR-DWGD, ZARC e ANA.

## Estrutura

```
config.yaml            parâmetros e fontes de dados
src/potirr/
  rede_bho.py          acumulação de montante para jusante na rede BHO
  potencial.py         nível de comprometimento e área adicional irrigável (eq. 1 a 4)
  demanda.py           balanço hídrico decendial, ISNA e vazão unitária de projeto
  zarc.py              janelas de semeadura por município (tábua de risco ZARC)
  eixo1_area.py        área agricultável por ottobacia (grade de 30 m, processamento local)
  eixo2.py             ETc de projeto (média, percentis, fases ENSO, meses) por cultura e ottobacia
  enso.py              ONI (NOAA CPC) e fases El Niño, neutra e La Niña
  oferta.py            regionalização das razões de vazão do CAMELS-BR e cenários de oferta C1 a C5
  modelo.py            sistemas de sucessão, alocação na rede (regra do Cap. 7 ou coerente) e vigor da pastagem
  clima.py             chuva e ETo via brdwgd
  dados.py             download dos arquivos do Release (cache em ~/.cache/potirr)
scripts/
  preparar_recortes.py     recortes do PR das bases nacionais (ANA, Embrapa, ZARC, IBGE)
  preparar_rasters_gee.py  rasters e vetores do GEE por consulta interativa (MapBiomas Col. 11, DEM, AWC)
  preparar_protegidas.py   CNUC e FUNAI
  preparar_vazoes_camels.py razões de vazão por estação a partir do CAMELS-BR v1.2
  rodar_eixo1.py           Eixo 1, grava resultados/eixo1_areas_ottobacia.csv
  rodar_eixo2.py           Eixo 2, grava resultados/eixo2_qu_ottobacia.csv e eixo2_demanda_ottobacia.parquet
  rodar_eixo3.py           Eixo 3 na forma do Cap. 7 (frações da Q95)
  rodar_cenarios.py        replicação (R0 a R2), cenários de oferta (C1 a C5), frações e ENSO
  rodar_sobol.py           análise de sensibilidade de Sobol (10 parâmetros, N = 1024; "fixa" fixa a política em C2)
  analises_revisao.py      decomposição da diferença para o Cap. 7, máximo por programação linear, rios federais
  validar_vazoes.py        validação cruzada das razões de vazão e bootstrap das razões do ENSO (CAMELS-BR)
  figuras_dados.py         figuras dos dados de entrada (figuras/dados/)
  figuras_eixo1.py, figuras_eixo2.py, figuras_eixo3.py, figuras_cenarios.py   figuras dos resultados (figuras/)
tests/                 testes com rede e clima sintéticos
```

## Dados

Todos os dados de entrada (recortes para o PR) e os resultados por ottobacia ficam no Release [dados-v1](https://github.com/fcoliveira-utfpr/territorio_irrigacao/releases/tag/dados-v1), não no repositório. O código baixa cada arquivo na primeira vez que precisa dele, confere o sha256 e guarda em `~/.cache/potirr` (pode ser apagado a qualquer momento). Fontes e licenças estão nas notas do release.

```bash
python scripts/rodar_eixo1.py      # ~5 min
python scripts/rodar_eixo2.py      # clima do BR-DWGD na primeira vez
python scripts/rodar_cenarios.py   # poucos minutos
python scripts/rodar_sobol.py 1024 # ~3 min
python scripts/rodar_sobol.py 1024 fixa      # política fixa em C2, ~2 min
python scripts/analises_revisao.py           # ~15 s
python scripts/validar_vazoes.py PASTA_CAMELS  # séries diárias do CAMELS-BR (Zenodo), ~4 min
python scripts/figuras_dados.py && python scripts/figuras_eixo1.py && python scripts/figuras_eixo2.py
python scripts/figuras_eixo3.py && python scripts/figuras_cenarios.py
```

A alocação padrão é coerente na rede: o fator de redução de cada ottobacia é o menor entre ela e todas as ottobacias a jusante, de modo que a irrigação adicional não leva nenhuma ottobacia acima de 100% de comprometimento (as que passam de 100% já estão assim só com os usos atuais). Para usar a regra do Cap. 7, defina `oferta.regra_rede: cap7` no config.yaml. Os cenários R0 a R2 sempre usam a regra do Cap. 7. A regra coerente é proporcional (todas as ottobacias a montante de um nó limitante são reduzidas pelo mesmo fator); `scripts/analises_revisao.py` calcula também o máximo viável por programação linear (HiGHS), que limita o potencial por cima (C2: 0,56 a 0,75 milhões de ha).

Nos trechos de domínio da União (`dedominial` = Federal no balanço da ANA) a vazão outorgável é 100% da Q95 (Resolução ANA nº 236/2024, art. 2º, V, e Anexo I); a fração de C2, C4, C5, das fases do ENSO, dos cenários F e do Sobol vale só para os trechos estaduais. Ajuste em `oferta.fracao_federal` no config.yaml.

## Ambiente

```bash
pip install brdwgd geopandas pyogrio rasterio "affine<3" matplotlib pyyaml pytest scipy
pip install SALib==1.4.8 --no-deps   # evita a troca do numpy
# só para regenerar os recortes do GEE: pip install earthengine-api && earthengine authenticate
pytest -q tests
```
