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
  eixo1_area.py        área agricultável por ottobacia (Google Earth Engine)
  clima.py             chuva e ETo via brdwgd
tests/                 testes com rede e clima sintéticos
```

## Dados

Os arquivos de dados (recortes para o PR) ficam nos [Releases](https://github.com/fcoliveira-utfpr/territorio_irrigacao/releases), não no repositório. Fontes e licenças estão listadas nas notas de cada release.

## Ambiente

```bash
pip install brdwgd earthengine-api geopandas pyogrio pyyaml pytest
earthengine authenticate
pytest -q tests
```
