# Surface-water irrigation potential of Paraná State, Brazil

Code and data for the article **"Surface-water irrigation potential of Paraná State, Brazil, under water allocation rules, crop succession and ENSO variability"** (Oliveira et al., in preparation).

How much cropland and pasture in Paraná could be irrigated with river water under the allocation rules in force? The model answers this for each of the **13,850 ottobasins** of the state (ANA BHO 2017, 5k level). It follows the three axes of the national assessment of irrigation potential (Dourado Neto et al., 2022): arable land, crop water demand and water availability. It then extends them with:

- **Crop succession.** The model uses soybean followed by off-season maize and other systems inferred from MapBiomas, not single crops.
- **Probabilistic design demand.** The design demand is the 80th percentile ETc from a dekadal water balance on 65 years of BR-DWGD gridded weather.
- **Supply scenarios.** They cover the annual, monthly and ENSO-phase Q95, and the Q95 ratios are regionalized from 155 CAMELS-BR gauges.
- **Allocation rules in force.** State rivers get 50% of the Q95 and federal rivers 100% (ANA Resolution 236/2024).
- **Network-consistent allocation.** New withdrawals never overcommit a downstream reach, and a linear-programming maximum gives the upper limit (HiGHS).
- **Sobol sensitivity analysis.** Ten parameters are varied, and a second run holds the allocation policy fixed.

<p align="center">
  <img src="figuras/en/fig15_mapas_cenarios.png" width="85%" alt="Additional irrigable area by ottobasin in four supply scenarios">
</p>

## Main results

| | Additional irrigable area |
|---|---|
| Rules in force (C2), proportional sharing | **0.56 Mha** (0.35 intensification + 0.21 expansion) |
| Rules in force, linear-programming maximum | **0.75 Mha** |
| C2 plus storage of 10% of the wet-season surplus (C4) | 0.73 Mha |
| C2 with 90% uncertainty range (agronomic parameters and Q95 error) | 0.45 to 0.73 Mha |

- Crop succession and the P80 design demand raise the design unit flow from 0.74 to 0.88 L s⁻¹ ha⁻¹.
- The node-by-node allocation rule overcommits about one fifth of the ottobasins.
- Storage or monthly permits raise the potential by about 30%, more than raising the state fraction from 50% to 70% of the Q95.
- Storage and allocation fraction explain 71% of the variance in irrigable area.
- One quarter of the potential lies on hydropower reservoirs and one sixth on federal rivers.

## Figures of the article

The English figures are in [`figuras/en/`](figuras/en/) and the Portuguese ones in [`figuras/`](figuras/).

| Article | File | Content |
|---|---|---|
| Fig. 1 | `fig16_qu_sistema.png` | Design unit flow: mean crop ETc vs P80 ETc of succession systems |
| Fig. 2 | `fig14_cenarios_oferta.png` | Additional irrigable area by supply scenario |
| Fig. 3 | `fig15_mapas_cenarios.png` | Maps of the potential in C1, C2, C3 and C5 |
| Fig. 4 | `fig20_mes_limitante.png` | Month of largest commitment (C5) |
| Fig. 5 | `fig17_enso.png` | Design unit flow and supply by ENSO phase |
| Fig. 6 | `fig18_sustentabilidade.png` | Commitment levels and pasture vigour |
| Fig. 7 | `fig19_sobol.png` | Sobol indices, ten parameters |
| Fig. 8 | `fig21_sobol_politica_fixa.png` | Sobol indices with the policy fixed at C2 |

## Repository layout

```
config.yaml              parameters and data sources
src/potirr/              model package
  eixo1_area.py          axis 1: arable land by ottobasin (30 m grid)
  demanda.py, zarc.py    dekadal water balance, ISNA and ZARC sowing windows
  eixo2.py, clima.py     axis 2: design ETc by crop (mean, percentiles, ENSO phases, months)
  enso.py                ONI (NOAA CPC) and ENSO phases
  oferta.py              axis 3: regionalized flow ratios and supply scenarios C1 to C5
  modelo.py              succession systems, network allocation and pasture vigour
  rede_bho.py            upstream-to-downstream accumulation on the BHO network
  potencial.py           commitment level and additional irrigable area
  dados.py               download and cache of the release files
scripts/                 data preparation, runs, analyses and figures
tests/                   tests with synthetic network and climate
figuras/                 figures (Portuguese), figuras/en/ (English)
```

## Data

The input clips for Paraná and the results by ottobasin are in release [**dados-v1**](https://github.com/fcoliveira-utfpr/territorio_irrigacao/releases/tag/dados-v1), not in the repository. The code downloads each file the first time it is needed, checks its sha256 and caches it in `~/.cache/potirr`. The sources and licences are listed in the release notes. The inputs are:

- MapBiomas Collection 11;
- BR-DWGD;
- the ANA BHO 2017 and water balance;
- CAMELS-BR;
- ZARC;
- IBGE PAM;
- CNUC and FUNAI protected areas.

## Reproducing the results

```bash
pip install brdwgd geopandas pyogrio rasterio "affine<3" matplotlib pyyaml pytest scipy
pip install SALib==1.4.8 --no-deps        # keeps the installed numpy
pytest -q tests

python scripts/rodar_eixo1.py              # axis 1, ~5 min
python scripts/rodar_eixo2.py              # axis 2 (downloads BR-DWGD climate the first time)
python scripts/rodar_cenarios.py           # supply scenarios C1 to C5, F and ENSO
python scripts/analises_revisao.py         # linear-programming maximum and federal reaches, ~15 s
python scripts/analise_reservacao.py       # storage scenario in volume (C4, C4-state)
python scripts/analise_bracos_reservatorio.py   # sensitivity to hydropower reservoir arms
python scripts/rodar_sobol.py 1024         # Sobol, 10 parameters, ~3 min
python scripts/rodar_sobol.py 1024 fixa    # policy fixed at C2, ~2 min
python scripts/rodar_sobol.py 1024 fixa q95   # policy fixed, with a Q95 multiplier
python scripts/validar_vazoes.py CAMELS_DIR   # cross-validation of flow ratios, ~4 min
python scripts/figuras_dados.py && python scripts/figuras_eixo1.py && python scripts/figuras_eixo2.py
python scripts/figuras_eixo3.py && python scripts/figuras_cenarios.py
```

Outputs are written to `resultados/`. To regenerate the Google Earth Engine clips (MapBiomas, DEM, AWC), run `pip install earthengine-api`, then `earthengine authenticate`, then `scripts/preparar_rasters_gee.py`.

## Main settings (`config.yaml`)

- **`oferta.regra_rede`:** `consistente` (default) limits each ottobasin by the most committed reach downstream; `cap7` applies the node-by-node rule of the national assessment.
- **`oferta.fracao_federal`:** the allocable fraction of the Q95 on federal reaches (default 1.0). The scenario fractions apply to state reaches only.
- **`demanda`:** Ea, daily operation time, ISNA threshold, design percentile and crop parameters.

## Citation

> Oliveira FC et al. Surface-water irrigation potential of Paraná State, Brazil, under water allocation rules, crop succession and ENSO variability. In preparation.

The national assessment that the method follows:

> Dourado Neto D et al. (2022) In: Paolinelli A, Dourado Neto D, Mantovani EC (eds) *Agricultura irrigada no Brasil: políticas públicas*. ESALQ; ABID, Piracicaba; Viçosa. https://doi.org/10.11606/9786587391212
