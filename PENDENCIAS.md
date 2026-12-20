# Pendências da replicação do Cap. 7

## Parâmetros não publicados no capítulo

O estudo de origem é "Análise Territorial para a Agricultura Irrigada no Brasil" (MDR, FAO e GPP/Esalq). O PDF não foi localizado.

| Parâmetro | Valor provisório (config.yaml) | Fonte substituta | Tratamento |
|---|---|---|---|
| Limiar de ISNA | 0,55 | ZARC vigente (safra 2025/26) por cultura | Sobol |
| ETc de projeto | maior ETc média no período crítico | Texto do capítulo ("extrapolação da ETc") | Fixo |
| Ea | 0,80 | Definido pelo autor | Sobol |
| T (h/dia) | 21 | [CONFIRMAR] | Sobol |
| CAD | AWC x raiz | Asset ANA projects/fcoliveira/assets/AWC_br | Média por ottobacia |
| IASR | aptidão Embrapa | Aptidão agrícola das terras (Embrapa) | Rodar com e sem |

## Formas de contornar
1. Pedir o relatório ou os parâmetros aos autores (Durval Dourado Neto, Gerd Sparovek, GPP/Esalq).
2. Procurar o relatório nos sites do MIDR, da FAO Brasil e da Esalq.
3. Usar as áreas publicadas do capítulo para o PR (AAII 3.587.194 ha; AAIE 275.333 ha) como alvo de calibração dos parâmetros incertos, e declarar isso no artigo.
4. Rodar o Sobol sobre esses parâmetros e mostrar quanto cada um muda a área irrigável.

## Dados ainda a obter
- BHO 2017 do PR com Q95 por trecho (ANA)
- Usos consuntivos 2030 por município e setor (ANA), distribuídos entre as ottobacias
- ID do asset da Col. 11 do MapBiomas e da camada de irrigação no GEE
- Camadas de exclusão: APP (CAR/SICAR), UC de proteção integral (CNUC), TI (FUNAI), quilombos (INCRA)
- Áreas municipais das 5 culturas (SIDRA 5457), para ponderar a qu média
- Ciclo, Kc e janelas de semeadura do ZARC para o PR
