# Pendências

## Parâmetros sem valor publicado no Cap. 7

O relatório "Análise Territorial para a Agricultura Irrigada no Brasil" (MDR, FAO e GPP/Esalq) não foi localizado. Os parâmetros abaixo foram fixados com fontes substitutas e entram na análise de Sobol.

| Parâmetro | Valor base | Fonte | Faixa no Sobol |
|---|---|---|---|
| Kc e duração das fases | FAO-56 (Allen et al., 1998), 4 fases | config.yaml | Kc x 0,9 a 1,1 |
| Profundidade efetiva das raízes | soja 50, milho 50, trigo 40, feijão 30, cana 80 cm | Bernardo et al. (2019) [CONFIRMAR página] | via CAD x 0,7 a 1,3 |
| Limiar de ISNA | 0,55 | ZARC | 0,45 a 0,65 |
| Estatística da ETc de projeto | P80 entre anos (replicação usa a média) | Este trabalho | P50 a P90 |
| Ea | 0,80 | Definido pelo autor | 0,70 a 0,90 |
| T | 21 h (18 h como sensibilidade) | Definido pelo autor | 16 a 24 h |
| Fração da Q95 outorgável | 50% (C2) | Manual de outorga do PR [CONFIRMAR] | 0,3 a 1,0 |
| Fração do excedente reservável | 0,10 (C4) | Este trabalho | 0 a 0,3 |

## Diferença em relação ao Cap. 7

Para o PR, o Cap. 7 publica AAII 3,59 e AAIE 0,28 milhões de ha. A replicação (R0) chega a 1,32 milhões de ha. As unidades e a forma das equações foram conferidas. A decomposição (scripts/analises_revisao.py, Tabela 3 do artigo) mostra que as culturas do capítulo mudam o resultado em 1,6% e a retirada de todas as restrições de terra em 10%. Sem acumular a nova demanda na rede, a replicação chega a 2,59 (terra restrita) e 3,26 milhões de ha (terra bruta). A diferença está no eixo da água, que o capítulo não publica por ottobacia.

## Em aberto
- Critério da ANA nos rios federais resolvido: 100% da Q95 natural (Res. ANA 236/2024, Anexo I), adotado em C2. Falta representar a Q95 mensal e o balanço mensal das bacias acima de 50.000 km² (art. 20 e Anexo III) e a operação dos reservatórios.
- Área irrigada do PR no Atlas Irrigação da ANA (2021): 255.485 ha segundo fonte secundária, confirmar no Atlas.
- Dados do livro do Cap. 7 (ano, organizadores, editora), SUDERHSA (2006), Ramalho Filho e Beek (1995), área do estado.
- Autores, afiliações, financiamento, CRediT e declaração de uso de IA no artigo.
- Limite de palavras da Agricultural Water Management (resumo com 292 palavras, corpo com cerca de 8.800).
- Exportar o manuscrito para DOCX (pandoc não instalado).
- Confirmar a página de Bernardo et al. (2019) para as raízes e o critério de 50% da Q95 do PR.
- Separar trigo e feijão no espaço (hoje ponderados pela PAM municipal).
