"""Sensibilidade do C2 aos trechos de reservatório de usinas (braços de Itaipu e demais UHE).

O balanço da ANA atribui a todos os trechos de um reservatório a Q95 da barragem, inclusive aos braços
alagados dos afluentes rotulados como estaduais (em Itaipu, 5.404 m3/s). Cenários:
  C2   como no artigo
  S1   reservatórios tratados como federais (100% da Q95)
  S2   braços estaduais com a Q95 natural do próprio afluente (Q95 de montante + área local x vazão
       específica mediana dos trechos livres que deságuam no reservatório)
  S3   todo o reservatório com a Q95 do afluente
Uso: python scripts/analise_bracos_reservatorio.py  -> resultados/bracos_reservatorio.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from potirr.modelo import Modelo
from rodar_cenarios import ler
cfg=yaml.safe_load((R/"config.yaml").read_text())
m=Modelo(cfg, ler("eixo1","eixo1_areas_ottobacia.csv"), ler("eixo2_dist","eixo2_demanda_ottobacia.parquet"))
h=cfg["demanda"]["horas_dia"]; ea=cfg["demanda"]["ea"]; rede=cfg["oferta"].get("regra_rede","consistente")
qu=m.qu_culturas(m.etc("p80"),ea,h); a_int,qu_int,a_exp,qu_exp=m.areas_e_qu(qu,sucessao=True)
def run(disp):
    r=m.alocar(disp,a_int,qu_int,a_exp,qu_exp,rede=rede); return r["aaii"][:,0]+r["aaie"][:,0]
nm=m.df["nmres"].fillna("").astype(str).str.strip().to_numpy()
area=m.df["area_pr"].to_numpy(float); dren=m.acc(area)
livre=~m.res
jus=m._jus; seq=m._seq_rev[::-1]
spec=np.where(livre&(dren>0), m.q95/np.where(dren>0,dren,1), np.nan)
med_estado=np.nanmedian(spec[livre])
# vazão específica das entradas de cada reservatório (trechos livres que deságuam nele)
ent={}
for i in np.flatnonzero(livre):
    j=jus[i]
    if not np.isnan(j) and m.res[int(j)]: ent.setdefault(nm[int(j)],[]).append(spec[i])
qs={k:np.nanmedian(v) for k,v in ent.items()}
def qnat(alvo):
    q=m.q95.copy(); q[alvo]=0.0
    for i in seq:                       # cabeceira -> foz
        if alvo[i]: q[i]+=area[i]*qs.get(nm[i],med_estado)
        j=jus[i]
        if not np.isnan(j) and alvo[int(j)]: q[int(j)]+=q[i]
    return q
F=m.fracao(0.5)
cap=(a_int+a_exp)
out={}
out["C2 (artigo)"]=run(F*m.q95)
out["S1 reservatórios federais (100%)"]=run(np.where(m.res,1.0,F)*m.q95)
arm=m.res&~m.fed
out["S2 braços estaduais com Q95 do afluente"]=run(F*qnat(arm))
out["S3 todo reservatório com Q95 do afluente"]=run(F*qnat(m.res))
base=out["C2 (artigo)"]
for k,a in out.items():
    print(f"{k:45s} {a.sum()/1e6:.3f} Mha  res {a[m.res].sum()/1e3:6.1f} kha  braços est {a[arm].sum()/1e3:6.1f} kha  Δ {(a.sum()-base.sum())/1e3:+6.1f} kha")
print("terra irrigável nos reservatórios kha:", cap[m.res].sum()/1e3, " C2/terra:", base[m.res].sum()/cap[m.res].sum())
print("C2 fora de reservatórios kha:", base[~m.res].sum()/1e3)
it=nm=="UHE Itaipu"
for k,a in out.items(): print(" Itaipu",k[:3],round(a[it].sum()/1e3,1))
print("q específica entradas (L/s/km2):",{k:round(v*1000*100,1) for k,v in qs.items()})
pd.DataFrame([{"cenario":k,"area_Mha":a.sum()/1e6,"reservatorios_kha":a[m.res].sum()/1e3,
               "bracos_estaduais_kha":a[arm].sum()/1e3,"itaipu_kha":a[it].sum()/1e3}
              for k,a in out.items()]).to_csv(R/"resultados"/"bracos_reservatorio.csv",index=False)
