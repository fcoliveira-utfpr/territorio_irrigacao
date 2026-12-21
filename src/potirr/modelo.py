"""Motor dos cenários de área adicional irrigável (Cap. 7, eq. 1 a 4, com os incrementos do projeto).

Entradas por ottobacia (cotrecho):
  Eixo 1  áreas por sistema (a_cana, a_soja_2s, a_soja_1s, a_temp_2s, a_temp_1s, a_outras), a_agri_g12,
          mosaico (a_mos_lav, a_mos_past), pastagem por vigor e a_past;
  Eixo 2  ETc de projeto por cultura em todas as variantes (média, percentis, ENSO, meses, CAD, limiar);
  ANA     Q95 e retirada acumulada dos usos consuntivos de 2020 (dem_acm), topologia BHO 2017;
  oferta  razões de vazão regionalizadas do CAMELS-BR (Q7,10, Q95 mensal, período úmido, ENSO).

Vazão unitária do sistema de produção (incremento 1, sucessão):
  cana                 cana
  soja com 2ª safra    w2 max(soja, milho) + (1 - w2) max(soja, trigo)
  soja sem 2ª safra    soja
  outras temp. com 2ª  w2 max(feijão, milho) + (1 - w2) max(feijão, trigo)
  outras temp. sem 2ª  média PAM de milho, feijão e trigo
  demais lavouras      média PAM das 5 culturas
w2 = área de milho / (milho + trigo) na PAM 2025 do município. A qu da ottobacia é a média dessas
qu ponderada pela área de cada sistema; a expansão sobre pastagem usa a mesma composição (ou a média
PAM das 5 culturas, sem lavoura na ottobacia). Na replicação, qu = média PAM das 5 culturas (Cap. 7).
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from . import dados, eixo2, oferta
from .rede_bho import Acumulador, ordem_topologica

CULTURAS = ("soja", "milho", "trigo", "feijao", "cana")
SISTEMAS = ("a_cana", "a_soja_2s", "a_soja_1s", "a_temp_2s", "a_temp_1s", "a_outras")


class Modelo:
    def __init__(self, cfg: dict, e1: pd.DataFrame, e2: pd.DataFrame):
        o = cfg["oferta"]
        self.cfg = cfg
        bal = gpd.read_file(dados.caminho(o["arquivo_balanco"]), layer=o["camada_balanco"],
                            columns=["cotrecho", "disp_q95", "dem_acm", "dedominial", "nmres"], ignore_geometry=True)
        bal["cotrecho"] = pd.to_numeric(bal["cotrecho"]).astype("int64")
        bal = bal.drop_duplicates("cotrecho")
        top = gpd.read_file(dados.caminho(o["arquivo_topologia"]), columns=["cotrecho", "nutrjus"],
                            ignore_geometry=True)
        top["cotrecho"] = pd.to_numeric(top["cotrecho"]).astype("int64")
        top["nutrjus"] = pd.to_numeric(top["nutrjus"], errors="coerce").fillna(0).astype("int64")
        pts = eixo2.ottobacias(cfg)[["cotrecho", "lat", "lon", "geocodigo"]]
        df = (e1.merge(bal, on="cotrecho", how="left")
                .merge(top.drop_duplicates("cotrecho"), on="cotrecho", how="left")
                .merge(pts, on="cotrecho", how="left"))
        df["nutrjus"] = df["nutrjus"].fillna(0).astype("int64")
        self.df = df.reset_index(drop=True)
        self.n = len(df)
        self.q95 = df["disp_q95"].fillna(0.0).to_numpy()
        self.dem_usos = df["dem_acm"].fillna(0.0).to_numpy()
        self.fed = (df["dedominial"] == "Federal").to_numpy()          # trecho de domínio da União
        self.res = df["nmres"].fillna("").astype(str).str.strip().ne("").to_numpy()   # reservatório
        self.fracao_federal = float(o.get("fracao_federal", 1.0))
        self.acc = Acumulador(df["cotrecho"], df["nutrjus"])
        seq, jus = ordem_topologica(df["cotrecho"], df["nutrjus"])
        self._seq_rev = seq[::-1]                       # da foz para as cabeceiras
        self._jus = jus

        # ETc por cultura alinhada às ottobacias
        e2 = e2.set_index("cotrecho").reindex(df["cotrecho"])
        self.e2 = e2.reset_index(drop=True)
        sens = cfg["demanda"]["sensibilidade"]
        self.mults = np.asarray(sens["cad_mult"], float)
        self.lims = np.asarray(sens["isna_limiares"], float)
        self.percs = np.asarray(sens["percentis"], float)
        self.kb = int(np.argmin(np.abs(self.mults - 1.0)))
        self.lb = int(np.argmin(np.abs(self.lims - cfg["demanda"]["isna_critico"])))

        # pesos PAM por município
        w = eixo2.pesos_pam(CULTURAS).reindex(df["geocodigo"].to_numpy()).fillna(0.0).to_numpy()
        tot = w.sum(axis=1, keepdims=True)
        est = eixo2.pesos_pam(CULTURAS).sum().to_numpy()
        self.w_all = np.where(tot > 0, w / np.where(tot > 0, tot, 1), est / est.sum())
        mt = w[:, [1, 2]].sum(axis=1)
        self.w2 = np.where(mt > 0, w[:, 1] / np.where(mt > 0, mt, 1), est[1] / est[[1, 2]].sum())
        wt = w[:, [1, 2, 3]]
        st = wt.sum(axis=1, keepdims=True)
        self.w_temp = np.where(st > 0, wt / np.where(st > 0, st, 1), est[[1, 2, 3]] / est[[1, 2, 3]].sum())

        # oferta regionalizada
        est_q = pd.read_csv(dados.caminho("vazoes"))
        self.r = oferta.regionalizar(est_q, df["lat"].to_numpy(), df["lon"].to_numpy())

    # ------------------------------------------------------------------ demanda
    def etc(self, estat: str = "p80", k: float | None = None, l: float | None = None,
            fase: str | None = None, mensal: bool = False) -> np.ndarray:
        """ETc de projeto (mm/dia) por cultura: (n, 5) ou (n, 5, 12) se mensal.

        estat: 'media' ou 'p50', 'p80', 'p90' ou um percentil contínuo ('p72.5', interpolado).
        k: multiplicador de CAD e l: limiar de ISNA (interpolação linear entre os níveis calculados).
        """
        e = self.e2
        if mensal:
            tipo = "media" if estat == "media" else "p80"
            return np.stack([e[[f"etc_{c}_mensal_{tipo}_m{m:02d}" for m in range(1, 13)]].to_numpy(float)
                             for c in CULTURAS], axis=1)
        if fase is not None:
            tipo = "media" if estat == "media" else "p80"
            return np.stack([e[f"etc_{c}_enso_{tipo}_{fase}"].to_numpy(float) for c in CULTURAS], axis=1)
        k = 1.0 if k is None else k
        l = self.lims[self.lb] if l is None else l
        ik, fk = _interp(self.mults, k)
        il, fl = _interp(self.lims, l)

        def grade(nome):     # nome(i, j) -> coluna
            out = 0.0
            for di, wk in ((0, 1 - fk), (1, fk)):
                for dj, wl in ((0, 1 - fl), (1, fl)):
                    if wk * wl > 0:
                        out = out + wk * wl * e[nome(ik + di, il + dj)].to_numpy(float)
            return out

        cols = []
        for c in CULTURAS:
            if estat == "media":
                cols.append(grade(lambda i, j: f"etc_{c}_media_k{i}_l{j}"))
            else:
                q = float(estat[1:])
                iq, fq = _interp(self.percs, q)
                a = grade(lambda i, j: f"etc_{c}_p{int(self.percs[iq])}_k{i}_l{j}")
                b = grade(lambda i, j: f"etc_{c}_p{int(self.percs[min(iq + 1, len(self.percs) - 1)])}_k{i}_l{j}")
                cols.append((1 - fq) * a + fq * b)
        return np.stack(cols, axis=1)

    def qu_culturas(self, etc: np.ndarray, ea: float, horas: float, kc_mult: float = 1.0) -> np.ndarray:
        """qu (m3 s-1 ha-1) = ETc 10 / (Ea T 3600)."""
        q = kc_mult * etc * 10.0 / (ea * horas * 3600.0)
        return np.nan_to_num(q, nan=np.nanmedian(q))

    def qu_sistemas(self, qu: np.ndarray) -> dict:
        """qu de cada sistema; qu: (n, 5) ou (n, 5, 12)."""
        so, mi, tr, fe, ca = (qu[:, i] for i in range(5))
        ex = (slice(None),) + (None,) * (qu.ndim - 2)
        w2 = self.w2[ex]
        wt = self.w_temp[(slice(None), slice(None)) + (None,) * (qu.ndim - 2)]
        wa = self.w_all[(slice(None), slice(None)) + (None,) * (qu.ndim - 2)]
        return {
            "a_cana": ca,
            "a_soja_2s": w2 * np.maximum(so, mi) + (1 - w2) * np.maximum(so, tr),
            "a_soja_1s": so,
            "a_temp_2s": w2 * np.maximum(fe, mi) + (1 - w2) * np.maximum(fe, tr),
            "a_temp_1s": (wt * qu[:, [1, 2, 3]]).sum(axis=1),
            "a_outras": (wa * qu).sum(axis=1),
        }

    def areas_e_qu(self, qu: np.ndarray, sucessao: bool = True, iasr: str = "g123", mosaico: str = "fora"):
        """(a_int, qu_int, a_exp, qu_exp). mosaico: 'fora', 'lavoura' ou 'pastagem'."""
        d = self.df
        ex = (slice(None),) + (None,) * (qu.ndim - 2)
        qu_pam = (self.w_all[(slice(None), slice(None)) + (None,) * (qu.ndim - 2)] * qu).sum(axis=1)
        fator = 1.0
        if iasr == "g12":
            fator = (d["a_agri_g12"] / d["a_agri"].where(d["a_agri"] > 0)).fillna(0).to_numpy()
        if sucessao:
            qs = self.qu_sistemas(qu)
            a = {s: d[s].to_numpy() * fator for s in SISTEMAS}
            num = sum(a[s][ex] * qs[s] for s in SISTEMAS)
            a_int = sum(a.values())
            qu_int = np.where(a_int[ex] > 0, num / np.where(a_int[ex] > 0, a_int[ex], 1), qu_pam)
        else:
            a_int = d["a_agri"].to_numpy() * fator
            qu_int = qu_pam
        a_exp = d["a_past"].to_numpy().astype(float)
        if mosaico == "lavoura":
            am = d["a_mos_lav"].to_numpy()
            qu_int = np.where((a_int + am)[ex] > 0,
                              (a_int[ex] * qu_int + am[ex] * qu_pam) / np.where((a_int + am)[ex] > 0, (a_int + am)[ex], 1),
                              qu_pam)
            a_int = a_int + am
        elif mosaico == "pastagem":
            a_exp = a_exp + d["a_mos_past"].to_numpy()
        qu_exp = np.where(a_int[ex] > 0, qu_int, qu_pam)
        return a_int, qu_int, a_exp, qu_exp

    # ------------------------------------------------------------------ alocação
    def fracao(self, fr_estadual: float, fr_federal: float | None = None) -> np.ndarray:
        """Fração outorgável da Q95 por ottobacia: estadual nos trechos do PR, federal (ANA) nos da União."""
        ff = self.fracao_federal if fr_federal is None else fr_federal
        return np.where(self.fed, ff, fr_estadual)

    def _min_jusante(self, f: np.ndarray) -> np.ndarray:
        """f*_i = min(f_i, f*_jus(i)): o menor fator entre a ottobacia e todas as de jusante."""
        out = f.copy()
        for i in self._seq_rev:
            j = self._jus[i]
            if not np.isnan(j):
                np.minimum(out[i], out[int(j)], out=out[i])
        return out

    def _fator(self, area, qu, disp, rede: str):
        """Fração irrigável da área potencial (eq. 3 e 4); na regra 'consistente', limitada também
        pelo comprometimento de todos os trechos de jusante, o que garante NC <= 100% em toda a rede."""
        nc = _nc(self.acc(area * qu), disp)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(nc >= 100.0, 100.0 / nc, 1.0)
        f = np.nan_to_num(f, nan=0.0, posinf=0.0)
        if rede == "consistente":
            f = self._min_jusante(f)
        return f, nc

    def alocar(self, disp_t: np.ndarray, a_int, qu_int, a_exp, qu_exp, reduzir: bool = False,
               rede: str = "cap7") -> dict:
        """Eq. 2 a 4 do Cap. 7 em colunas (meses ou amostras).

        disp_t, qu_int, qu_exp: (n, M); a_int, a_exp: (n,) ou (n, M).
        reduzir=True (cenário mensal): a área irrigável é a menor entre os meses.
        rede: 'cap7' aplica a eq. 3 trecho a trecho (como no capítulo); 'consistente' limita cada
        ottobacia pelo maior comprometimento a jusante.
        """
        disp_t = _col(disp_t)
        qu_int, qu_exp = _col(qu_int), _col(qu_exp)
        M = max(disp_t.shape[1], qu_int.shape[1])
        disp_t = np.broadcast_to(disp_t, (self.n, M))
        qu_int = np.broadcast_to(qu_int, (self.n, M))
        qu_exp = np.broadcast_to(qu_exp, (self.n, M))
        a_int = np.broadcast_to(_col(a_int), (self.n, M))
        a_exp = np.broadcast_to(_col(a_exp), (self.n, M))
        disp_r = np.clip(disp_t - self.dem_usos[:, None], 0.0, None)

        f_int, nc_int = self._fator(a_int, qu_int, disp_r, rede)
        aaii = a_int * f_int
        if reduzir:
            aaii = np.broadcast_to(aaii.min(axis=1, keepdims=True), aaii.shape)
        disp_r2 = np.clip(disp_r - self.acc(aaii * qu_int), 0.0, None)
        f_exp, nc_exp = self._fator(a_exp, qu_exp, disp_r2, rede)
        aaie = a_exp * f_exp
        if reduzir:
            aaie = np.broadcast_to(aaie.min(axis=1, keepdims=True), aaie.shape)
        uso_novo = self.acc(aaii * qu_int + aaie * qu_exp)
        with np.errstate(divide="ignore", invalid="ignore"):
            nc_final = np.where(disp_t > 0, 100 * (self.dem_usos[:, None] + uso_novo) / disp_t, np.nan)
            remanescente = np.where(self.q95[:, None] > 0,
                                    (self.q95[:, None] - self.dem_usos[:, None] - uso_novo) / self.q95[:, None], np.nan)
        if reduzir:
            return {"aaii": aaii[:, 0], "aaie": aaie[:, 0], "nc_int": nc_int.max(axis=1),
                    "nc_final": np.nanmax(nc_final, axis=1), "remanescente": np.nanmin(remanescente, axis=1),
                    "disp_r": disp_r.min(axis=1), "mes_limitante": nc_int.argmax(axis=1) + 1}
        return {"aaii": aaii, "aaie": aaie, "nc_int": nc_int, "nc_final": nc_final,
                "remanescente": remanescente, "disp_r": disp_r}

    def vigor(self, aaie: np.ndarray) -> pd.DataFrame:
        """Expansão alocada primeiro na pastagem de vigor baixo, depois médio e alto."""
        resto = np.asarray(aaie, float).copy()
        out = {}
        for v in (1, 2, 3):
            a = self.df[f"a_past_v{v}"].to_numpy()
            out[f"aaie_v{v}"] = np.minimum(resto, a)
            resto -= out[f"aaie_v{v}"]
        out["aaie_sem_vigor"] = resto
        return pd.DataFrame(out)


def _interp(niveis: np.ndarray, x: float):
    x = float(np.clip(x, niveis[0], niveis[-1]))
    i = int(np.clip(np.searchsorted(niveis, x) - 1, 0, len(niveis) - 2))
    f = (x - niveis[i]) / (niveis[i + 1] - niveis[i])
    return i, float(f)


def _col(a):
    a = np.asarray(a, float)
    return a[:, None] if a.ndim == 1 else a


def _nc(dem, disp):
    with np.errstate(divide="ignore", invalid="ignore"):
        nc = 100.0 * dem / disp
    return np.where(disp > 0, nc, np.where(dem > 0, np.inf, 0.0))


def _ax(area, nc):
    with np.errstate(divide="ignore", invalid="ignore"):
        ax = np.where(nc >= 100.0, area * 100.0 / nc, area)
    return np.nan_to_num(ax, nan=0.0, posinf=0.0)
