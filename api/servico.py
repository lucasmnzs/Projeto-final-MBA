"""Carrega o modelo final e transforma altas em escore, decisão e explicação (SHAP)."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src import consolidacao as cons
from src import ia_responsavel as iar
from src import modelagem as mod

CAMINHO_MODELO = Path(os.getenv("MODELO_PATH",
                                Path(__file__).resolve().parent / "modelo" / "modelo_reinternacao.joblib"))

RECOMENDACAO_SIM = ("Incluir no acompanhamento pós-alta: ligação de enfermagem em até 72 h, "
                    "revisão de medicação e consulta em até 7 dias.")
RECOMENDACAO_NAO = "Cuidado usual na alta (risco abaixo do limiar de acompanhamento)."
AVISO = ("Escore de priorização para o acompanhamento pós-alta. Não é diagnóstico nem probabilidade "
         "calibrada, e não substitui o julgamento da equipe clínica.")


class AltaForaDoEscopo(ValueError):
    """Alta por óbito ou hospice: o acompanhamento pós-alta não se aplica."""


class ServicoModelo:
    def __init__(self, caminho=CAMINHO_MODELO):
        artefato = mod.carregar_modelo(caminho)
        self.pipeline = artefato["pipeline"]
        self.limiar = artefato["limiar"]
        self.metadados = artefato["metadados"]
        self.num = self.metadados["features_numericas"]
        self.cat = self.metadados["features_categoricas"]
        self.colunas = self.num + self.cat
        self.prep = self.pipeline.named_steps["prep"]
        self.lgbm = self.pipeline.named_steps["modelo"]
        self.nomes_saida = list(self.prep.get_feature_names_out())
        self.fora_escopo = set(cons.codigos_fora_escopo())
        self.descr_ids = {c: cons.ler_secao_ids(c) for c in cons.COLUNAS_ID}

    @property
    def versao(self):
        return self.metadados.get("versao", "desconhecida")

    def _valor_legivel(self, variavel, valor):
        if variavel in self.descr_ids:
            descr = self.descr_ids[variavel].get(int(valor))
            return f"{valor} ({descr})" if descr else str(valor)
        return "não informado" if valor is None else str(valor)

    def prever(self, registros, n_fatores=5):
        """registros: lista de dicts no formato do CSV bruto. Devolve uma lista de dicts."""
        bruto = pd.DataFrame(registros)
        fora = bruto["discharge_disposition_id"].isin(self.fora_escopo)
        if fora.any():
            idx = [int(i) for i in np.flatnonzero(fora)]
            raise AltaForaDoEscopo(
                f"Alta(s) na(s) posição(ões) {idx} com destino de óbito ou hospice "
                f"(códigos {sorted(self.fora_escopo)}): fora do escopo do modelo.")

        X = cons.preparar_para_previsao(bruto)[self.colunas]
        Xt = self.prep.transform(X)
        escores = self.lgbm.predict_proba(Xt)[:, 1]
        # SHAP exato do LightGBM (pred_contrib): a última coluna é o valor base
        contrib = self.lgbm.predict(Xt, pred_contrib=True)[:, :-1]
        por_variavel = iar.shap_por_variavel(contrib, self.nomes_saida, self.colunas)

        resultados = []
        for i, escore in enumerate(escores):
            linha = por_variavel.iloc[i]
            top = linha.reindex(linha.abs().sort_values(ascending=False).index).head(n_fatores)
            fatores = [{
                "variavel": v,
                "descricao": iar.DESCRICOES.get(v, v),
                "valor": self._valor_legivel(v, bruto.iloc[i].get(v)),
                "efeito": "aumenta o risco" if c > 0 else "reduz o risco",
                "contribuicao": round(float(c), 4),
            } for v, c in top.items()]
            acompanhar = bool(escore >= self.limiar)
            resultados.append({
                "id_alta": bruto.iloc[i].get("id_alta"),
                "escore": round(float(escore), 4),
                "limiar": round(float(self.limiar), 4),
                "acompanhar": acompanhar,
                "recomendacao": RECOMENDACAO_SIM if acompanhar else RECOMENDACAO_NAO,
                "principais_fatores": fatores,
                "versao_modelo": self.versao,
            })
        return resultados
