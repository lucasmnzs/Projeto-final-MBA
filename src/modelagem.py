"""
Modelagem: features, split por paciente, pipelines, métricas e impacto financeiro.

Usado pelo notebook 02_modelagem.ipynb (Etapa 2) e reaproveitado na otimização (Etapa 3)
e na API (Etapa 4), para que todos usem exatamente as mesmas regras.

Decisões (ver README):
  - diag_1/2/3 (agrupados) e number_diagnoses ficam FORA do modelo: a codificação CID
    normalmente só é concluída depois da alta, e o modelo é usado NA alta.
  - patient_nbr só agrupa o split (o mesmo paciente nunca está no treino e no teste).
  - Todo pré-processamento fica dentro do Pipeline, ajustado só no treino.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import consolidacao as cons

SEMENTE = 42
ALVO = cons.ALVO
GRUPO = cons.GRUPO

# ---------------------------------------------------------------- features
FORA_DO_MODELO = ["diag_1_grupo", "diag_2_grupo", "diag_3_grupo", "number_diagnoses"]

NUMERICAS = [
    "age",                 # ordinal 0-9
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
]


def separar_features(df):
    """Devolve (numéricas, categóricas) presentes na base, já sem as colunas fora do modelo."""
    excluir = set(FORA_DO_MODELO) | {ALVO, GRUPO}
    categoricas = [c for c in df.columns if c not in excluir and c not in NUMERICAS]
    return list(NUMERICAS), categoricas


def preparar_xy(df):
    """X (só features do modelo), y (alvo) e grupos (paciente)."""
    num, cat = separar_features(df)
    return df[num + cat], df[ALVO].astype(int), df[GRUPO]


# ---------------------------------------------------------------- split
def dividir_treino_teste(df, frac_teste=0.2, semente=SEMENTE):
    """Split estratificado e agrupado por paciente (um fold de StratifiedGroupKFold).

    Nenhum paciente aparece nos dois lados; a taxa positiva fica parecida nos dois.
    """
    n_splits = round(1 / frac_teste)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=semente)
    idx_treino, idx_teste = next(sgkf.split(df, df[ALVO], df[GRUPO]))
    return df.iloc[idx_treino].reset_index(drop=True), df.iloc[idx_teste].reset_index(drop=True)


def validacao_cruzada(n_splits=5, semente=SEMENTE):
    """Validação cruzada estratificada e agrupada por paciente (usar também no Optuna)."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=semente)


# ---------------------------------------------------------------- pipelines
def preprocessador(num, cat, escalonar=True):
    """One-hot nas categóricas (categorias raras agrupadas) e, opcionalmente, padronização."""
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                        sparse_output=False)
    return ColumnTransformer(
        [("num", StandardScaler() if escalonar else "passthrough", num),
         ("cat", ohe, cat)],
        verbose_feature_names_out=False,
    )


def criar_modelos(num, cat, semente=SEMENTE):
    """Os modelos comparados na Etapa 2, cada um no seu Pipeline.

    Todos usam peso de classe 'balanced' (a classe positiva tem ~11%), para que o
    limiar padrão de 0,5 já produza um recall razoável. O limiar final é escolhido
    pelo custo, não pelo 0,5.
    """
    return {
        "Dummy (taxa base)": Pipeline([
            ("prep", preprocessador(num, cat)),
            ("modelo", DummyClassifier(strategy="prior")),
        ]),
        "Regressão logística": Pipeline([
            ("prep", preprocessador(num, cat)),
            ("modelo", LogisticRegression(class_weight="balanced", C=0.1, max_iter=3000)),
        ]),
        "Árvore de decisão": Pipeline([
            ("prep", preprocessador(num, cat, escalonar=False)),
            ("modelo", DecisionTreeClassifier(class_weight="balanced", max_depth=6,
                                              min_samples_leaf=200, random_state=semente)),
        ]),
        "LightGBM": criar_lgbm(num, cat, semente=semente),
    }


# Hiperparâmetros do LightGBM da Etapa 2 (antes do Optuna)
PARAMS_LGBM_BASE = dict(n_estimators=400, learning_rate=0.03, num_leaves=31,
                        min_child_samples=100, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.7, reg_lambda=1.0)


def lgbm(params=None, semente=SEMENTE):
    """LGBMClassifier com peso de classe 'balanced' e os hiperparâmetros dados."""
    params = {**PARAMS_LGBM_BASE, **(params or {})}
    return LGBMClassifier(**params, class_weight="balanced", random_state=semente,
                          n_jobs=-1, verbose=-1)


def criar_lgbm(num, cat, params=None, semente=SEMENTE):
    """Pipeline completo do LightGBM (one-hot sem padronização + modelo)."""
    return Pipeline([
        ("prep", preprocessador(num, cat, escalonar=False)),
        ("modelo", lgbm(params, semente)),
    ])


# ---------------------------------------------------------------- persistência
def salvar_modelo(caminho, pipeline, limiar, metadados=None):
    """Salva o pipeline treinado e o limiar de decisão num único arquivo (joblib)."""
    import joblib
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "limiar": float(limiar), "metadados": metadados or {}},
                caminho, compress=3)
    return caminho


def carregar_modelo(caminho):
    """Carrega o dicionário salvo por salvar_modelo: pipeline, limiar e metadados."""
    import joblib
    return joblib.load(caminho)


# ---------------------------------------------------------------- métricas
def metricas(y, proba, limiar=0.5):
    """Métricas de classificação: as de ranking usam a probabilidade; as demais, o limiar."""
    pred = (proba >= limiar).astype(int)
    return {
        "AUC-ROC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
        "Recall": recall_score(y, pred, zero_division=0),
        "Precisão": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "Acurácia": accuracy_score(y, pred),
        "% sinalizados": pred.mean(),
    }


# ---------------------------------------------------------------- impacto financeiro
@dataclass(frozen=True)
class Premissas:
    """Premissas de negócio (US$). Todas são parâmetros: ver análise de sensibilidade.

    custo_reinternacao: custo médio de uma reinternação em 30 dias.
        AHRQ/HCUP Statistical Brief #278 (dados de 2018): US$ 15.200.
    eficacia: fração das reinternações evitadas entre os pacientes acompanhados.
        Leppin et al. (2014), JAMA Intern Med, meta-análise de 42 ensaios:
        RR = 0,82 (IC 95% 0,73-0,91), ou seja, 18% de redução.
    custo_acompanhamento: custo por paciente de UM acompanhamento pós-alta de 30 dias
        (ligações de enfermagem, revisão de medicação, consulta precoce): US$ 450.
        Estimativa conservadora: Gardner et al. (2014), US$ 298 no Care Transitions
        Intervention; CMS (PFS 2026), US$ 220-299 pela gestão da transição de 30 dias
        (CPT 99495/99496); Kripalani et al. (2019), US$ 381 com enfermeiro coordenador.
    """
    custo_reinternacao: float = 15_200.0
    eficacia: float = 0.18
    custo_acompanhamento: float = 450.0

    @property
    def valor_por_acerto(self):
        """Economia esperada ao acompanhar um paciente que de fato reinternaria."""
        return self.eficacia * self.custo_reinternacao

    @property
    def probabilidade_equilibrio(self):
        """Risco a partir do qual acompanhar um paciente se paga (com probabilidade calibrada)."""
        return self.custo_acompanhamento / self.valor_por_acerto


def impacto(y, sinalizado, premissas=Premissas()):
    """Converte a decisão do modelo em dinheiro, frente a NÃO ter programa de acompanhamento.

    Acompanha os sinalizados. Ganho = reinternações evitadas entre os verdadeiros positivos;
    custo = acompanhamento de todos os sinalizados (VP + FP). Os falsos negativos são
    reinternações que continuam acontecendo (custo de oportunidade).
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(sinalizado).astype(bool)
    vp, fp = int((y & s).sum()), int((~y & s).sum())
    fn = int((y & ~s).sum())
    evitadas = vp * premissas.eficacia
    economia = evitadas * premissas.custo_reinternacao
    custo = (vp + fp) * premissas.custo_acompanhamento
    return {
        "Acompanhados": vp + fp,
        "VP": vp, "FP": fp, "FN": fn,
        "Reinternações evitadas": evitadas,
        "Economia bruta (US$)": economia,
        "Custo do acompanhamento (US$)": custo,
        "Resultado líquido (US$)": economia - custo,
        "Líquido por 1.000 altas (US$)": (economia - custo) / len(y) * 1000,
        "ROI": (economia - custo) / custo if custo else np.nan,
    }


def curva_valor(y, proba, premissas=Premissas(), limiares=None):
    """Resultado líquido para uma grade de limiares (para escolher o limiar pelo custo)."""
    if limiares is None:
        limiares = np.round(np.arange(0.05, 0.951, 0.01), 2)
    linhas = []
    for t in limiares:
        r = impacto(y, proba >= t, premissas)
        linhas.append({"limiar": t, "% acompanhados": r["Acompanhados"] / len(y),
                       "recall": r["VP"] / max(1, np.sum(y)),
                       "resultado": r["Resultado líquido (US$)"]})
    return pd.DataFrame(linhas)


def limiar_otimo(y, proba, premissas=Premissas()):
    """Limiar que maximiza o resultado líquido (escolher em previsões fora da amostra do TREINO)."""
    curva = curva_valor(y, proba, premissas)
    return float(curva.loc[curva["resultado"].idxmax(), "limiar"])
