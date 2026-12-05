"""
IA responsável: explicabilidade (SHAP) e testes de viés.

Usado pelo notebook 03_otimizacao_ia_responsavel.ipynb (Etapa 3) e, na Etapa 4, pela API
(explicação de cada previsão).

  - O SHAP é calculado nas colunas após o one-hot. As funções abaixo somam as contribuições
    de volta para a variável original (ex.: todas as colunas 'insulin_*' viram 'insulin'),
    para que a explicação fale a língua do negócio.
  - Os testes de viés comparam, por grupo (sexo e faixa etária), as métricas que importam
    para a decisão: quem é sinalizado, quantos pacientes de risco são encontrados (recall)
    e quantos acompanhamentos são desperdiçados (taxa de falsos positivos).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------- nomes legíveis
DESCRICOES = {
    "number_inpatient": "Internações no ano anterior",
    "discharge_disposition_id": "Destino da alta",
    "number_emergency": "Idas à emergência no ano anterior",
    "number_outpatient": "Consultas ambulatoriais no ano anterior",
    "time_in_hospital": "Dias de internação",
    "num_medications": "Nº de medicamentos na internação",
    "num_lab_procedures": "Nº de exames laboratoriais",
    "num_procedures": "Nº de procedimentos",
    "age": "Faixa etária",
    "admission_source_id": "Origem da admissão",
    "admission_type_id": "Tipo de admissão",
    "insulin": "Insulina (prescrição e ajuste de dose)",
    "diabetesMed": "Recebe medicação para diabetes",
    "change": "Mudança na medicação do diabetes",
    "A1Cresult": "Resultado da HbA1c",
    "max_glu_serum": "Resultado da glicose sérica",
    "race": "Raça",
    "gender": "Sexo",
}
_MEDICAMENTOS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
for _m in _MEDICAMENTOS:
    DESCRICOES.setdefault(_m, f"Medicamento {_m} (prescrição e ajuste de dose)")

# ---------------------------------------------------------------- grupos
# Faixas etárias a partir do ordinal 0-9 (faixas de 10 anos). Menores de 40 anos são
# poucos (6% da base), então ficam juntos; 80 anos ou mais também.
FAIXAS = {0: "< 40", 1: "< 40", 2: "< 40", 3: "< 40", 4: "40-49", 5: "50-59",
          6: "60-69", 7: "70-79", 8: "80+", 9: "80+"}
ORDEM_FAIXAS = ["< 40", "40-49", "50-59", "60-69", "70-79", "80+"]


def faixa_etaria(age):
    """Converte a idade ordinal (0-9) em faixa etária legível, como categoria ordenada."""
    return pd.Categorical(pd.Series(age).map(FAIXAS), categories=ORDEM_FAIXAS, ordered=True)


# ---------------------------------------------------------------- SHAP por variável
def variavel_original(nome_saida, colunas):
    """Coluna original de uma coluna após o one-hot (o prefixo mais longo que casa)."""
    if nome_saida in colunas:
        return nome_saida
    candidatas = [c for c in colunas if nome_saida.startswith(c + "_")]
    return max(candidatas, key=len) if candidatas else nome_saida


def shap_por_variavel(valores_shap, nomes_saida, colunas):
    """Soma as contribuições SHAP das colunas one-hot de cada variável original.

    valores_shap: matriz (n_linhas x n_colunas_saida). Devolve um DataFrame
    (n_linhas x n_variaveis_originais), na ordem de `colunas`.
    """
    mapa = [variavel_original(n, colunas) for n in nomes_saida]
    df = pd.DataFrame(valores_shap, columns=nomes_saida)
    return df.T.groupby(mapa, sort=False).sum().T.reindex(columns=colunas, fill_value=0.0)


def importancia_shap(shap_var):
    """Importância global: média do |SHAP| por variável original, em ordem decrescente."""
    return shap_var.abs().mean().sort_values(ascending=False)


# ---------------------------------------------------------------- viés
def _taxa_ic(sucessos, total):
    from statsmodels.stats.proportion import proportion_confint  # só para a análise (não na API)
    if total == 0:
        return np.nan, np.nan, np.nan
    li, ls = proportion_confint(sucessos, total, alpha=0.05, method="wilson")
    return sucessos / total, li, ls


def metricas_por_grupo(y, proba, limiar, grupos, min_positivos=30):
    """Métricas de decisão por grupo, com intervalo de confiança de 95% (Wilson).

    - Taxa real: reinternação observada no grupo.
    - % sinalizados: fração do grupo que o modelo manda acompanhar (paridade demográfica).
    - Recall (TPR): dos que reinternaram, quantos o modelo encontrou (igualdade de oportunidade).
    - Taxa de FP (FPR): dos que não reinternaram, quantos foram acompanhados à toa.
    - Precisão: dos sinalizados, quantos de fato reinternaram.
    - AUC: capacidade de ordenar o risco DENTRO do grupo.
    """
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba)
    sinal = proba >= limiar
    grupos = pd.Series(grupos).reset_index(drop=True)
    linhas = []
    for g in [g for g in pd.unique(grupos.dropna())]:
        m = (grupos == g).to_numpy()
        yg, sg, pg = y[m], sinal[m], proba[m]
        pos, neg = int(yg.sum()), int((1 - yg).sum())
        tpr, tpr_li, tpr_ls = _taxa_ic(int((sg & (yg == 1)).sum()), pos)
        fpr, fpr_li, fpr_ls = _taxa_ic(int((sg & (yg == 0)).sum()), neg)
        prec, _, _ = _taxa_ic(int((sg & (yg == 1)).sum()), int(sg.sum()))
        linhas.append({
            "Grupo": g, "Internações": int(m.sum()), "Reinternações": pos,
            "Taxa real": yg.mean(), "% sinalizados": sg.mean(),
            "Recall": tpr, "Recall IC95 inf": tpr_li, "Recall IC95 sup": tpr_ls,
            "Taxa de FP": fpr, "FP IC95 inf": fpr_li, "FP IC95 sup": fpr_ls,
            "Precisão": prec,
            "AUC": roc_auc_score(yg, pg) if pos >= min_positivos and neg > 0 else np.nan,
            "Escore médio": pg.mean(),
        })
    return pd.DataFrame(linhas).set_index("Grupo")


def resumo_disparidade(tabela, referencia=None):
    """Diferenças e razões de cada grupo contra o grupo de referência (o maior, por padrão).

    Regra prática dos 4/5 (EEOC, EUA): razão abaixo de 0,8 em % sinalizados ou recall
    merece investigação. É um sinal de alerta, não uma prova de discriminação.
    """
    if referencia is None:
        referencia = tabela["Internações"].idxmax()
    ref = tabela.loc[referencia]
    out = pd.DataFrame(index=tabela.index)
    out["Razão % sinalizados"] = tabela["% sinalizados"] / ref["% sinalizados"]
    out["Dif. recall (p.p.)"] = (tabela["Recall"] - ref["Recall"]) * 100
    out["Razão recall"] = tabela["Recall"] / ref["Recall"]
    out["Razão recall vs maior"] = tabela["Recall"] / tabela["Recall"].max()
    out["Dif. taxa de FP (p.p.)"] = (tabela["Taxa de FP"] - ref["Taxa de FP"]) * 100
    out["Dif. AUC"] = tabela["AUC"] - ref["AUC"]
    out.attrs["referencia"] = referencia
    return out
