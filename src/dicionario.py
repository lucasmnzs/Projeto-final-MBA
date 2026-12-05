"""
Gera docs/dicionario_dados.txt a partir da base consolidada e das descrições abaixo.

Uso (a partir da raiz do projeto, depois de rodar src.consolidacao):
    python -m src.dicionario

Fontes das descrições: UCI Machine Learning Repository (Diabetes 130-US Hospitals for
Years 1999-2008), Strack et al. (2014), Tabela 1, e o arquivo IDS_mapping.csv.
"""

import textwrap

import pandas as pd

from src import consolidacao as cons

CAMINHO_TXT = cons.RAIZ / "docs" / "dicionario_dados.txt"

MEDICAMENTOS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
DESC_MED = ("Medicamento para diabetes ({nome}): se foi prescrito e se a dose mudou durante a "
            "internação. No = não prescrito; Steady = dose mantida; Up = dose aumentada; "
            "Down = dose reduzida.")
TRAT_MED = "Mantida como está (categórica). Nenhum ausente."

# coluna: (descrição, tratamento aplicado)
COLUNAS = {
    "race": ("Raça do paciente, como registrada no prontuário.",
             "Ausentes ('?', 2,2%) viram 'Desconhecido'."),
    "gender": ("Sexo do paciente.",
               "'Unknown/Invalid' (3 linhas) vira 'Desconhecido'. Usada também nos testes de viés (Etapa 3)."),
    "age": ("Faixa etária do paciente, em intervalos de 10 anos ([0-10) a [90-100)).",
            "Codificada como ordinal: 0 = [0-10), 1 = [10-20), ..., 9 = [90-100). Usada também nos testes de viés por faixa etária (Etapa 3)."),
    "admission_type_id": ("Tipo de admissão (código). 1 Emergency, 2 Urgent, 3 Elective, 4 Newborn, "
                          "7 Trauma Center. Descrições em data/raw/IDS_mapping.csv.",
                          "Código tratado como categoria (texto). Códigos 5 Not Available, 6 NULL e "
                          "8 Not Mapped viram 'Desconhecido'."),
    "discharge_disposition_id": ("Destino do paciente na alta (código), ex.: 1 alta para casa, "
                                 "3 transferido para SNF, 6 casa com home care, 22 reabilitação. "
                                 "Descrições em data/raw/IDS_mapping.csv.",
                                 "Internações com códigos de óbito ou hospice (11, 13, 14, 19, 20, 21) "
                                 "são REMOVIDAS (fora do escopo). Código tratado como categoria; "
                                 "18 NULL, 25 Not Mapped e 26 Unknown/Invalid viram 'Desconhecido'."),
    "admission_source_id": ("Origem da admissão (código), ex.: 1 encaminhamento médico, "
                            "7 pronto-socorro, 4 transferência de hospital. Descrições em "
                            "data/raw/IDS_mapping.csv.",
                            "Código tratado como categoria; 9 e 15 Not Available, 17 NULL, "
                            "20 Not Mapped e 21 Unknown/Invalid viram 'Desconhecido'."),
    "time_in_hospital": ("Dias entre a admissão e a alta (1 a 14).",
                         "Mantida como numérica. Outliers mantidos (valores plausíveis)."),
    "num_lab_procedures": ("Número de exames laboratoriais realizados durante a internação.",
                           "Mantida como numérica. Outliers mantidos."),
    "num_procedures": ("Número de procedimentos (exceto exames laboratoriais) na internação.",
                       "Mantida como numérica."),
    "num_medications": ("Número de medicamentos distintos (nomes genéricos) administrados na internação.",
                        "Mantida como numérica. Outliers mantidos."),
    "number_outpatient": ("Número de consultas ambulatoriais do paciente no ano anterior à internação.",
                          "Mantida como numérica. Muito assimétrica; outliers mantidos (carregam sinal)."),
    "number_emergency": ("Número de atendimentos de emergência do paciente no ano anterior à internação.",
                         "Mantida como numérica. Muito assimétrica; outliers mantidos (carregam sinal)."),
    "number_inpatient": ("Número de internações do paciente no ano anterior à internação.",
                         "Mantida como numérica. Variável mais associada ao alvo; outliers mantidos."),
    "number_diagnoses": ("Número de diagnósticos registrados no sistema para a internação.",
                         "Mantida como numérica na base (usada no EDA)."
                         " FORA DO MODELO (Etapa 2): a codificação CID só é concluída depois da alta, e o modelo é usado na alta."),
    "max_glu_serum": ("Resultado da glicose sérica, se o exame foi feito: >200, >300, Norm (normal) "
                      "ou None (exame não realizado).",
                      "'None' NÃO é ausente: significa exame não realizado e é mantido como categoria."),
    "A1Cresult": ("Resultado da HbA1c, se o exame foi feito: >8 (acima de 8%), >7 (entre 7% e 8%), "
                  "Norm (abaixo de 7%) ou None (exame não realizado).",
                  "'None' NÃO é ausente: significa exame não realizado e é mantido como categoria. "
                  "Base do teste de hipótese da Entrega 1."),
    "change": ("Indica se houve mudança na medicação para diabetes (dose ou princípio ativo). "
               "Ch = houve mudança; No = não houve.",
               "Mantida como categórica."),
    "diabetesMed": ("Indica se algum medicamento para diabetes foi prescrito (Yes/No).",
                    "Mantida como categórica."),
    "diag_1_grupo": ("Grupo do diagnóstico principal: capítulo do CID-9 do código original diag_1, "
                     "com diabetes (250.xx) separado. Códigos V e E têm grupos próprios.",
                     "Criada a partir de diag_1 (texto). Ausentes viram 'Desconhecido'. A coluna "
                     "original diag_1 sai da base."
                     " FORA DO MODELO (Etapa 2): a codificação CID só é concluída depois da alta, e o modelo é usado na alta."),
    "diag_2_grupo": ("Grupo do diagnóstico secundário (diag_2), mesmo agrupamento de diag_1_grupo.",
                     "Criada a partir de diag_2. Ausentes viram 'Desconhecido'."
                     " FORA DO MODELO (Etapa 2): a codificação CID só é concluída depois da alta, e o modelo é usado na alta."),
    "diag_3_grupo": ("Grupo do diagnóstico secundário adicional (diag_3), mesmo agrupamento de "
                     "diag_1_grupo.",
                     "Criada a partir de diag_3. Ausentes viram 'Desconhecido'."
                     " FORA DO MODELO (Etapa 2): a codificação CID só é concluída depois da alta, e o modelo é usado na alta."),
    "patient_nbr": ("Identificador único do paciente.",
                    "NÃO é feature. Fica na base só para dividir treino/teste por paciente "
                    "(GroupShuffleSplit / StratifiedGroupKFold)."),
    "target_30d": ("ALVO. 1 se o paciente foi reinternado em menos de 30 dias após a alta "
                   "(readmitted = '<30'); 0 caso contrário ('>30' ou 'NO').",
                   "Criada a partir de readmitted. Taxa positiva na base consolidada: 11,39%."),
}
for med in MEDICAMENTOS:
    COLUNAS[med] = (DESC_MED.format(nome=med), TRAT_MED)

REMOVIDAS = [
    ("encounter_id", "Identificador único da internação.",
     "Identificador: não tem valor preditivo e poderia vazar ordem temporal."),
    ("readmitted", "Dias até a reinternação: '<30', '>30' ou 'NO'.",
     "Origem do alvo (coluna espelho). Substituída por target_30d."),
    ("weight", "Peso do paciente, em faixas de 25 libras.",
     "Apenas 3,1% preenchida (abaixo do limiar de 95%)."),
    ("payer_code", "Fonte pagadora (ex.: Medicare, Blue Cross, particular).",
     "60,4% preenchida (abaixo do limiar de 95%)."),
    ("medical_specialty", "Especialidade do médico responsável pela admissão.",
     "50,9% preenchida (abaixo do limiar de 95%)."),
    ("examide", "Medicamento para diabetes (examide).", "Constante: 'No' em todas as linhas."),
    ("citoglipton", "Medicamento para diabetes (citoglipton).", "Constante: 'No' em todas as linhas."),
    ("diag_1, diag_2, diag_3", "Códigos CID-9 do diagnóstico principal e dos secundários "
     "(mais de 700 valores únicos cada).",
     "Substituídas por diag_1_grupo, diag_2_grupo e diag_3_grupo (capítulos do CID-9)."),
]


def valores_possiveis(serie, limite=12):
    if pd.api.types.is_numeric_dtype(serie) and serie.nunique() > limite:
        return f"{serie.min()} a {serie.max()} (mediana {serie.median():g})"
    contagem = serie.value_counts()
    itens = [f"{v} ({100 * n / len(serie):.1f}%)" for v, n in contagem.head(limite).items()]
    extra = f" ... (+{contagem.size - limite} categorias)" if contagem.size > limite else ""
    return ", ".join(itens) + extra


def tipo(col, serie):
    if col == cons.ALVO:
        return "binária (alvo)"
    if col == cons.GRUPO:
        return "identificador (grupo)"
    if col == "age":
        return "ordinal (inteiro 0-9)"
    if pd.api.types.is_numeric_dtype(serie):
        return "numérica (inteiro)"
    return f"categórica ({serie.nunique()} categorias)"


def bloco(rotulo, texto, largura=100):
    return textwrap.fill(texto, width=largura, initial_indent=f"  {rotulo:<12}",
                         subsequent_indent=" " * 14)


def gerar(df):
    linhas = [
        "DICIONÁRIO DE DADOS: previsão de reinternação em até 30 dias",
        "=" * 100,
        "Base: Diabetes 130-US Hospitals for Years 1999-2008 (UCI Machine Learning Repository,",
        "      Strack et al., 2014, licença CC BY 4.0). 130 hospitais dos EUA, pacientes diabéticos.",
        "Arquivo descrito: data/processed/base_consolidada.parquet (gerado por src/consolidacao.py)",
        f"Formato: {len(df):,} internações x {df.shape[1]} colunas "
        f"({df.shape[1] - 2} features + patient_nbr + target_30d). Sem valores ausentes.",
        "Unidade de análise: a internação. Escopo: sem altas por óbito ou hospice.",
        "Fontes das descrições: UCI, Strack et al. (2014, Tabela 1) e data/raw/IDS_mapping.csv.",
        "Convenção: 'Desconhecido' = dado ausente ('?') ou código que significa 'sem informação'.",
        "",
        "1. COLUNAS DA BASE CONSOLIDADA",
        "-" * 100,
    ]
    for col in df.columns:
        desc, trat = COLUNAS[col]
        linhas += [
            "",
            col,
            bloco("Tipo:", tipo(col, df[col])),
            bloco("Descrição:", desc),
            bloco("Valores:", valores_possiveis(df[col])),
            bloco("Tratamento:", trat),
        ]
    linhas += ["", "", "2. COLUNAS REMOVIDAS DA BASE BRUTA", "-" * 100]
    for col, desc, motivo in REMOVIDAS:
        linhas += ["", col, bloco("Descrição:", desc), bloco("Motivo:", motivo)]
    linhas += ["", "", "3. LINHAS REMOVIDAS", "-" * 100, "",
               textwrap.fill("2.423 internações (2,4%) com alta por óbito ou hospice "
                             "(discharge_disposition_id 11, 13, 14, 19, 20, 21): o acompanhamento "
                             "pós-alta não se aplica a elas, e a taxa de reinternação nelas é de 1,8%.",
                             width=100), ""]
    return "\n".join(linhas)


def main():
    df = pd.read_parquet(cons.CAMINHO_SAIDA)
    faltando = set(df.columns) - set(COLUNAS)
    if faltando:
        raise ValueError(f"Colunas sem descrição no dicionário: {sorted(faltando)}")
    CAMINHO_TXT.parent.mkdir(parents=True, exist_ok=True)
    CAMINHO_TXT.write_text(gerar(df), encoding="utf-8")
    print(f"Dicionário salvo em: {CAMINHO_TXT.relative_to(cons.RAIZ)} ({df.shape[1]} colunas descritas)")


if __name__ == "__main__":
    main()
