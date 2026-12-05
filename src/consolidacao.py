"""
Consolidação da base: transforma os arquivos brutos na base pronta para o ML.

Base: Diabetes 130-US Hospitals for Years 1999-2008 (UCI, Strack et al., 2014).

Uso (a partir da raiz do projeto):
    python -m src.consolidacao

Entrada:  data/raw/diabetic_data.csv e data/raw/IDS_mapping.csv
Saída:    data/processed/base_consolidada.parquet

Regras (decididas na Entrega 0, ver README):
  1. Só "?" é ausente. "None" em A1Cresult e max_glu_serum = exame não realizado (categoria).
  2. Remove internações com alta por óbito ou hospice (fora do escopo do acompanhamento pós-alta).
  3. Cria o alvo target_30d (1 se readmitted == "<30").
  4. Remove encounter_id, readmitted, colunas com menos de 95% de preenchimento e colunas constantes.
     patient_nbr fica na base APENAS para o split por paciente (não é feature).
  5. Ausentes e códigos "NULL", "Not Available", "Not Mapped", "Unknown/Invalid" viram "Desconhecido".
  6. diag_1 a diag_3 são agrupados em capítulos do CID-9 (diabetes 250.xx separado).
  7. age vira ordinal (0 = [0-10) ... 9 = [90-100)); colunas *_id viram categorias (texto).

O script é determinístico: rodar duas vezes gera exatamente o mesmo arquivo.
"""

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "raw" / "diabetic_data.csv"
CAMINHO_IDS = RAIZ / "data" / "raw" / "IDS_mapping.csv"
CAMINHO_SAIDA = RAIZ / "data" / "processed" / "base_consolidada.parquet"

ALVO_BRUTO = "readmitted"
CLASSE_POSITIVA = "<30"
ALVO = "target_30d"
GRUPO = "patient_nbr"  # usada só para agrupar o split treino/teste
LIMIAR_PREENCHIMENTO = 0.95
DESCONHECIDO = "Desconhecido"

COLUNAS_ID = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
COLUNAS_DIAG = ["diag_1", "diag_2", "diag_3"]
# "unknown/invalid" (e não só "unknown"), para não capturar o código 21 "Expired, place unknown"
PALAVRAS_AUSENTE = ("null", "not available", "not mapped", "unknown/invalid")
PALAVRAS_FORA_ESCOPO = ("expired", "hospice")

FAIXAS_IDADE = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
                "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]

# Capítulos do CID-9-CM (intervalos numéricos inclusivos). Diabetes (250.xx) é tratado à parte.
CAPITULOS_CID9 = [
    (1, 139, "Infecciosas"),
    (140, 239, "Neoplasias"),
    (240, 279, "Endócrinas e metabólicas"),
    (280, 289, "Sangue"),
    (290, 319, "Mentais"),
    (320, 389, "Sistema nervoso"),
    (390, 459, "Circulatório"),
    (460, 519, "Respiratório"),
    (520, 579, "Digestivo"),
    (580, 629, "Geniturinário"),
    (630, 679, "Gravidez e parto"),
    (680, 709, "Pele"),
    (710, 739, "Osteomuscular"),
    (740, 759, "Congênitas"),
    (760, 779, "Perinatais"),
    (780, 799, "Sintomas e mal definidos"),
    (800, 999, "Lesões e envenenamentos"),
]


# ---------------------------------------------------------------- leitura
def ler_dados(caminho=CAMINHO_DADOS):
    """Lê o CSV bruto. Só '?' vira ausente; diagnósticos são lidos como texto."""
    return pd.read_csv(
        caminho,
        na_values=["?"],
        keep_default_na=False,
        dtype={c: str for c in COLUNAS_DIAG},
        low_memory=False,
    )


def ler_secao_ids(secao, caminho=CAMINHO_IDS):
    """Devolve {código: descrição} de uma seção do IDS_mapping.csv (o arquivo tem 3 tabelas)."""
    codigos, dentro = {}, False
    for linha in Path(caminho).read_text(encoding="utf-8", errors="ignore").splitlines():
        partes = linha.split(",", 1)
        cabecalho = partes[0].strip()
        if cabecalho in COLUNAS_ID:
            dentro = cabecalho == secao
            continue
        if dentro and len(partes) == 2 and cabecalho.isdigit():
            codigos[int(cabecalho)] = partes[1].strip().strip('"')
    return codigos


def codigos_com_palavras(secao, palavras, caminho=CAMINHO_IDS):
    """Códigos de uma seção cuja descrição contém alguma das palavras (sem diferenciar maiúsculas)."""
    return sorted(c for c, d in ler_secao_ids(secao, caminho).items()
                  if any(p in d.lower() for p in palavras))


# ---------------------------------------------------------------- regras
def remover_fora_escopo(df, caminho_ids=CAMINHO_IDS):
    """Remove internações com alta por óbito ou hospice."""
    codigos = codigos_com_palavras("discharge_disposition_id", PALAVRAS_FORA_ESCOPO, caminho_ids)
    return df[~df["discharge_disposition_id"].isin(codigos)].copy()


def criar_alvo(df):
    """target_30d = 1 se a reinternação ocorreu em menos de 30 dias."""
    df = df.copy()
    df[ALVO] = (df[ALVO_BRUTO] == CLASSE_POSITIVA).astype("int8")
    return df


def colunas_baixo_preenchimento(df, limiar=LIMIAR_PREENCHIMENTO):
    """Colunas com fração de preenchimento abaixo do limiar."""
    preenchimento = 1 - df.isna().mean()
    return preenchimento[preenchimento < limiar].index.tolist()


def colunas_constantes(df):
    """Colunas com um único valor (ignorando ausentes)."""
    return [c for c in df.columns if df[c].nunique(dropna=True) <= 1]


def remover_colunas(df, limiar=LIMIAR_PREENCHIMENTO):
    """Remove identificador, alvo bruto, colunas pouco preenchidas e constantes.

    Os critérios de preenchimento e constância são medidos na base recebida
    (já sem óbito/hospice). patient_nbr é mantida para o split por paciente.
    """
    remover = ["encounter_id", ALVO_BRUTO]
    remover += colunas_baixo_preenchimento(df, limiar)
    remover += colunas_constantes(df)
    remover = [c for c in dict.fromkeys(remover) if c != ALVO]
    return df.drop(columns=remover)


def agrupar_cid9(codigo):
    """Converte um código CID-9 (texto) em capítulo. Diabetes (250.xx) vira categoria própria."""
    if codigo is None or pd.isna(codigo) or str(codigo).strip() == "":
        return DESCONHECIDO
    codigo = str(codigo).strip().upper()
    if codigo.startswith("V"):
        return "Códigos V (fatores de saúde)"
    if codigo.startswith("E"):
        return "Códigos E (causas externas)"
    try:
        valor = float(codigo)
    except ValueError:
        return DESCONHECIDO
    if 250 <= valor < 251:
        return "Diabetes"
    for inicio, fim, nome in CAPITULOS_CID9:
        if inicio <= int(valor) <= fim:
            return nome
    return DESCONHECIDO


def agrupar_diagnosticos(df):
    """Substitui diag_1 a diag_3 por diag_1_grupo a diag_3_grupo (capítulos do CID-9)."""
    df = df.copy()
    for col in COLUNAS_DIAG:
        if col in df.columns:
            df[f"{col}_grupo"] = df[col].map(agrupar_cid9)
    return df.drop(columns=[c for c in COLUNAS_DIAG if c in df.columns])


def tratar_ids(df, caminho_ids=CAMINHO_IDS):
    """Colunas *_id viram texto; códigos que significam 'sem informação' viram 'Desconhecido'."""
    df = df.copy()
    for col in COLUNAS_ID:
        ausentes = codigos_com_palavras(col, PALAVRAS_AUSENTE, caminho_ids)
        texto = df[col].astype(int).astype(str)
        df[col] = texto.where(~df[col].isin(ausentes), DESCONHECIDO)
    return df


def tratar_ausentes(df):
    """Ausentes ('?') e 'Unknown/Invalid' nas colunas de texto viram 'Desconhecido'."""
    df = df.copy()
    texto = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for col in texto:
        df[col] = df[col].fillna(DESCONHECIDO).replace("Unknown/Invalid", DESCONHECIDO)
    return df


def codificar_idade(df):
    """age: '[70-80)' -> 7 (ordinal, faixa de 10 anos)."""
    df = df.copy()
    df["age"] = df["age"].map({f: i for i, f in enumerate(FAIXAS_IDADE)}).astype("int8")
    return df


def ordenar_colunas(df):
    """Features na ordem original, depois o grupo e o alvo."""
    features = [c for c in df.columns if c not in (GRUPO, ALVO)]
    return df[features + [GRUPO, ALVO]].reset_index(drop=True)


# ---------------------------------------------------------------- orquestração
def consolidar(df_bruto, caminho_ids=CAMINHO_IDS):
    """Aplica todas as regras, na ordem, e devolve a base pronta para o ML."""
    df = remover_fora_escopo(df_bruto, caminho_ids)
    df = criar_alvo(df)
    df = remover_colunas(df)
    df = tratar_ids(df, caminho_ids)
    df = tratar_ausentes(df)
    df = agrupar_diagnosticos(df)
    df = codificar_idade(df)
    return ordenar_colunas(df)


def codigos_fora_escopo(caminho_ids=CAMINHO_IDS):
    """Códigos de destino da alta fora do escopo do modelo (óbito ou hospice)."""
    return codigos_com_palavras("discharge_disposition_id", PALAVRAS_FORA_ESCOPO, caminho_ids)


def preparar_para_previsao(df_registros, caminho_ids=CAMINHO_IDS):
    """Aplica a uma alta nova (no formato do CSV bruto) as mesmas regras da consolidação.

    Usada pela API (Etapa 4). Não remove linhas nem colunas: quem chama deve recusar antes
    as altas fora do escopo (ver codigos_fora_escopo). 'race' ausente pode vir como None ou '?'.
    """
    df = df_registros.copy()
    df = df.replace({"?": pd.NA})
    df = tratar_ids(df, caminho_ids)
    df = tratar_ausentes(df)
    return codificar_idade(df)


def resumo(df_bruto, df_final):
    """Texto curto com o antes e depois."""
    taxa_bruta = (df_bruto[ALVO_BRUTO] == CLASSE_POSITIVA).mean()
    n_features = df_final.shape[1] - 2
    return (
        f"Base bruta:       {len(df_bruto):>7,} linhas x {df_bruto.shape[1]} colunas | "
        f"taxa positiva {taxa_bruta:.2%}\n"
        f"Base consolidada: {len(df_final):>7,} linhas x {df_final.shape[1]} colunas "
        f"({n_features} features + {GRUPO} + {ALVO}) | "
        f"taxa positiva {df_final[ALVO].mean():.2%}\n"
        f"Ausentes restantes: {int(df_final.isna().sum().sum())}"
    )


def main():
    df_bruto = ler_dados()
    df_final = consolidar(df_bruto)
    CAMINHO_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(CAMINHO_SAIDA, index=False, engine="pyarrow", compression="snappy")
    print(resumo(df_bruto, df_final))
    print(f"Arquivo salvo em: {CAMINHO_SAIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
