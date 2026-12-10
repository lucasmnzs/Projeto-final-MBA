"""Esquemas de entrada e saída da API (validados pelo Pydantic e documentados no /docs)."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Dose = Literal["No", "Steady", "Up", "Down"]
FaixaEtaria = Literal["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
                      "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]

# Paciente de exemplo (alto risco): usado no /docs e em api/exemplo_requisicao.json
EXEMPLO = {
    "id_alta": "exemplo-001",
    "race": "Caucasian",
    "gender": "Female",
    "age": "[70-80)",
    "admission_type_id": 1,
    "discharge_disposition_id": 3,
    "admission_source_id": 7,
    "time_in_hospital": 6,
    "num_lab_procedures": 55,
    "num_procedures": 1,
    "num_medications": 18,
    "number_outpatient": 0,
    "number_emergency": 1,
    "number_inpatient": 3,
    "max_glu_serum": "None",
    "A1Cresult": ">8",
    "metformin": "No",
    "insulin": "Up",
    "change": "Ch",
    "diabetesMed": "Yes",
}


class Alta(BaseModel):
    """Dados de UMA alta hospitalar, no mesmo formato da base original (UCI).

    Os medicamentos não informados são considerados "No" (não prescrito).
    Exames não realizados: "None" em max_glu_serum e A1Cresult.
    """
    model_config = ConfigDict(populate_by_name=True, json_schema_extra={"example": EXEMPLO})

    id_alta: Optional[str] = Field(None, description="Identificador livre, devolvido na resposta")

    # Paciente
    race: Optional[Literal["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]] = Field(
        None, description="Raça registrada no prontuário (vazio = desconhecida). Aceita por fazer parte do formato da base original, mas NÃO é usada pelo modelo desde a versão 1.1.0")
    gender: Literal["Female", "Male"] = Field(..., description="Sexo")
    age: FaixaEtaria = Field(..., description="Faixa etária de 10 anos, ex.: [70-80)")

    # Internação
    admission_type_id: int = Field(..., ge=1, description="Tipo de admissão (código do IDS_mapping)")
    discharge_disposition_id: int = Field(..., ge=1, description="Destino da alta (código). Óbito ou "
                                          "hospice estão fora do escopo")
    admission_source_id: int = Field(..., ge=1, description="Origem da admissão (código)")
    time_in_hospital: int = Field(..., ge=1, description="Dias de internação (1 a 14 na base de treino)")
    num_lab_procedures: int = Field(..., ge=0, description="Nº de exames laboratoriais")
    num_procedures: int = Field(..., ge=0, description="Nº de procedimentos (exceto exames)")
    num_medications: int = Field(..., ge=0, description="Nº de medicamentos distintos administrados")

    # Histórico no ano anterior
    number_outpatient: int = Field(..., ge=0, description="Consultas ambulatoriais no ano anterior")
    number_emergency: int = Field(..., ge=0, description="Idas à emergência no ano anterior")
    number_inpatient: int = Field(..., ge=0, description="Internações no ano anterior")

    # Exames e tratamento do diabetes
    max_glu_serum: Literal["None", "Norm", ">200", ">300"] = Field(
        "None", description="Glicose sérica ('None' = não medida)")
    A1Cresult: Literal["None", "Norm", ">7", ">8"] = Field(
        "None", description="HbA1c ('None' = não medida)")
    change: Literal["No", "Ch"] = Field("No", description="Houve mudança na medicação do diabetes")
    diabetesMed: Literal["No", "Yes"] = Field(..., description="Recebe medicação para diabetes")

    # Medicamentos: No = não prescrito; Steady = dose mantida; Up/Down = dose aumentada/reduzida
    metformin: Dose = "No"
    repaglinide: Dose = "No"
    nateglinide: Dose = "No"
    chlorpropamide: Dose = "No"
    glimepiride: Dose = "No"
    acetohexamide: Dose = "No"
    glipizide: Dose = "No"
    glyburide: Dose = "No"
    tolbutamide: Dose = "No"
    pioglitazone: Dose = "No"
    rosiglitazone: Dose = "No"
    acarbose: Dose = "No"
    miglitol: Dose = "No"
    troglitazone: Dose = "No"
    tolazamide: Dose = "No"
    insulin: Dose = "No"
    glyburide_metformin: Dose = Field("No", alias="glyburide-metformin")
    glipizide_metformin: Dose = Field("No", alias="glipizide-metformin")
    glimepiride_pioglitazone: Dose = Field("No", alias="glimepiride-pioglitazone")
    metformin_rosiglitazone: Dose = Field("No", alias="metformin-rosiglitazone")
    metformin_pioglitazone: Dose = Field("No", alias="metformin-pioglitazone")


class Lote(BaseModel):
    altas: list[Alta] = Field(..., min_length=1, max_length=1000)
    model_config = ConfigDict(json_schema_extra={"example": {"altas": [EXEMPLO]}})


class Fator(BaseModel):
    variavel: str = Field(..., description="Nome da variável no modelo")
    descricao: str = Field(..., description="O que a variável significa")
    valor: str = Field(..., description="Valor informado para este paciente")
    efeito: Literal["aumenta o risco", "reduz o risco"]
    contribuicao: float = Field(..., description="Contribuição SHAP (log-odds) para o escore")


class Resultado(BaseModel):
    id_alta: Optional[str] = None
    escore: float = Field(..., description="Escore de risco de 0 a 1 (ordena os pacientes; "
                                           "não é uma probabilidade calibrada)")
    limiar: float = Field(..., description="Limiar de decisão escolhido pelo resultado financeiro")
    acompanhar: bool = Field(..., description="True se o escore >= limiar")
    recomendacao: str
    principais_fatores: list[Fator] = Field(..., description="Variáveis que mais pesaram (SHAP)")
    versao_modelo: str


class ResultadoLote(BaseModel):
    total: int
    acompanhar: int = Field(..., description="Quantas altas o modelo recomenda acompanhar")
    resultados: list[Resultado]
