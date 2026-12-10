"""
API de risco de reinternação em até 30 dias (pacientes diabéticos).

Rodar localmente (a partir da raiz do projeto):
    uvicorn api.main:app --reload
Documentação interativa: http://localhost:8000/docs
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.esquemas import EXEMPLO, Alta, Lote, Resultado, ResultadoLote
from api.servico import AVISO, AltaForaDoEscopo, ServicoModelo

servico: ServicoModelo | None = None

# Pacientes fictícios de exemplo (api/exemplos/*.json), validados pelo mesmo esquema do POST /prever
PASTA_EXEMPLOS = Path(__file__).parent / "exemplos"
EXEMPLOS: dict[str, Alta] = {
    arquivo.stem: Alta(**json.loads(arquivo.read_text(encoding="utf-8")))
    for arquivo in sorted(PASTA_EXEMPLOS.glob("*.json"))
}


def _perfil(alta: Alta) -> str:
    """Resumo legível do paciente, gerado a partir dos próprios dados."""
    faixa = alta.age.strip("[)").replace("-", " a ") + " anos"  # "[40-50)" -> "40 a 50 anos"
    return (f"{faixa}, {alta.number_inpatient} internação(ões) e {alta.number_emergency} ida(s) à "
            f"emergência no ano anterior, {alta.time_in_hospital} dia(s) internado")


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    global servico
    servico = ServicoModelo()  # carrega o modelo uma única vez, na subida da API
    yield


app = FastAPI(
    title="API de risco de reinternação em 30 dias",
    version="1.1.0",
    description=(
        "Recebe os dados de uma alta hospitalar de paciente diabético e devolve o **escore de risco** "
        "de reinternação em até 30 dias, a **decisão** de incluir ou não no acompanhamento pós-alta "
        "e os **principais fatores** que pesaram (SHAP).\n\n"
        "Modelo: LightGBM otimizado com Optuna, sem raça, treinado na base Diabetes 130-US Hospitals "
        "(UCI, 1999-2008). AUC-ROC de 0,665 no teste.\n\n" + AVISO
    ),
    lifespan=ciclo_de_vida,
)


def _registro(alta: Alta) -> dict:
    # by_alias: os medicamentos combinados voltam ao nome original (ex.: glyburide-metformin)
    return alta.model_dump(by_alias=True)


@app.get("/", summary="Informações da API")
def raiz():
    return {
        "api": app.title,
        "versao": app.version,
        "documentacao": "/docs",
        "experimente": "abra /exemplos e depois um dos links de previsão, direto no navegador",
        "rotas": {"GET /saude": "status", "GET /modelo": "metadados do modelo",
                  "GET /exemplos": "pacientes fictícios de exemplo",
                  "GET /exemplos/{nome}": "previsão de um paciente de exemplo",
                  "POST /prever": "uma alta", "POST /prever/lote": "até 1.000 altas"},
        "exemplo_de_entrada": EXEMPLO,
        "aviso": AVISO,
    }


@app.get("/saude", summary="Verificação de saúde (usada pelo Render)")
def saude():
    return {"status": "ok", "modelo_carregado": servico is not None,
            "versao_modelo": servico.versao if servico else None}


@app.get("/modelo", summary="Metadados do modelo: features, limiar, métricas e premissas")
def modelo():
    m = servico.metadados
    return {k: m.get(k) for k in ["modelo", "versao", "alvo", "limiar", "metricas_teste", "auc_cv",
                                  "premissas_financeiras_usd", "features_numericas",
                                  "features_categoricas", "fora_do_modelo", "hiperparametros",
                                  "versoes"]}


@app.post("/prever", response_model=Resultado, summary="Risco de reinternação de uma alta")
def prever(alta: Alta):
    try:
        return servico.prever([_registro(alta)])[0]
    except AltaForaDoEscopo as erro:
        raise HTTPException(status_code=422, detail=str(erro))


@app.post("/prever/lote", response_model=ResultadoLote, summary="Risco de várias altas (até 1.000)")
def prever_lote(lote: Lote):
    try:
        resultados = servico.prever([_registro(a) for a in lote.altas])
    except AltaForaDoEscopo as erro:
        raise HTTPException(status_code=422, detail=str(erro))
    return {"total": len(resultados), "acompanhar": sum(r["acompanhar"] for r in resultados),
            "resultados": resultados}


@app.get("/exemplos", summary="Pacientes fictícios de exemplo, com o link da previsão de cada um")
def listar_exemplos():
    return {
        "como_usar": ("Abra o link 'previsao' de um paciente para ver o resultado. Para testar variações, "
                      "copie os 'dados' para POST /prever em /docs e altere os valores."),
        "aviso": "Pacientes fictícios, montados para ilustrar como o escore muda com o perfil.",
        "exemplos": [{"nome": nome, "perfil": _perfil(alta), "previsao": f"/exemplos/{nome}",
                      "dados": _registro(alta)}
                     for nome, alta in EXEMPLOS.items()],
    }


@app.get("/exemplos/{nome}", summary="Previsão de um paciente de exemplo (abre direto no navegador)")
def prever_exemplo(nome: str):
    alta = EXEMPLOS.get(nome)
    if alta is None:
        raise HTTPException(status_code=404,
                            detail={"erro": f"Exemplo '{nome}' não encontrado.",
                                    "disponiveis": list(EXEMPLOS)})
    return {"paciente": {"nome": nome, "perfil": _perfil(alta), "dados": _registro(alta)},
            "resultado": servico.prever([_registro(alta)])[0],
            "aviso": AVISO}
