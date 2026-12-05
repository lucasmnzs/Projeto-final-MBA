"""
API de risco de reinternação em até 30 dias (pacientes diabéticos).

Rodar localmente (a partir da raiz do projeto):
    uvicorn api.main:app --reload
Documentação interativa: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from api.esquemas import EXEMPLO, Alta, Lote, Resultado, ResultadoLote
from api.servico import AVISO, AltaForaDoEscopo, ServicoModelo

servico: ServicoModelo | None = None


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    global servico
    servico = ServicoModelo()  # carrega o modelo uma única vez, na subida da API
    yield


app = FastAPI(
    title="API de risco de reinternação em 30 dias",
    version="1.0.0",
    description=(
        "Recebe os dados de uma alta hospitalar de paciente diabético e devolve o **escore de risco** "
        "de reinternação em até 30 dias, a **decisão** de incluir ou não no acompanhamento pós-alta "
        "e os **principais fatores** que pesaram (SHAP).\n\n"
        "Modelo: LightGBM otimizado com Optuna, treinado na base Diabetes 130-US Hospitals "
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
        "rotas": {"GET /saude": "status", "GET /modelo": "metadados do modelo",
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
