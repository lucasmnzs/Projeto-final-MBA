"""Testes da API (Etapa 4). Rodar a partir da raiz: python -m pytest"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.esquemas import EXEMPLO, Alta
from api.main import app
from src import consolidacao as cons


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def test_saude(cliente):
    r = cliente.get("/saude")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["modelo_carregado"] is True


def test_modelo_expoe_limiar_e_features(cliente):
    m = cliente.get("/modelo").json()
    assert 0 < m["limiar"] < 1
    assert len(m["features_numericas"]) + len(m["features_categoricas"]) == 37
    assert "number_diagnoses" in m["fora_do_modelo"]
    assert "race" in m["fora_do_modelo"] and "race" not in m["features_categoricas"]


def test_raca_nao_muda_o_escore(cliente):
    """O modelo final não usa a raça: qualquer valor informado (ou nenhum) dá o mesmo escore."""
    escores = {cliente.post("/prever", json={**EXEMPLO, "race": r}).json()["escore"]
               for r in ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", None]}
    assert len(escores) == 1


def test_prever_exemplo(cliente):
    r = cliente.post("/prever", json=EXEMPLO)
    assert r.status_code == 200
    corpo = r.json()
    assert corpo["id_alta"] == "exemplo-001"
    assert 0 <= corpo["escore"] <= 1
    assert corpo["acompanhar"] == (corpo["escore"] >= corpo["limiar"])
    assert len(corpo["principais_fatores"]) == 5
    assert corpo["principais_fatores"][0]["variavel"] == "number_inpatient"


def test_mais_internacoes_previas_aumentam_o_escore(cliente):
    escores = [cliente.post("/prever", json={**EXEMPLO, "number_inpatient": n}).json()["escore"]
               for n in (0, 3, 8)]
    assert escores[0] < escores[1] < escores[2]


def test_lote(cliente):
    baixo = {**EXEMPLO, "id_alta": "b", "number_inpatient": 0, "discharge_disposition_id": 1}
    r = cliente.post("/prever/lote", json={"altas": [EXEMPLO, baixo]})
    assert r.status_code == 200
    corpo = r.json()
    assert corpo["total"] == 2
    assert [x["id_alta"] for x in corpo["resultados"]] == ["exemplo-001", "b"]
    assert corpo["acompanhar"] == sum(x["acompanhar"] for x in corpo["resultados"])


EXEMPLOS = Path(__file__).resolve().parents[1] / "api" / "exemplos"
# Decisão esperada para cada paciente de exemplo, como descrita no README.
DECISAO_ESPERADA = {
    "paciente_baixo_risco": False,
    "paciente_idoso_baixo_risco": False,
    "paciente_intermediario": False,
    "paciente_no_limiar": True,
    "paciente_jovem_alto_risco": True,
    "paciente_alto_risco": True,
}


def test_pacientes_de_exemplo(cliente):
    arquivos = {a.stem.split("_", 1)[1]: a for a in EXEMPLOS.glob("*.json")}  # "01_paciente_x" -> "paciente_x"
    assert set(arquivos) == set(DECISAO_ESPERADA)
    escores = {}
    for nome, arquivo in arquivos.items():
        r = cliente.post("/prever", json=json.loads(arquivo.read_text(encoding="utf-8")))
        assert r.status_code == 200, nome
        assert r.json()["acompanhar"] is DECISAO_ESPERADA[nome], nome
        escores[nome] = r.json()["escore"]
    assert escores["paciente_baixo_risco"] < escores["paciente_intermediario"] < escores["paciente_alto_risco"]


def test_rota_exemplos_lista_os_pacientes(cliente):
    r = cliente.get("/exemplos")
    assert r.status_code == 200
    exemplos = r.json()["exemplos"]
    assert [e["nome"] for e in exemplos] == sorted(a.stem for a in EXEMPLOS.glob("*.json"))
    assert all(e["previsao"] == f"/exemplos/{e['nome']}" for e in exemplos)


def test_rota_exemplo_da_o_mesmo_resultado_que_o_post(cliente):
    for arquivo in EXEMPLOS.glob("*.json"):
        via_get = cliente.get(f"/exemplos/{arquivo.stem}")
        assert via_get.status_code == 200
        via_post = cliente.post("/prever", json=json.loads(arquivo.read_text(encoding="utf-8")))
        assert via_get.json()["resultado"] == via_post.json()


def test_rota_exemplo_inexistente(cliente):
    r = cliente.get("/exemplos/nao_existe")
    assert r.status_code == 404
    assert "01_paciente_baixo_risco" in r.json()["detail"]["disponiveis"]


def test_campos_opcionais_usam_padrao(cliente):
    minimo = {k: EXEMPLO[k] for k in ["gender", "age", "admission_type_id", "discharge_disposition_id",
                                      "admission_source_id", "time_in_hospital", "num_lab_procedures",
                                      "num_procedures", "num_medications", "number_outpatient",
                                      "number_emergency", "number_inpatient", "diabetesMed"]}
    assert cliente.post("/prever", json=minimo).status_code == 200


@pytest.mark.parametrize("codigo", [11, 13, 14, 19, 20, 21])
def test_obito_ou_hospice_fora_do_escopo(cliente, codigo):
    r = cliente.post("/prever", json={**EXEMPLO, "discharge_disposition_id": codigo})
    assert r.status_code == 422
    assert "fora do escopo" in r.json()["detail"]


@pytest.mark.parametrize("campo,valor", [("gender", "X"), ("age", "70"), ("number_inpatient", -1),
                                         ("insulin", "Muito"), ("A1Cresult", "9")])
def test_entrada_invalida(cliente, campo, valor):
    assert cliente.post("/prever", json={**EXEMPLO, campo: valor}).status_code == 422


def test_api_reproduz_o_modelo_na_base_consolidada():
    """Do CSV bruto, a API chega ao mesmo escore que o modelo dá para a base consolidada."""
    from api.servico import ServicoModelo
    servico = ServicoModelo()

    bruto = cons.ler_dados()
    bruto = bruto[~bruto["discharge_disposition_id"].isin(cons.codigos_fora_escopo())]
    bruto = bruto.reset_index(drop=True)
    base = pd.read_parquet(cons.CAMINHO_SAIDA)  # mesma ordem das linhas (consolidar preserva a ordem)
    assert len(bruto) == len(base)

    idx = np.random.default_rng(0).choice(len(base), 300, replace=False)
    campos = [f.alias or nome for nome, f in Alta.model_fields.items() if nome != "id_alta"]
    registros = bruto.loc[idx, campos].astype(object).where(bruto.loc[idx, campos].notna(), None)
    via_api = [r["escore"] for r in servico.prever(registros.to_dict("records"))]
    via_base = servico.pipeline.predict_proba(base.loc[idx, servico.colunas])[:, 1]
    assert np.allclose(via_api, via_base, atol=1e-4)
