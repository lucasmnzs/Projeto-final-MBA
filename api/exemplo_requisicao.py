"""
Exemplo de requisição à API (só biblioteca padrão do Python).

Uso:
    python api/exemplo_requisicao.py                          # API local (localhost:8000), paciente de exemplo
    python api/exemplo_requisicao.py URL                      # API em URL, paciente de exemplo
    python api/exemplo_requisicao.py URL arquivo.json [...]   # API em URL, um ou mais pacientes seus
    python api/exemplo_requisicao.py URL api/exemplos         # API em URL, todos os JSON da pasta

Exemplo com a API no Render:
    python api/exemplo_requisicao.py https://reinternacao-diabetes-api.onrender.com api/exemplos/06_paciente_alto_risco.json

Cada arquivo JSON descreve uma alta, no mesmo formato de api/exemplo_requisicao.json.
No plano gratuito do Render, o serviço "dorme" sem uso: a primeira chamada pode levar ~1 minuto.
"""

import json
import sys
import urllib.request
from pathlib import Path

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
EXEMPLO_PADRAO = Path(__file__).parent / "exemplo_requisicao.json"


def arquivos_de_entrada(argumentos):
    """Arquivos JSON a enviar: os informados (pastas viram seus *.json) ou o exemplo padrão."""
    if not argumentos:
        return [EXEMPLO_PADRAO]
    arquivos = []
    for arg in argumentos:
        caminho = Path(arg)
        if caminho.is_dir():
            arquivos.extend(sorted(caminho.glob("*.json")))
        elif caminho.is_file():
            arquivos.append(caminho)
        else:
            sys.exit(f"Arquivo ou pasta não encontrado: {arg}")
    return arquivos


def prever(alta):
    requisicao = urllib.request.Request(
        f"{URL}/prever",
        data=json.dumps(alta).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(requisicao, timeout=120) as resposta:
        return json.loads(resposta.read())


def mostrar(resultado):
    print(f"Alta {resultado['id_alta']}: escore {resultado['escore']:.3f} "
          f"(limiar {resultado['limiar']:.2f}) -> {'ACOMPANHAR' if resultado['acompanhar'] else 'cuidado usual'}")
    print(resultado["recomendacao"])
    print("Principais fatores:")
    for f in resultado["principais_fatores"]:
        print(f"  - {f['descricao']} = {f['valor']}: {f['efeito']} ({f['contribuicao']:+.3f})")


for i, arquivo in enumerate(arquivos_de_entrada(sys.argv[2:])):
    if i:
        print()
    print(f"[{arquivo.name}]")
    mostrar(prever(json.loads(arquivo.read_text(encoding="utf-8"))))
