"""
Exemplo de requisição à API (só biblioteca padrão do Python).

Uso:
    python api/exemplo_requisicao.py                                   # API local (localhost:8000)
    python api/exemplo_requisicao.py https://SEU-SERVICO.onrender.com  # API no Render

No plano gratuito do Render, o serviço "dorme" sem uso: a primeira chamada pode levar ~1 minuto.
"""

import json
import sys
import urllib.request
from pathlib import Path

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
alta = json.loads((Path(__file__).parent / "exemplo_requisicao.json").read_text(encoding="utf-8"))

requisicao = urllib.request.Request(
    f"{URL}/prever",
    data=json.dumps(alta).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(requisicao, timeout=120) as resposta:
    resultado = json.loads(resposta.read())

print(f"Alta {resultado['id_alta']}: escore {resultado['escore']:.3f} "
      f"(limiar {resultado['limiar']:.2f}) -> {'ACOMPANHAR' if resultado['acompanhar'] else 'cuidado usual'}")
print(resultado["recomendacao"])
print("Principais fatores:")
for f in resultado["principais_fatores"]:
    print(f"  - {f['descricao']} = {f['valor']}: {f['efeito']} ({f['contribuicao']:+.3f})")
