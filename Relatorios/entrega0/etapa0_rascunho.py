"""
Pré-check da base para a Entrega 0 (validação com a tutoria)
Base: Diabetes 130-US Hospitals for Years 1999-2008 (UCI)

Como usar:
  1. Coloque diabetic_data.csv e IDS_mapping.csv na mesma pasta deste arquivo
  2. python precheck_entrega0.py
  Também funciona no Jupyter: cada bloco "# %%" pode virar uma célula.

Saídas (pasta Relatorios/):
  - distribuicao_target.png
  - dicionario_dados_rascunho.csv
  - checklist_entrega0.csv
"""

# %% 0. Configuração
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("data/diabetic_data.csv")
IDS_PATH = Path("data/IDS_mapping.csv")
OUT_DIR = Path("Relatorios")
OUT_DIR.mkdir(exist_ok=True)

TARGET_RAW = "readmitted"   # valores esperados: "<30", ">30", "NO"
POSITIVE = "<30"            # classe positiva: reinternação em até 30 dias

resultados = []  # (item do checklist, status, detalhe)


def registrar(item, ok, detalhe):
    resultados.append((item, "OK" if ok else "ATENÇÃO", detalhe))


# %% 1. Carga
# Nesta base, ausentes costumam vir como "?". Conferimos antes de assumir.
raw = pd.read_csv(DATA_PATH, dtype=str)
n_interrogacao = int((raw == "?").sum().sum())
print(f"Células com '?' no arquivo bruto: {n_interrogacao:,}")
del raw

df = pd.read_csv(DATA_PATH, na_values=["?"])
print(f"Formato: {df.shape[0]:,} linhas x {df.shape[1]} colunas")

# %% 2. Volume e formato (requisitos universais)
registrar("Volume >= 10.000 linhas", len(df) >= 10_000, f"{len(df):,} linhas")
registrar("Formato estruturado (CSV)", True, DATA_PATH.suffix)

df.info()
df.describe().T

# %% 3. Limpeza: duplicadas, colunas vazias, colunas constantes
n_dup = int(df.duplicated().sum())
registrar("Sem linhas 100% duplicadas", n_dup == 0, f"{n_dup} duplicadas")

colunas_vazias = df.columns[df.isna().all()].tolist()
registrar("Sem colunas vazias", not colunas_vazias, f"{colunas_vazias or 'nenhuma'}")

constantes = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
registrar("Features com variância", not constantes,
          f"colunas constantes: {constantes or 'nenhuma'}")

ausentes = (df.isna().mean() * 100).round(1).sort_values(ascending=False)
print("\nTop 10 colunas com mais ausentes (%):")
print(ausentes.head(10))

# %% 4. Target: preenchimento, tipo e balanceamento
print("\nValores brutos do target:")
print(df[TARGET_RAW].value_counts(dropna=False))

df["target_30d"] = (df[TARGET_RAW] == POSITIVE).astype(int)
taxa_pos = df["target_30d"].mean()
minoritaria = min(taxa_pos, 1 - taxa_pos)

registrar("Target preenchido", df[TARGET_RAW].notna().all(),
          f"{int(df[TARGET_RAW].isna().sum())} nulos")
registrar("Target categórica (discreta)", True, "binarizada: 1 = reinterna em <=30 dias")
registrar("Classe minoritária > 5%", minoritaria > 0.05,
          f"classe positiva = {taxa_pos:.1%}")

ax = df["target_30d"].value_counts().sort_index().plot(
    kind="bar", color=["#4c78a8", "#e45756"])
ax.set_xticklabels(["Não reinterna (0)", "Reinterna em <=30d (1)"], rotation=0)
ax.set_title("Distribuição da variável alvo")
ax.set_ylabel("Internações")
plt.tight_layout()
plt.savefig(OUT_DIR / "distribuicao_target.png", dpi=150)
plt.show()

# %% 5a. Vazamento: variáveis do futuro (óbito/hospice na alta)
def ids_obito_hospice(path):
    """Lê o IDS_mapping.csv e devolve os códigos cuja descrição cita óbito ou hospice."""
    if not path.exists():
        print("IDS_mapping.csv não encontrado: confira os códigos manualmente.")
        return []
    ids = []
    for linha in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        partes = linha.split(",", 1)
        if len(partes) == 2 and partes[0].strip().isdigit():
            desc = partes[1].lower()
            if "expired" in desc or "hospice" in desc:
                ids.append(int(partes[0]))
                print(f"  código {partes[0].strip()}: {partes[1].strip()}")
    return ids


print("\nCódigos de alta que indicam óbito ou hospice (confira no arquivo):")
ids_risco = ids_obito_hospice(IDS_PATH)

if "discharge_disposition_id" in df.columns:
    mask = df["discharge_disposition_id"].isin(ids_risco)
    registrar("Variáveis do futuro (óbito/hospice na alta)", mask.sum() == 0,
              f"{int(mask.sum()):,} internações ({mask.mean():.1%}); "
              f"taxa de reinternação nelas: {df.loc[mask, 'target_30d'].mean():.1%}"
              if mask.any() else "nenhuma")

# %% 5b. Vazamento: dados repetidos (mesmo paciente em várias internações)
enc_por_paciente = df.groupby("patient_nbr").size()
pct_multi = (enc_por_paciente > 1).mean()
registrar("Dados repetidos (mesmo paciente no treino e teste)", pct_multi == 0,
          f"{enc_por_paciente.size:,} pacientes; {pct_multi:.1%} com mais de 1 internação "
          "-> dividir treino/teste POR PACIENTE (GroupShuffleSplit / GroupKFold)")

# %% 5c. Vazamento: IDs trapaceiros (a ordem do ID entrega o target?)
decil = pd.qcut(df["encounter_id"].rank(method="first"), 10, labels=False)
taxa_decil = df.groupby(decil)["target_30d"].mean()
amplitude = taxa_decil.max() - taxa_decil.min()
print("\nTaxa de reinternação por decil de encounter_id:")
print(taxa_decil.round(3))
registrar("IDs trapaceiros (ordem do ID)", amplitude < 0.03,
          f"amplitude entre decis: {amplitude:.1%} (indicativo, não prova). "
          "De todo modo, IDs não entram no modelo")

# %% 5d. Itens que dependem de decisão e processo (não de código)
print("""
Itens para responder na reunião / no pipeline:
  - Coluna espelho: nenhuma feature deve ser o target escrito de outro jeito. Revisar as colunas.
  - Mistura de dados: imputação e escalonamento só DENTRO do pipeline, depois do split.
  - Atraso da vida real: o modelo roda na ALTA do paciente? Então toda feature precisa
    existir até a alta (e não pode ser algo registrado depois).
""")
registrar("Coluna espelho", False, "revisar manualmente com o dicionário")
registrar("Mistura de dados (split antes do pré-processamento)", False,
          "garantir no pipeline (decisão de processo)")
registrar("Atraso da vida real (dado existe no momento da previsão)", False,
          "validar feature a feature com a tutoria")

# %% 6. Premissa de negócio rápida (candidata ao teste de hipótese da Entrega 1)
if "A1Cresult" in df.columns:
    print("\nTaxa de reinternação por resultado de HbA1c:")
    print(df.groupby("A1Cresult", dropna=False)["target_30d"]
            .agg(taxa="mean", n="count").round(3))

# %% 7. Atributos sensíveis (base para os testes de viés da Etapa 3)
for col in ["race", "gender", "age"]:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts(normalize=True, dropna=False).round(3))

# %% 8. Rascunho do dicionário de dados (preencher a coluna 'descricao')
dic = pd.DataFrame({
    "coluna": df.columns,
    "tipo": df.dtypes.astype(str).values,
    "pct_ausente": (df.isna().mean() * 100).round(2).values,
    "n_unicos": df.nunique().values,
    "exemplos": [", ".join(map(str, df[c].dropna().unique()[:3])) for c in df.columns],
    "descricao": "",
})
dic.to_csv(OUT_DIR / "dicionario_dados_rascunho.csv", index=False, encoding="utf-8-sig")

# %% 9. Resumo do checklist
checklist = pd.DataFrame(resultados, columns=["item", "status", "detalhe"])
checklist.to_csv(OUT_DIR / "checklist_entrega0.csv", index=False, encoding="utf-8-sig")
with pd.option_context("display.max_colwidth", 120, "display.width", 200):
    print("\n=== CHECKLIST ENTREGA 0 ===")
    print(checklist.to_string(index=False))