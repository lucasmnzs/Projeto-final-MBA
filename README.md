# Previsão de reinternação em até 30 dias (pacientes diabéticos)

> **API:** _(será publicada na Etapa 4)_

Projeto Final do MBA, Caminho 4 (base própria e deploy de API). Base: **Diabetes 130-US Hospitals for Years 1999-2008** ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008); Strack et al., 2014; licença CC BY 4.0).

**Status:** Entrega 0 validada · **Entrega 1 (Etapa 1: diagnóstico e preparação) concluída** · Entrega 2 (modelagem, otimização, IA responsável e deploy) a seguir.

## 1. Problema

Reinternações em até 30 dias custam caro para o hospital e indicam falhas na transição de cuidado. O objetivo é **estimar, no momento da alta, o risco de reinternação em até 30 dias**, para priorizar o acompanhamento pós-alta (ligação, consulta precoce, revisão de medicação) dos pacientes de maior risco.

| Item | Decisão |
|---|---|
| Unidade de análise | a **internação** (todas são mantidas, inclusive as de pacientes que voltam várias vezes) |
| Alvo | `target_30d` = 1 se `readmitted` for `<30`; 0 caso contrário |
| Escopo | sem as 2.423 internações (2,4%) com alta por óbito ou hospice |
| Divisão treino/teste | **por paciente** (`patient_nbr`), porque 23,5% dos pacientes têm mais de uma internação |
| Taxa positiva | **11,39%** na base consolidada (baseline de acurácia: **88,6%**) |

## 2. KPIs

- **Técnico:** **AUC-ROC**, para comparar modelos, porque mede a capacidade de *ordenar* pacientes por risco, que é o uso pretendido, e **recall da classe positiva** no limiar escolhido, porque deixar um paciente de risco sem acompanhamento é o erro mais caro. F1, precisão, PR-AUC e acurácia entram como contexto. A acurácia sozinha engana: prever sempre "não reinterna" já acerta 88,6%.
- **Negócio:** **custo evitado** = (reinternações evitadas × custo médio de uma reinternação) − (pacientes acompanhados × custo do acompanhamento).
  - *Fonte proposta para o custo:* AHRQ/HCUP, [Statistical Brief #278](https://hcup-us.ahrq.gov/reports/statbriefs/sb278-Conditions-Frequent-Readmissions-By-Payer-2018.jsp) (custo médio de US$ 15.200 por reinternação em 30 dias, dados de 2018) e [Statistical Brief #304](https://hcup-us.ahrq.gov/reports/statbriefs/sb304-readmissions-2016-2020.pdf) (US$ 16.300 em 2020). O valor específico de diabetes, a taxa de câmbio e as suposições de custo e eficácia do acompanhamento serão fixados na Etapa 2.

## 3. Exploração inicial: principais achados do EDA

Detalhes em [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). Cada hipótese de negócio foi verificada com os dados:

| Hipótese | Veredito | Evidência |
|---|---|---|
| H1. Mais internações no ano anterior, mais reinternação | **Confirmada** (sinal mais forte) | 8,6% (nenhuma) → 37,1% (5 ou mais) |
| H2. Internações longas, mais reinternação | Confirmada, efeito moderado | 9,3% (1-2 dias) → 13,8% (8-14 dias) |
| H3. O risco cresce com a idade | Confirmada em parte | relação fraca e não linear (9,8% aos 50-60 anos; 12,6% aos 80-90) |
| H4. HbA1c medida, taxa diferente (**teste formal**) | Confirmada (associação fraca) | 9,9% vs 11,7%, p < 0,001; −0,71 p.p. (p ≈ 0,011) com uma internação por paciente |
| H5. Transferidos reinternam mais que alta para casa | **Confirmada** | casa 9,3% vs reabilitação 27,7% e psiquiatria 36,7% |
| H6. Ajuste de insulina sinaliza risco | Confirmada | dose reduzida 14,2% e aumentada 13,3% vs sem insulina 10,2% |

![Taxa de reinternação por internações prévias](docs/figuras/taxa_internacoes_previas.png)

**Leitura:** o perfil de maior risco é o paciente que já usa muito o hospital, não vai para casa na alta e teve o tratamento de diabetes ajustado na internação. Todas essas informações existem no momento da alta. Nenhuma variável sozinha separa bem as classes (correlação máxima com o alvo de 0,14), então o ganho do modelo virá da combinação de fatores.

**Teste de hipótese (HbA1c):** teste z de duas proporções, α = 0,05. A taxa com HbA1c medida é de 9,9% (n = 16.834) e sem medição é de 11,7% (n = 82.509). A diferença é de −1,75 p.p. (IC 95%: −2,25 a −1,24). Com uma internação por paciente, a diferença cai para −0,71 p.p. (IC 95%: −1,25 a −0,18). O ajuste pelo diagnóstico principal (Cochran-Mantel-Haenszel) não muda o resultado. É uma associação, não uma prova de causa: provar que medir *reduz* a reinternação exigiria um estudo controlado.

## 4. Decisões de preparação dos dados

| Tema | Decisão | Por quê |
|---|---|---|
| Ausentes | Só `?` é ausente. `None` em `A1Cresult` e `max_glu_serum` = **exame não realizado** (categoria) | `None` é informação real, e não falta de dado |
| Colunas pouco preenchidas | Saem `weight` (3% preenchida), `payer_code` (60%) e `medical_specialty` (51%), pela regra de 95% de preenchimento | Imputar tanto seria inventar dados |
| Poucos ausentes | `race` e `diag_*` (menos de 2,3%): o ausente vira **"Desconhecido"**, sem imputação | A ausência é informativa (ex.: raça ausente reinterna 8,3% vs 11,2%) |
| Ausentes disfarçados | Códigos NULL, Not Available, Not Mapped e Unknown/Invalid viram "Desconhecido" | Não são valores reais |
| Colunas constantes | Saem `examide` e `citoglipton` | Sem variância |
| Diagnósticos | `diag_1` a `diag_3` (mais de 700 códigos cada) agrupados em **capítulos do CID-9**, com diabetes (250.xx) separado | Reduz a cardinalidade; segue Strack et al. (2014), com mais detalhe |
| Idade | Ordinal de 0 a 9 (faixas de 10 anos) | Preserva a ordem |
| Códigos `*_id` | Tratados como categorias (texto) | São códigos, não quantidades |
| Outliers | **Todos mantidos** | São valores plausíveis, e os "outliers" de `number_inpatient` têm 26% de reinternação: é sinal, não ruído |
| Fora das features | `encounter_id`, `readmitted` (removidas); `patient_nbr` fica **só para o split** | Identificadores e coluna espelho do alvo |

**Base consolidada** ([data/processed/base_consolidada.parquet](data/processed/base_consolidada.parquet)): 99.343 internações × 44 colunas (42 features + `patient_nbr` + `target_30d`), sem ausentes. O dicionário completo está em [docs/dicionario_dados.txt](docs/dicionario_dados.txt).

## 5. Estrutura do repositório

```
projeto-reinternacao-diabetes/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/            diabetic_data.csv e IDS_mapping.csv (base original da UCI)
│   └── processed/      base_consolidada.parquet (gerada por src/consolidacao.py)
├── docs/
│   ├── dicionario_dados.txt
│   └── figuras/        gráficos principais do EDA
├── notebooks/
│   └── 01_eda.ipynb    EDA, teste de hipótese e base final (Entrega 1)
├── src/
│   ├── consolidacao.py regras de limpeza (reutilizadas na modelagem e na API)
│   └── dicionario.py   gera o dicionário de dados
├── api/                (Etapa 4)
├── tests/              (Etapa 4)
└── Relatorios/
    └── entrega0/       roteiro, pré-check e resultados da validação da base (Entrega 0)
```

## 6. Como rodar do zero

Pré-requisitos: Python 3.12 e Git.

```bash
git clone <url-do-repositorio>
cd projeto-reinternacao-diabetes

python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Gera a base consolidada (determinístico: rodar de novo gera o mesmo arquivo)
python -m src.consolidacao

# 2. Gera o dicionário de dados
python -m src.dicionario

# 3. Executa o notebook de EDA de ponta a ponta
python -m ipykernel install --user --name reinternacao --display-name "Python (.venv reinternacao)"
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

Os dados brutos já estão em `data/raw/`. Para baixá-los de novo, use a [página da base na UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008): o arquivo `.zip` contém `diabetic_data.csv` e `IDS_mapping.csv`, que vão para `data/raw/`.

Saída esperada do passo 1:

```
Base bruta:       101,766 linhas x 50 colunas | taxa positiva 11.16%
Base consolidada:  99,343 linhas x 44 colunas (42 features + patient_nbr + target_30d) | taxa positiva 11.39%
Ausentes restantes: 0
```

## 7. Pendências e próximos passos

- **Tutoria:** confirmar se os diagnósticos (`diag_1` a `diag_3`) estão disponíveis no momento da alta. Se não estiverem, a Etapa 2 inclui uma análise de sensibilidade sem eles.
- **Etapa 2:** split por paciente (`GroupShuffleSplit` + `StratifiedGroupKFold`), pipeline com `ColumnTransformer`, regressão logística, árvore de decisão e LightGBM contra um `DummyClassifier`, limiar por custo, impacto em reais e plano de teste A/B.
- **Etapa 3:** Optuna, SHAP e testes de viés por raça, sexo e idade.
- **Etapa 4:** API FastAPI, Docker e deploy no Render.

## Limitações

- Dados de 1999 a 2008, de hospitais dos EUA: protocolos e perfis atuais podem ser diferentes.
- Associações encontradas no EDA não são relações de causa.
- O modelo **não é uma ferramenta clínica** e não substitui o julgamento profissional.

## Referências

- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International, 2014, 781670.
- UCI Machine Learning Repository: Diabetes 130-US Hospitals for Years 1999-2008.
- AHRQ, Healthcare Cost and Utilization Project (HCUP), Statistical Briefs #278 e #304.
