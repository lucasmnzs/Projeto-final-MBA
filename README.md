# Previsão de reinternação em até 30 dias (pacientes diabéticos)

> **API:** [`https://reinternacao-diabetes-api.onrender.com`](https://reinternacao-diabetes-api.onrender.com) (documentação interativa em [`/docs`](https://reinternacao-diabetes-api.onrender.com/docs))

Projeto Final do MBA, Caminho 4 (base própria e deploy de API). Base: **Diabetes 130-US Hospitals for Years 1999-2008** ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008); Strack et al., 2014; licença CC BY 4.0).

**Status:** Entrega 0 validada · Entrega 1 (Etapa 1: diagnóstico e preparação) concluída · **Entrega 2: Etapas 2 (modelagem e inteligência de negócio), 3 (otimização e IA responsável) e 4 (API e deploy) concluídas**.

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
  - *Premissas (Etapa 2, todas com análise de sensibilidade):* custo médio de **US$ 15.200** por reinternação em 30 dias (Weiss e Jiang, 2021: AHRQ/HCUP, [Statistical Brief #278](https://hcup-us.ahrq.gov/reports/statbriefs/sb278-Conditions-Frequent-Readmissions-By-Payer-2018.jsp), dados de 2018; faixa por pagador de US$ 10.900 a 16.400); acompanhamento pós-alta evita **18%** das reinternações (Leppin et al., 2014, meta-análise: RR 0,82, IC 95% 0,73 a 0,91); custo de **US$ 450** por paciente para um acompanhamento pós-alta de 30 dias, uma estimativa conservadora: as referências consultadas ficam entre US$ 220 e US$ 381 por paciente (Gardner et al., 2014: US$ 298 no Care Transitions Intervention; CMS, 2025: US$ 220 a US$ 299 pagos pelo Medicare pela gestão da transição de 30 dias; Kripalani et al., 2019: US$ 381 com enfermeiro coordenador). A justificativa completa está na seção 7.1 do [notebook 02](notebooks/02_modelagem.ipynb). Os valores ficam em dólar porque os dados e os custos são de hospitais dos EUA.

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
| Diagnósticos fora do modelo | `diag_1_grupo` a `diag_3_grupo` e `number_diagnoses` ficam na base (usados no EDA), mas **não entram no modelo** (decisão da Etapa 2) | A codificação CID normalmente só é concluída depois da alta, e o modelo é usado **na** alta: usar essas colunas seria vazamento por "atraso da vida real" |

**Base consolidada** ([data/processed/base_consolidada.parquet](data/processed/base_consolidada.parquet)): 99.343 internações × 44 colunas (42 features + `patient_nbr` + `target_30d`), sem ausentes. O modelo da Etapa 2 usa **38** dessas features (sem as 4 de diagnóstico). O modelo final (Etapa 3) usa **37**, porque a raça foi retirada (seção 6). O dicionário completo está em [docs/dicionario_dados.txt](docs/dicionario_dados.txt).

## 5. Modelagem e inteligência de negócio (Etapa 2)

Detalhes em [notebooks/02_modelagem.ipynb](notebooks/02_modelagem.ipynb). O código reutilizável (features, split, pipelines, métricas e impacto) está em [src/modelagem.py](src/modelagem.py).

**Método:** teste de 20% separado **por paciente** e estratificado (nenhum paciente nos dois lados). Validação cruzada de 5 folds também agrupada por paciente, com o pré-processamento dentro do `Pipeline`. Três modelos contra um baseline, todos com `class_weight="balanced"`.

| Modelo | AUC-ROC (CV, média ± dp) | AUC-ROC (teste) | PR-AUC (teste) |
|---|---|---|---|
| Dummy (taxa base) | 0,500 | 0,500 | 0,114 |
| Regressão logística | 0,660 ± 0,009 | 0,656 | 0,202 |
| Árvore de decisão | 0,652 ± 0,008 | 0,647 | 0,191 |
| **LightGBM (escolhido)** | **0,664 ± 0,007** | **0,665** | **0,212** |

**Escolha:** o LightGBM tem o melhor AUC e PR-AUC, é estável e não sobreajusta (o AUC do teste é igual ao da validação cruzada). A vantagem sobre a regressão logística é pequena, e a logística fica como plano B interpretável. Um AUC de cerca de 0,66 é o patamar típico de reinternação em 30 dias: o modelo serve para **priorizar** o acompanhamento, e não para decidir sozinho.

**Impacto financeiro (teste, 19.870 altas):** o limiar foi escolhido pelo resultado financeiro nas previsões fora da amostra do **treino** (0,60). Com ele, o hospital acompanha **15,4%** das altas e alcança **30,9%** dos pacientes que reinternariam. A precisão é de **22,9%**, o dobro da taxa base.

| Estratégia | Altas acompanhadas | Resultado líquido por 1.000 altas |
|---|---|---|
| Ninguém (sem programa) | 0% | US$ 0 |
| Todos | 100% | −US$ 138.396 |
| Regra: ≥ 1 internação prévia | 33,4% | −US$ 178 |
| Sorteio (mesma quantidade do modelo) | 15,4% | −US$ 20.326 |
| Regressão logística | 15,6% | US$ 23.588 |
| **LightGBM** | **15,4%** | **US$ 27.041** (ROI de 39%) |

![Resultado por estratégia](docs/figuras/e2_estrategias.png)

- Num hospital com 10 mil altas de diabéticos por ano, o modelo vale cerca de **US$ 270 mil por ano**. **Reduzir os falsos negativos em 10%** acrescentaria cerca de **US$ 180 mil por ano**, porque cada paciente de risco encontrado vale US$ 2.286 líquidos, contra US$ 450 de cada acompanhamento desnecessário evitado.
- **Sensibilidade:** o resultado é positivo em 25 de 27 combinações de premissas (os outros 2 ficam perto de zero). A premissa que mais pesa é a eficácia do acompanhamento.

**Plano de teste A/B:** randomização 1:1 **por paciente** entre os sinalizados pelo modelo: (A) cuidado usual × (B) cuidado usual + acompanhamento pós-alta (ligação em até 72 h, revisão de medicação, consulta em até 7 dias). A métrica principal é a reinternação em 30 dias, analisada por intenção de tratar com teste z de duas proporções. As métricas de proteção são mortalidade e satisfação. Para detectar a queda esperada de 22,9% para 18,7% (α = 5%, poder de 80%), são necessários **1.525 pacientes por grupo**, então a recomendação é rodar o teste em vários hospitais da rede. O notebook também traz uma variante que compara o modelo com o critério atual, com a mesma capacidade de acompanhamento.

## 6. Otimização e IA responsável (Etapa 3)

Detalhes em [notebooks/03_otimizacao_ia_responsavel.ipynb](notebooks/03_otimizacao_ia_responsavel.ipynb). As funções de SHAP e de viés estão em [src/ia_responsavel.py](src/ia_responsavel.py).

**Optuna:** 50 tentativas (amostrador TPE com interrupção antecipada), otimizando o AUC-ROC nos **mesmos 5 folds agrupados por paciente** da Etapa 2.

| Modelo | AUC (CV) | AUC (teste) | AUC (treino) | Limiar | Acompanhados | Líquido por 1.000 altas |
|---|---|---|---|---|---|---|
| LightGBM da Etapa 2 | 0,664 | 0,665 | 0,743 | 0,60 | 15,4% | US$ 27.041 |
| LightGBM otimizado, com raça | 0,668 | 0,665 | 0,693 | 0,59 | 17,7% | US$ 26.420 |
| **LightGBM otimizado, sem raça (final)** | **0,668** | **0,665** | **0,693** | **0,61** | **15,0%** | **US$ 26.097** |

- O ganho de AUC na validação cruzada (+0,004) **não se confirmou no teste**: a diferença é de −0,0002, com IC 95% por bootstrap de pacientes de −0,003 a +0,003. Os dois modelos são equivalentes em ordenação e em resultado financeiro.
- O ganho real foi em **robustez**: a distância entre o AUC de treino e o de teste caiu de 0,078 para 0,028 (árvores menores e mais regularização). O modelo otimizado foi mantido, porque foi escolhido pela validação cruzada, como planejado, e não pelo teste.
- **Conclusão:** o modelo chegou ao teto destas variáveis. A próxima melhora depende de dados novos (apoio social, adesão, consulta pós-alta), e não de mais ajuste.

**A raça no modelo: versão com e sem raça.** Como a raça é um atributo sensível, o modelo otimizado foi treinado de novo sem ela, com os mesmos hiperparâmetros, o mesmo split e o limiar escolhido de novo no treino.
- **Empate em tudo:** AUC de 0,6646 sem raça contra 0,6650 com raça no teste (diferença de −0,0004, IC 95% de −0,0013 a +0,0007). A decisão de acompanhar ou não é a mesma em **97,2%** das altas, e o resultado financeiro fica na mesma faixa. A pequena diferença em dólar vem do limiar (0,61 contra 0,59): no mesmo limiar de 0,59, o modelo sem raça daria US$ 26.588 por 1.000 altas.
- **Decisão: a raça foi retirada do modelo final.** Uma variável sensível que não melhora a previsão só traz risco: com ela, dois pacientes iguais em tudo, menos na raça, poderiam receber escores diferentes, sem nenhum ganho em troca. A API continua aceitando o campo `race`, por ser parte do formato da base original, mas o modelo não o usa.

**SHAP: as 3 variáveis que mais pesam no modelo final** (juntas, 57% da importância):

| # | Variável | Importância | Efeito |
|---|---|---|---|
| 1 | Internações no ano anterior (`number_inpatient`) | 31% | Nenhuma internação reduz o risco; cada internação a mais o aumenta (H1) |
| 2 | Destino da alta (`discharge_disposition_id`) | 20% | Casa reduz o risco; reabilitação, outra instituição, outro hospital ou instituição de enfermagem aumentam (H5) |
| 3 | Faixa etária (`age`) | 6% | Risco bem menor abaixo dos 20 anos e levemente maior a partir dos 60 (H3) |

![SHAP: importância das variáveis](docs/figuras/e3_shap_importancia.png)

**Testes de viés (sexo, faixa etária e raça, no teste, com o modelo final e o limiar de 0,61):**
- **Sexo: sem viés.** Mesma taxa de sinalização (15,0% e 14,9%), recall e taxa de falsos positivos sem diferença significativa (p = 0,12 e p = 0,40) e mesmo AUC (0,663 e 0,666).
- **Faixa etária: alerta no recall.** A partir dos 40 anos, a sinalização acompanha o risco real, mas o modelo encontra 50% das reinternações abaixo dos 40 anos e só de 25% a 28% a partir dos 60 (p < 0,001; razão de 0,49 a 0,57 contra o melhor grupo). A causa é o AUC mais baixo entre os idosos (0,62 contra 0,75), cujo risco depende de fatores ausentes na base. **Recomendações:** monitorar recall e AUC por faixa, estratificar o teste A/B por idade e buscar variáveis de fragilidade.
- **Raça (Caucasian e AfricanAmerican): sem viés de acesso.** Os dois grupos têm risco real parecido (11,7% e 10,9%) e são sinalizados na mesma proporção (15,1% e 15,7%). O recall não difere significativamente (30,5% e 27,3%; p = 0,23; razão de 0,89). A taxa de falsos positivos é um pouco maior entre os afro-americanos (14,3% contra 13,1%; p = 0,08), ou seja, alguns acompanhamentos desnecessários a mais.
- **O modelo ordena o risco um pouco pior entre os afro-americanos** (AUC de 0,632 contra 0,668). **Essa diferença não vem da variável raça:** ela é praticamente a mesma no modelo com raça e no modelo sem raça (−0,037 e −0,036). Vem do fato de as outras variáveis explicarem uma parte menor do risco desse grupo, o mesmo padrão dos idosos. **Recomendações:** monitorar recall, taxa de falsos positivos e AUC por raça em produção (a raça fica fora do modelo, mas continua no prontuário, o que permite a auditoria), estratificar o teste A/B também por raça e buscar variáveis sociais.
- Hispanic, Other e Asian somam 4% das altas, com 13 a 45 reinternações cada no teste: são pequenos demais para conclusões e ficaram fora da comparação.

![Viés por raça](docs/figuras/e3_vies_raca.png)

**Modelo final (versão 1.1.0, sem raça):** [api/modelo/modelo_reinternacao.joblib](api/modelo/modelo_reinternacao.joblib) (pipeline completo + limiar 0,61), com metadados em [api/modelo/metadados.json](api/modelo/metadados.json).

## 7. Produtização e deploy (Etapa 4)

O modelo final é servido por uma **API FastAPI** ([api/main.py](api/main.py)) empacotada em **Docker** ([Dockerfile](Dockerfile)) e publicada no **Render**. A API recebe os dados da alta **no formato da base original** e aplica as mesmas regras de limpeza do treino ([src/consolidacao.py](src/consolidacao.py)). Um teste automatizado confirma que, partindo do CSV bruto, a API chega exatamente ao mesmo escore do modelo.

| Rota | O que faz |
|---|---|
| `GET /` | Informações da API e um exemplo de entrada |
| `GET /saude` | Verificação de saúde (usada pelo Render) |
| `GET /modelo` | Metadados: features, limiar, métricas de teste, premissas financeiras e versões |
| `GET /exemplos` | Lista os pacientes fictícios de exemplo, com os dados e o link da previsão de cada um |
| `GET /exemplos/{nome}` | Previsão de um paciente de exemplo; abre direto no navegador |
| `POST /prever` | Risco de **uma** alta: escore, decisão (`acompanhar`), recomendação e os 5 fatores que mais pesaram (SHAP) |
| `POST /prever/lote` | O mesmo para até 1.000 altas, com o total a acompanhar |

Altas por óbito ou hospice e valores fora do domínio (ex.: `gender = "X"`, `number_inpatient = -1`) são recusados com HTTP 422.

### Teste rápido pelo navegador (sem instalar nada)

As rotas `GET` abrem direto no navegador, com um clique:

| Link | O que mostra |
|---|---|
| [/exemplos](https://reinternacao-diabetes-api.onrender.com/exemplos) | Os seis pacientes fictícios de exemplo, cada um com o link da sua previsão |
| [/exemplos/05_paciente_jovem_alto_risco](https://reinternacao-diabetes-api.onrender.com/exemplos/05_paciente_jovem_alto_risco) | A previsão de um paciente de exemplo: escore, decisão e os 5 fatores que mais pesaram |
| [/docs](https://reinternacao-diabetes-api.onrender.com/docs) | Documentação **interativa**: dá para enviar qualquer paciente e ver a resposta |
| [/redoc](https://reinternacao-diabetes-api.onrender.com/redoc) | A mesma documentação, em formato de leitura (sem botão de testar) |
| [/modelo](https://reinternacao-diabetes-api.onrender.com/modelo) | Ficha do modelo: métricas, limiar, premissas financeiras e hiperparâmetros |
| [/saude](https://reinternacao-diabetes-api.onrender.com/saude) | Se a API está no ar e se o modelo carregou |

`/prever` e `/prever/lote` não abrem como link: o navegador, ao abrir um link, faz um `GET` ("me mostre algo"), e essas rotas são `POST` ("receba estes dados e me devolva o resultado"). Abrir `/prever` no navegador dá erro 405 (método não permitido). Para elas, use o `/docs`, o script ou outro programa (ver abaixo).

No plano gratuito do Render, o serviço "dorme" sem uso: o primeiro link pode levar cerca de 1 minuto para abrir.

### Exemplo de requisição

Corpo em [api/exemplo_requisicao.json](api/exemplo_requisicao.json). Os medicamentos omitidos valem `"No"`:

```bash
curl -X POST https://reinternacao-diabetes-api.onrender.com/prever \
     -H "Content-Type: application/json" \
     -d @api/exemplo_requisicao.json
```

Ou com o script de exemplo (só biblioteca padrão): `python api/exemplo_requisicao.py https://reinternacao-diabetes-api.onrender.com`

Resposta:

```json
{
  "id_alta": "exemplo-001",
  "escore": 0.697,
  "limiar": 0.61,
  "acompanhar": true,
  "recomendacao": "Incluir no acompanhamento pós-alta: ligação de enfermagem em até 72 h, revisão de medicação e consulta em até 7 dias.",
  "principais_fatores": [
    {"variavel": "number_inpatient", "descricao": "Internações no ano anterior", "valor": "3",
     "efeito": "aumenta o risco", "contribuicao": 0.6102},
    {"variavel": "discharge_disposition_id", "descricao": "Destino da alta",
     "valor": "3 (Discharged/transferred to SNF)", "efeito": "aumenta o risco", "contribuicao": 0.1818},
    {"variavel": "number_emergency", "descricao": "Idas à emergência no ano anterior", "valor": "1",
     "efeito": "aumenta o risco", "contribuicao": 0.0697},
    {"variavel": "A1Cresult", "descricao": "Resultado da HbA1c", "valor": ">8",
     "efeito": "reduz o risco", "contribuicao": -0.0647},
    {"variavel": "num_medications", "descricao": "Nº de medicamentos na internação", "valor": "18",
     "efeito": "aumenta o risco", "contribuicao": 0.0464}
  ],
  "versao_modelo": "1.1.0"
}
```

O escore serve para **ordenar** os pacientes e não é uma probabilidade calibrada. A decisão vem do limiar escolhido pelo resultado financeiro (Etapa 2/3).

### Como enviar o seu próprio paciente

A API calcula o escore na hora, a partir dos dados recebidos. Se você rodar o script sem indicar um arquivo, ele envia sempre o mesmo paciente (o de `exemplo_requisicao.json`) e por isso devolve sempre o mesmo resultado. O modelo é determinístico: o mesmo paciente recebe sempre o mesmo escore. Para testar outros pacientes:

1. **Pelo navegador (`/docs`)**, o jeito mais fácil de explorar: abra [https://reinternacao-diabetes-api.onrender.com/docs](https://reinternacao-diabetes-api.onrender.com/docs), clique em `POST /prever` → **Try it out**, altere os valores do JSON e clique em **Execute**. A resposta aparece logo abaixo. Para partir de um paciente de exemplo, copie os `dados` dele em [/exemplos](https://reinternacao-diabetes-api.onrender.com/exemplos) e cole no lugar do JSON.
2. **Pelo script, com os pacientes de exemplo ou com os seus**: o script aceita, depois da URL, um ou mais arquivos JSON ou uma pasta. Cada arquivo descreve uma alta, no mesmo formato de [api/exemplo_requisicao.json](api/exemplo_requisicao.json). Para criar um paciente seu, copie um dos arquivos de exemplo e altere os valores.

   ```bash
   # um paciente
   python api/exemplo_requisicao.py https://reinternacao-diabetes-api.onrender.com api/exemplos/06_paciente_alto_risco.json
   # todos os pacientes de exemplo, do menor para o maior risco
   python api/exemplo_requisicao.py https://reinternacao-diabetes-api.onrender.com api/exemplos
   # um arquivo seu (para a API local, use http://localhost:8000)
   python api/exemplo_requisicao.py https://reinternacao-diabetes-api.onrender.com meu_paciente.json
   ```

3. **De qualquer sistema** (outro programa, Postman, curl, um front-end): basta fazer um `POST` com o JSON do paciente. É assim que o sistema de alta de um hospital usaria a API. Para vários pacientes de uma vez, use `POST /prever/lote`, com as altas dentro de `"altas": [...]`.

#### Pacientes de exemplo

A pasta [api/exemplos/](api/exemplos/) traz seis pacientes **fictícios**, montados para mostrar como o escore muda com o perfil. Os mesmos pacientes estão na API, em [/exemplos](https://reinternacao-diabetes-api.onrender.com/exemplos): clique no nome de um paciente na tabela para ver a previsão ao vivo. Escores com o modelo 1.1.0 (sem raça) e limiar de 0,61:

| Paciente (link da previsão) | Perfil | Escore | Decisão |
|---|---|---|---|
| [01_paciente_baixo_risco](https://reinternacao-diabetes-api.onrender.com/exemplos/01_paciente_baixo_risco) | 40 a 50 anos, nenhuma internação anterior, 2 dias internado, alta para casa | 0,271 | cuidado usual |
| [02_paciente_idoso_baixo_risco](https://reinternacao-diabetes-api.onrender.com/exemplos/02_paciente_idoso_baixo_risco) | 70 a 80 anos, nenhuma internação anterior, 3 dias internado, alta para casa | 0,339 | cuidado usual |
| [03_paciente_intermediario](https://reinternacao-diabetes-api.onrender.com/exemplos/03_paciente_intermediario) | 50 a 60 anos, 1 internação anterior, 4 dias internado, alta para casa | 0,527 | cuidado usual |
| [04_paciente_no_limiar](https://reinternacao-diabetes-api.onrender.com/exemplos/04_paciente_no_limiar) | 60 a 70 anos, 1 internação e 1 ida à emergência no ano anterior, 5 dias internado, alta com home care | 0,612 | acompanhar |
| [05_paciente_jovem_alto_risco](https://reinternacao-diabetes-api.onrender.com/exemplos/05_paciente_jovem_alto_risco) | 30 a 40 anos, 4 internações e 2 idas à emergência no ano anterior | 0,783 | acompanhar |
| [06_paciente_alto_risco](https://reinternacao-diabetes-api.onrender.com/exemplos/06_paciente_alto_risco) | 80 a 90 anos, 6 internações e 3 idas à emergência no ano anterior, alta para SNF | 0,813 | acompanhar |

O que a tabela mostra:

- **A idade sozinha não decide.** O idoso sem internações anteriores (02) fica abaixo do limiar, e o paciente de 30 a 40 anos com histórico de internações (05) fica bem acima. O histórico de internações (`number_inpatient`) é o fator que mais pesa nos seis casos.
- **Os casos 03 e 04 ficam perto do limiar.** Pequenas diferenças de perfil mudam a decisão. O caso 04 fica logo acima do limiar e entra no acompanhamento.
- Os perfis são ilustrativos e não vêm de pacientes reais. Testes automatizados ([tests/test_api.py](tests/test_api.py)) conferem que cada arquivo continua válido, que a decisão de cada um bate com esta tabela e que `GET /exemplos/{nome}` devolve exatamente o mesmo resultado que o `POST /prever`. Se o modelo for retreinado, a tabela precisa ser revisada.

### Rodar localmente

```bash
# Sem Docker
uvicorn api.main:app --reload          # http://localhost:8000/docs
python -m pytest                       # 22 testes da API

# Com Docker (a mesma imagem que o Render constrói)
docker build -t reinternacao-api .
docker run -p 8000:8000 reinternacao-api
python api/exemplo_requisicao.py       # chama http://localhost:8000
```

### Deploy no Render

O repositório já traz o [Dockerfile](Dockerfile) na raiz e um blueprint ([render.yaml](render.yaml)). A imagem leva só `src/`, `api/` (com o modelo) e `data/raw/IDS_mapping.csv` (ver [.dockerignore](.dockerignore)), e instala só [api/requirements.txt](api/requirements.txt), com as mesmas versões do treino.

1. Envie o repositório para o GitHub, incluindo `api/modelo/modelo_reinternacao.joblib`.
2. No Render: **New → Blueprint**, conecte o repositório e escolha a branch. O Render lê o `render.yaml` e cria o serviço web (Docker, plano gratuito, health check em `/saude`). Outra opção é **New → Web Service**, com *Runtime: Docker*.
3. Aguarde o build. O Render define a porta pela variável `PORT`, que o Dockerfile já usa.
4. Teste: abra `https://reinternacao-diabetes-api.onrender.com/docs` ou rode `python api/exemplo_requisicao.py https://reinternacao-diabetes-api.onrender.com`.
5. Atualize a URL no topo deste README.

No plano gratuito, o serviço "dorme" depois de um tempo sem uso, e a primeira chamada pode levar cerca de 1 minuto.

## 8. Estrutura do repositório

```
projeto-reinternacao-diabetes/
├── README.md
├── requirements.txt    dependências do projeto inteiro (análise, modelagem, API e testes)
├── Dockerfile          imagem da API (Etapa 4)
├── render.yaml         blueprint do deploy no Render
├── pytest.ini
├── data/
│   ├── raw/            diabetic_data.csv e IDS_mapping.csv (base original da UCI)
│   └── processed/      base_consolidada.parquet (gerada por src/consolidacao.py)
├── docs/
│   ├── dicionario_dados.txt
│   └── figuras/        gráficos do EDA, da modelagem (e2_*) e da Etapa 3 (e3_*)
├── notebooks/
│   ├── 01_eda.ipynb          EDA, teste de hipótese e base final (Entrega 1)
│   ├── 02_modelagem.ipynb    modelos, impacto financeiro e plano de teste A/B (Etapa 2)
│   └── 03_otimizacao_ia_responsavel.ipynb   Optuna, SHAP, viés e modelo final (Etapa 3)
├── src/
│   ├── consolidacao.py regras de limpeza (reutilizadas na modelagem e na API)
│   ├── dicionario.py   gera o dicionário de dados
│   ├── modelagem.py    features, split por paciente, pipelines, métricas e impacto financeiro
│   └── ia_responsavel.py  SHAP por variável original e métricas de viés por grupo
├── api/
│   ├── main.py         rotas FastAPI
│   ├── esquemas.py     validação de entrada e formato de saída (Pydantic)
│   ├── servico.py      carrega o modelo e gera escore, decisão e explicação SHAP
│   ├── requirements.txt  dependências mínimas da imagem Docker
│   ├── exemplo_requisicao.json / .py   exemplo de requisição
│   ├── exemplos/        6 pacientes fictícios, do menor para o maior risco (servidos em GET /exemplos)
│   └── modelo/         modelo final (joblib) e metadados.json
├── tests/
│   └── test_api.py     testes da API, inclusive a consistência com o modelo
└── Relatorios/
    └── entrega0/       roteiro, pré-check e resultados da validação da base (Entrega 0)
```

## 9. Como rodar do zero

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

# 4. Executa o notebook de modelagem (Etapa 2; cerca de 2 minutos)
python -m nbconvert --to notebook --execute --inplace notebooks/02_modelagem.ipynb

# 5. Executa a otimização e a IA responsável (Etapa 3; cerca de 5 minutos) e salva o modelo final
python -m nbconvert --to notebook --execute --inplace notebooks/03_otimizacao_ia_responsavel.ipynb

# 6. Testa e sobe a API (Etapa 4)
python -m pytest
uvicorn api.main:app --reload
```

Os dados brutos já estão em `data/raw/`. Para baixá-los de novo, use a [página da base na UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008): o arquivo `.zip` contém `diabetic_data.csv` e `IDS_mapping.csv`, que vão para `data/raw/`.

Saída esperada do passo 1:

```
Base bruta:       101,766 linhas x 50 colunas | taxa positiva 11.16%
Base consolidada:  99,343 linhas x 44 colunas (42 features + patient_nbr + target_30d) | taxa positiva 11.39%
Ausentes restantes: 0
```

## 10. Próximos passos

- **Piloto e teste A/B** (plano na Etapa 2), estratificado por faixa etária, para medir a eficácia real do acompanhamento.
- **Monitoramento em produção:** taxa de sinalização, recall e AUC por faixa etária, sexo e raça, e a distribuição das variáveis de entrada (*drift*).
- **Novas variáveis** (fragilidade, apoio social, consulta pós-alta marcada), que são o caminho para passar do teto atual de AUC.

## Limitações

- Dados de 1999 a 2008, de hospitais dos EUA: protocolos e perfis atuais podem ser diferentes.
- Associações encontradas no EDA não são relações de causa.
- O modelo **não é uma ferramenta clínica** e não substitui o julgamento profissional.
- O poder de discriminação é moderado (AUC de cerca de 0,66): parte do que causa reinternação (apoio em casa, adesão, acesso a consulta) não está nos dados.
- O impacto financeiro depende de premissas da literatura, principalmente da eficácia do acompanhamento. O teste A/B foi desenhado para medi-la no próprio hospital.
- O recall é menor entre os pacientes de 60 anos ou mais (ver Etapa 3), e o modelo ordena o risco um pouco pior entre os afro-americanos, mesmo sem usar a raça. Na auditoria por raça, só Caucasian e AfricanAmerican têm amostra para conclusões.
- Os escores não são probabilidades calibradas (por causa do peso de classe). Para decidir, vale o limiar, e não o valor do escore.

## Referências

- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International, 2014, 781670.
- UCI Machine Learning Repository: Diabetes 130-US Hospitals for Years 1999-2008.
- Weiss, A. J.; Jiang, H. J. (2021). *Overview of Clinical Conditions With Frequent and Costly Hospital Readmissions by Payer, 2018.* HCUP Statistical Brief #278. AHRQ.
- AHRQ, Healthcare Cost and Utilization Project (HCUP), Statistical Brief #304.
- Leppin, A. L. et al. (2014). *Preventing 30-Day Hospital Readmissions: A Systematic Review and Meta-analysis of Randomized Trials.* JAMA Internal Medicine, 174(7), 1095-1107.
- Gardner, R. et al. (2014). *Is Implementation of the Care Transitions Intervention Associated with Cost Avoidance After Hospital Discharge?* Journal of General Internal Medicine, 29(6), 878-884.
- CMS (2025). Medicare Physician Fee Schedule, CY 2026: regra final CMS-1832-F e arquivo de RVUs RVU26A (CPT 99495 e 99496).
- Kripalani, S. et al. (2019). *A Transition Care Coordinator Model Reduces Hospital Readmissions and Costs.* Contemporary Clinical Trials, 81, 55-61.
- Coors, M. et al. (2025). *Cost-effectiveness and cost-utility analysis of a nurse-led, transitional care model to improve care coordination for patients with cardiovascular diseases: results from the "Cardiolotse" study.* The European Journal of Health Economics, 26(5), 697-710.
