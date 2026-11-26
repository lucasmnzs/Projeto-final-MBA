# Projeto Final: previsão de reinternação em até 30 dias (Diabetes 130-US Hospitals)

Roteiro do 1:1 da **Entrega 0** (validação da base externa, 1 hora) e registro das decisões tomadas até aqui.

## 1. Contexto e problema (10 min)

- **Origem dos dados:** UCI Machine Learning Repository, *Diabetes 130-US Hospitals for Years 1999-2008* (Strack et al., 2014), licença CC BY 4.0.
- **Problema:** estimar o risco de reinternação em até 30 dias após a alta, para priorizar o acompanhamento pós-alta.
- **Unidade de análise:** a **internação**, e não o paciente. O objetivo é entender as condições associadas à reinternação, e não prever o destino individual de cada pessoa. Por isso, todas as internações são mantidas.
- **Público-alvo:** gestores hospitalares e equipe de qualidade/cuidado (negócio), com a ciência de dados como consumidora técnica.
- **Por que importa:** reinternação gera custo para o hospital e piora desfechos do paciente.

## 2. Checklist de requisitos universais (15 min)

Resultados do notebook `precheck_entrega0.ipynb`:

| Requisito | Resultado |
|---|---|
| Volume (mín. 10.000) | 101.766 linhas |
| Formato estruturado | CSV |
| Linhas 100% duplicadas | 0 |
| Colunas vazias | nenhuma |
| Target preenchido e categórico | `readmitted` sem nulos; binarizado em `target_30d` (1 = reinterna em até 30 dias) |
| Balanceamento | classe positiva = 11,2% (11.357 internações), acima do mínimo de 5% |
| Dicionário de dados | rascunho gerado pelo notebook; descrições em preenchimento |
| Features com variância | `examide` e `citoglipton` são constantes e serão removidas |

**Baseline de acurácia:** um modelo que sempre prevê "não reinterna" acerta 88,8%. Qualquer acurácia deve ser comparada com esse número.

## 3. Validação de vazamento (15 min)

| Ponto | Situação | Decisão |
|---|---|---|
| **Variáveis do futuro** | 2.423 internações (2,4%) terminam em óbito ou hospice; a taxa de reinternação nelas é de 1,8% | **Remover** essas internações: o acompanhamento pós-alta não se aplica a elas |
| **Dados repetidos** | 71.518 pacientes; 23,5% têm mais de 1 internação | **Manter todas as internações** e dividir treino/teste **por paciente** (`GroupKFold` com `patient_nbr`), inclusive dentro do Optuna |
| **IDs trapaceiros** | A taxa de reinternação varia 1,4 p.p. entre as faixas de `encounter_id` | Sem sinal de vazamento; IDs ficam fora do modelo |
| **Coluna espelho** | `readmitted` e `target_30d` são o mesmo alvo | Ambas ficam fora das features |
| **Mistura de dados** | Pré-processamento que aprende com a base inteira contamina o teste | **Sem imputação estatística**; escalonamento e codificação dentro de um `Pipeline`, depois do split |
| **Atraso da vida real** | O modelo seria usado na **alta** do paciente | Premissa: toda feature existe até a alta. **Pergunta para a tutoria:** os diagnósticos já estão codificados na alta? |

## 4. Tratamento de dados ausentes

- **Só `?` é ausente.** Em `A1Cresult` e `max_glu_serum`, o valor `None` significa *exame não realizado*, que é uma informação real. O arquivo bruto tem 192.849 células com `?`, concentradas em 7 colunas.
- **Limiar de preenchimento de 95%:** colunas abaixo saem. Removidas: `weight`, `payer_code`, `medical_specialty`. Mantém-se 42 features candidatas (antes de ajustes finos).
- **Colunas com poucos ausentes** (`race`, `diag_1`, `diag_2`, `diag_3`): os ausentes viram a categoria `"Desconhecido"`, sem imputação. A alternativa (remover linhas) está medida na seção 8b do notebook.
- **Por que não remover linhas em vez de colunas:** `weight` só está preenchida em 3.197 linhas (3,1%). Exigir linhas completas deixaria, no máximo, essa fração da base.
- **Ausentes disfarçados de código** ("NULL", "Not Mapped", "Unknown/Invalid" nas colunas de admissão e alta): serão tratados como `"Desconhecido"`. A seção 8d do notebook mede quantas linhas são.
- **Diagnósticos:** `diag_1`, `diag_2` e `diag_3` têm centenas de valores únicos e serão agrupados em categorias do CID-9.

### Impacto das regras de limpeza

Preencher com a saída da seção 8b (`Relatorios/impacto_limpeza.csv`):

| Cenário | Linhas | Taxa positiva |
|---|---|---|
| Base original | 101.766 | 11,2% |
| Sem óbito/hospice | | |
| + colunas removidas, ausentes = "Desconhecido" | | |
| + colunas removidas, linhas com ausentes removidas | | |

## 5. KPIs (10 min)

- **Técnico:** **AUC-ROC** (comparação entre modelos) e **recall da classe "reinterna"** no limiar escolhido. F1, precisão, PR-AUC e acurácia serão reportados como contexto.
- **Negócio:** custo evitado de reinternações, calculado como reinternações evitadas multiplicadas por um custo médio por reinternação. **Pendente:** achar uma fonte pública para esse custo e deixar a suposição explícita aqui.

## 6. Plano de modelagem (preliminar)

Problema de **classificação binária**. Três modelos para comparação:

| Modelo | Papel |
|---|---|
| Regressão logística | Baseline interpretável |
| Árvore de decisão | Modelo interpretável por regras |
| Boosting (LightGBM ou XGBoost) | Esperado como o mais forte em dados tabulares; recebe o Optuna e o SHAP |

- **Desbalanceamento (11,2%):** pesos de classe (`class_weight`, `scale_pos_weight`) e limiar de decisão escolhido pelo custo do erro.
- **Validação:** `GroupKFold` por `patient_nbr`, com o pré-processamento dentro do `Pipeline`.
- **Etapa 3:** Optuna, SHAP (3 variáveis mais influentes) e testes de viés por raça, sexo e faixa etária.

**Hipótese candidata ao teste estatístico (Entrega 1):** pacientes com HbA1c medida têm taxa de reinternação diferente dos não medidos. O teste está na seção 6 do notebook.

## 7. Perguntas para a tutoria (10 min)

- Base pública do UCI é aceita como base externa? O volume e o formato passam?
- A unidade de análise ser a internação (e não o paciente), com split por paciente, é uma boa decisão?
- Binarizar o target (`<30` ou não) faz sentido?
- O limiar de 95% de preenchimento e a categoria "Desconhecido" para os ausentes são aceitáveis?
- Os diagnósticos já estão codificados no momento da alta (premissa de "atraso da vida real")?
- Posso usar raça, sexo e idade nos testes de viés da Etapa 3, mesmo sendo atributos sensíveis?
- Posso seguir com a Etapa 4 (API)?

## 8. Próximos passos (5 min)

Confirmar a bandeira verde, combinar o prazo e criar a pasta `/Relatórios` no GitHub com o registro dessa validação.

---

## Como rodar o pré-check

1. Coloque `diabetic_data.csv` e `IDS_mapping.csv` na pasta `data/`.
2. Abra `precheck_entrega0.ipynb` e execute todas as células.
3. Os resultados ficam na pasta `Relatorios/`: `distribuicao_target.png`, `impacto_limpeza.csv`, `dicionario_dados_rascunho.csv` e `checklist_entrega0.csv`.

No checklist final, **OK** significa que passou, **DECISÃO** que há uma decisão tomada para validar, e **ATENÇÃO** que há uma pendência.
