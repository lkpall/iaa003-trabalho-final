"""Aplicação Streamlit do trabalho final de Probabilidade e Estatística."""

import streamlit as st

from src.analise import (
    ALPHA,
    CONFIANCA,
    MARGEM_ERRO,
    N_AMOSTRA,
    SEED,
    carregar_dados,
    selecionar_amostra,
)

st.set_page_config(
    page_title="Mortalidade infantil — análise estatística",
    page_icon="📊",
    layout="wide",
)

st.title("Mortalidade de menores de 18 anos no Brasil — 2024")
st.subheader("Amostragem, intervalos de confiança e testes de hipóteses")

st.markdown(
    """
Aplicação desenvolvida para a disciplina **IAA003 — Probabilidade e Estatística para IA**.
Os dados são microdados do **Sistema de Informações sobre Mortalidade (SIM/SUS)**,
disponibilizados pelo Ministério da Saúde. Cada registro representa uma Declaração de
Óbito não fetal de pessoa menor de 18 anos registrada em 2024.

Use o menu lateral para acessar os três painéis: **População**, **Amostra** e
**Inferência estatística**.
"""
)

try:
    df = carregar_dados()
    amostra = selecionar_amostra(df)
except (FileNotFoundError, ValueError) as erro:
    st.error(f"Não foi possível carregar os dados: {erro}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("População", f"{len(df):,}".replace(",", "."))
col2.metric("Amostra AAS", N_AMOSTRA)
col3.metric("Confiança", f"{100 * CONFIANCA:.0f}%")
col4.metric("Significância", f"{100 * ALPHA:.0f}%")

st.info(
    f"Amostra aleatória simples sem reposição, dimensionada com margem de erro de "
    f"{100 * MARGEM_ERRO:.0f} pontos percentuais e selecionada com semente {SEED}. "
    f"A mesma amostra de {len(amostra)} registros é usada em todos os cálculos."
)

st.markdown(
    """
### Fonte e escopo

- **Fonte:** [Portal de Dados Abertos do Ministério da Saúde — SIM](https://dadosabertos.saude.gov.br/dataset/sim).
- **População do estudo:** óbitos não fetais de menores de 18 anos registrados no SIM em 2024 e presentes no recorte analítico.
- **Objetivo:** comparar parâmetros populacionais com estimativas amostrais e aplicar inferência para uma proporção e uma média.
- **Limite de interpretação:** os resultados descrevem registros administrativos de 2024 e não devem ser generalizados automaticamente para outros anos.
"""
)

st.caption("A fundamentação, as fórmulas e as verificações estão em entrega_trabalho.ipynb.")
