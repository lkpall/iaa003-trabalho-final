"""Painel 1 — análise descritiva da população."""

import pandas as pd
import streamlit as st

from src.analise import carregar_dados
from src.dashboard import (
    aplicar_filtros,
    exibir_distribuicao_qualitativa,
    exibir_distribuicao_quantitativa,
    exibir_idade_por_circobito,
    exibir_indicadores,
    filtros_descritivos,
)

st.set_page_config(page_title="Painel 1 — População", page_icon="👥", layout="wide")
st.title("Painel 1 — Análise descritiva da população")
st.caption(
    "Parâmetros calculados diretamente com todos os registros que atendem aos filtros. "
    "Sem filtros, são utilizados os 46.880 registros da população do estudo."
)

df = carregar_dados()
dados = aplicar_filtros(df, filtros_descritivos("pop"))
if dados.empty:
    st.warning("Nenhum registro atende à combinação de filtros selecionada.")
    st.stop()

exibir_indicadores(dados)
aba_numerica, aba_categorica, aba_relacao, aba_ausencias = st.tabs(
    ["Quantitativas", "Qualitativas", "Idade × circunstância", "Dados ausentes"]
)

with aba_numerica:
    exibir_distribuicao_quantitativa(dados, "pop", populacao=True)
    st.caption(
        "Para a população, variância e desvio-padrão usam denominador N. "
        "A moda pode apresentar múltiplos valores. O código 99 da idade materna foi tratado como ausente."
    )

with aba_categorica:
    exibir_distribuicao_qualitativa(dados, "pop")
    st.caption(
        "O percentual do total inclui as ausências no denominador; o percentual dos válidos as exclui. "
        "A categoria 'Não informado' é exibida explicitamente."
    )

with aba_relacao:
    exibir_idade_por_circobito(dados)
    st.markdown(
        "O boxplot permite comparar medianas, dispersão e valores extremos. "
        "Idades entre 0 e 17 anos são válidas; pontos extremos não são automaticamente erros."
    )

with aba_ausencias:
    ausencias = pd.DataFrame(
        {
            "Variável": dados.columns,
            "Ausentes": [int(dados[coluna].isna().sum()) for coluna in dados.columns],
            "% ausentes": [100 * dados[coluna].isna().mean() for coluna in dados.columns],
        }
    ).sort_values("% ausentes", ascending=False)
    st.dataframe(
        ausencias.style.format({"% ausentes": "{:.2f}%"}),
        width="stretch",
        hide_index=True,
    )
    st.markdown(
        "As ausências em escolaridade e variáveis maternas seguem regras de preenchimento da Declaração "
        "de Óbito. Elas não foram imputadas nem usadas como critério para selecionar a amostra."
    )
