"""Painel 2 — análise descritiva da amostra e comparação com a população."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analise import (
    N_AMOSTRA,
    ROTULOS_VARIAVEIS,
    SEED,
    carregar_dados,
    medidas_descritivas,
    selecionar_amostra,
)
from src.dashboard import (
    aplicar_filtros,
    exibir_distribuicao_qualitativa,
    exibir_distribuicao_quantitativa,
    exibir_idade_por_circobito,
    exibir_indicadores,
    filtros_descritivos,
)

st.set_page_config(page_title="Painel 2 — Amostra", page_icon="🎲", layout="wide")
st.title("Painel 2 — Análise descritiva da amostra")
st.caption(
    f"AAS sem reposição com n = {N_AMOSTRA} e semente {SEED}. As estatísticas amostrais usam "
    "exclusivamente os registros selecionados; a população aparece somente como referência comparativa."
)

df = carregar_dados()
amostra = selecionar_amostra(df)
filtros = filtros_descritivos("amo")
dados = aplicar_filtros(amostra, filtros)
populacao_comparavel = aplicar_filtros(df, filtros)

if dados.empty:
    st.warning("Nenhum registro amostral atende à combinação de filtros selecionada.")
    st.stop()

exibir_indicadores(dados)
aba_numerica, aba_categorica, aba_relacao = st.tabs(
    ["Quantitativas e comparação", "Qualitativas", "Idade × circunstância"]
)

with aba_numerica:
    variavel = exibir_distribuicao_quantitativa(dados, "amo", populacao=False)
    st.subheader("Comparação entre população e amostra")
    pop = medidas_descritivas(populacao_comparavel[variavel], populacao=True)
    amo = medidas_descritivas(dados[variavel], populacao=False)
    linhas = []
    for medida in ["media", "mediana", "desvio_padrao", "q1", "q3", "minimo", "maximo"]:
        linhas.append(
            {
                "Medida": medida.replace("_", " ").capitalize(),
                "População": pop.get(medida, np.nan),
                "Amostra": amo.get(medida, np.nan),
                "Diferença (amostra − população)": amo.get(medida, np.nan)
                - pop.get(medida, np.nan),
            }
        )
    st.dataframe(
        pd.DataFrame(linhas).style.format(
            {"População": "{:.3f}", "Amostra": "{:.3f}", "Diferença (amostra − população)": "{:.3f}"},
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )

    proporcao_pop = populacao_comparavel["CIRCOBITO"].mean()
    proporcao_amo = dados["CIRCOBITO"].mean()
    comparacao_p = pd.DataFrame(
        {
            "Indicador": ["Proporção de óbitos não naturais"],
            "População": [proporcao_pop],
            "Amostra": [proporcao_amo],
            "Diferença (pontos percentuais)": [100 * (proporcao_amo - proporcao_pop)],
        }
    )
    st.dataframe(
        comparacao_p.style.format(
            {"População": "{:.2%}", "Amostra": "{:.2%}", "Diferença (pontos percentuais)": "{:.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Comparar as formas das distribuições"):
        pop_plot = populacao_comparavel[[variavel]].dropna().assign(Origem="População")
        amo_plot = dados[[variavel]].dropna().assign(Origem="Amostra")
        combinado = pd.concat([pop_plot, amo_plot], ignore_index=True)
        grafico = px.histogram(
            combinado,
            x=variavel,
            color="Origem",
            barmode="overlay",
            histnorm="probability",
            opacity=0.55,
            nbins=18 if variavel == "IDADE" else 30,
            labels={variavel: ROTULOS_VARIAVEIS[variavel]},
            title="Distribuições normalizadas para permitir a comparação",
        )
        grafico.update_layout(yaxis_title="Proporção", bargap=0.04)
        st.plotly_chart(grafico, width="stretch")
        st.caption("As diferenças entre estimativas amostrais e parâmetros populacionais refletem variabilidade amostral.")

with aba_categorica:
    exibir_distribuicao_qualitativa(dados, "amo")

with aba_relacao:
    exibir_idade_por_circobito(dados)

st.info(
    "Os filtros desta página também são aplicados à referência populacional para manter a comparação "
    "na mesma subpopulação. Eles não alteram a amostra nem os resultados oficiais do Painel 3."
)
