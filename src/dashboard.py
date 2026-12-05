"""Componentes visuais reutilizados nos painéis descritivos."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analise import (
    MAPAS_ROTULOS,
    ROTULOS_VARIAVEIS,
    frequencia_qualitativa,
    medidas_descritivas,
)

FAIXAS_IDADE = ["0 anos", "1 a 4 anos", "5 a 9 anos", "10 a 14 anos", "15 a 17 anos"]


def filtros_descritivos(prefixo: str) -> dict:
    """Cria filtros apenas para exploração descritiva."""
    st.sidebar.header("Filtros descritivos")
    opcoes = {
        "UFRES": st.sidebar.multiselect(
            "UF de residência",
            options=sorted(MAPAS_ROTULOS["UFRES"]),
            format_func=lambda codigo: f"{MAPAS_ROTULOS['UFRES'][codigo]} ({codigo})",
            key=f"{prefixo}_uf",
        ),
        "SEXO": st.sidebar.multiselect(
            "Sexo",
            options=[1, 2],
            format_func=lambda codigo: MAPAS_ROTULOS["SEXO"][codigo],
            key=f"{prefixo}_sexo",
        ),
        "CIRCOBITO": st.sidebar.multiselect(
            "Circunstância do óbito",
            options=[0, 1],
            format_func=lambda codigo: MAPAS_ROTULOS["CIRCOBITO"][codigo],
            key=f"{prefixo}_circobito",
        ),
    }
    opcoes["FAIXA_IDADE"] = st.sidebar.multiselect(
        "Faixa etária", options=FAIXAS_IDADE, key=f"{prefixo}_faixa"
    )
    st.sidebar.caption(
        "Os filtros afetam somente esta análise descritiva. "
        "A inferência oficial utiliza sempre a amostra integral."
    )
    return opcoes


def aplicar_filtros(df: pd.DataFrame, filtros: dict) -> pd.DataFrame:
    resultado = df
    for coluna in ["UFRES", "SEXO", "CIRCOBITO"]:
        if filtros[coluna]:
            resultado = resultado[resultado[coluna].isin(filtros[coluna])]
    if filtros["FAIXA_IDADE"]:
        faixas = pd.cut(
            resultado["IDADE"],
            bins=[-1, 0, 4, 9, 14, 17],
            labels=FAIXAS_IDADE,
        )
        resultado = resultado[faixas.isin(filtros["FAIXA_IDADE"])]
    return resultado


def exibir_indicadores(df: pd.DataFrame) -> None:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Registros", f"{len(df):,}".replace(",", "."))
    col2.metric("Média da idade", f"{df['IDADE'].mean():.2f} anos" if len(df) else "—")
    col3.metric("Mediana da idade", f"{df['IDADE'].median():.0f} anos" if len(df) else "—")
    col4.metric(
        "Óbitos não naturais",
        f"{100 * df['CIRCOBITO'].mean():.2f}%" if len(df) else "—",
    )
    col5.metric("Idades maternas válidas", f"{df['IDADEMAE'].notna().sum():,}".replace(",", "."))


def exibir_distribuicao_quantitativa(
    df: pd.DataFrame, prefixo: str, populacao: bool = False
) -> str:
    variavel = st.selectbox(
        "Variável quantitativa",
        ["IDADE", "IDADEMAE"],
        format_func=lambda coluna: ROTULOS_VARIAVEIS[coluna],
        key=f"{prefixo}_numerica",
    )
    validos = df[variavel].dropna()
    col_hist, col_box = st.columns(2)
    if validos.empty:
        st.warning("Não há valores válidos para a variável selecionada com os filtros atuais.")
        return variavel

    histograma = px.histogram(
        validos.to_frame(),
        x=variavel,
        nbins=18 if variavel == "IDADE" else 30,
        labels={variavel: ROTULOS_VARIAVEIS[variavel]},
        title=f"Distribuição — {ROTULOS_VARIAVEIS[variavel]}",
    )
    histograma.update_layout(yaxis_title="Frequência", bargap=0.04)
    boxplot = px.box(
        validos.to_frame(),
        y=variavel,
        points="outliers",
        labels={variavel: ROTULOS_VARIAVEIS[variavel]},
        title=f"Boxplot — {ROTULOS_VARIAVEIS[variavel]}",
    )
    col_hist.plotly_chart(histograma, width="stretch")
    col_box.plotly_chart(boxplot, width="stretch")

    medidas = medidas_descritivas(df[variavel], populacao=populacao)
    tabela = pd.DataFrame.from_dict(medidas, orient="index", columns=["Valor"])
    tabela.index = tabela.index.str.replace("_", " ").str.capitalize()
    st.dataframe(tabela, width="stretch")
    return variavel


def exibir_distribuicao_qualitativa(df: pd.DataFrame, prefixo: str) -> None:
    variavel = st.selectbox(
        "Variável qualitativa",
        ["CIRCOBITO", "SEXO", "RACACOR", "ESC2010", "ESCMAE2010", "UFRES"],
        format_func=lambda coluna: ROTULOS_VARIAVEIS[coluna],
        key=f"{prefixo}_categorica",
    )
    frequencias = frequencia_qualitativa(df[variavel], variavel)
    if frequencias.empty:
        st.warning("Não há registros com os filtros atuais.")
        return
    grafico = px.bar(
        frequencias,
        x="categoria",
        y="frequencia",
        custom_data=["percentual_total", "percentual_validos"],
        title=f"Frequências — {ROTULOS_VARIAVEIS[variavel]}",
        labels={"categoria": ROTULOS_VARIAVEIS[variavel], "frequencia": "Frequência"},
        text="frequencia",
    )
    grafico.update_traces(
        hovertemplate=(
            "%{x}<br>Frequência: %{y}"
            "<br>% do total: %{customdata[0]:.2f}%"
            "<br>% dos válidos: %{customdata[1]:.2f}%<extra></extra>"
        )
    )
    grafico.update_layout(xaxis_tickangle=-35, showlegend=False)
    st.plotly_chart(grafico, width="stretch")
    st.dataframe(
        frequencias.style.format(
            {"percentual_total": "{:.2f}%", "percentual_validos": "{:.2f}%"},
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )


def exibir_idade_por_circobito(df: pd.DataFrame) -> None:
    dados = df.copy()
    dados["Circunstância"] = dados["CIRCOBITO"].map(MAPAS_ROTULOS["CIRCOBITO"])
    grafico = px.box(
        dados,
        x="Circunstância",
        y="IDADE",
        points="outliers",
        title="Idade ao óbito segundo a circunstância",
        labels={"IDADE": "Idade ao óbito (anos)"},
    )
    st.plotly_chart(grafico, width="stretch")
