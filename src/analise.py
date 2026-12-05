"""Funções estatísticas compartilhadas pelo notebook e pelos painéis Streamlit."""

from __future__ import annotations

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_DADOS = RAIZ / "data" / "Mortalidade_Geral_2024_menores_18.csv"
SEED = 316
CONFIANCA = 0.95
ALPHA = 0.05
MARGEM_ERRO = 0.05
P_DIMENSIONAMENTO = 0.5
N_AMOSTRA = 382
P_H0 = 0.15
MU_H0 = 5.0

COLUNAS_OBRIGATORIAS = {
    "IDADE",
    "SEXO",
    "RACACOR",
    "ESC2010",
    "SERIESCFAL",
    "IDADEMAE",
    "ESCMAE2010",
    "SERIESCMAE",
    "OCUPMAE",
    "CIRCOBITO",
    "UFRES",
}

MAPAS_ROTULOS = {
    "SEXO": {1: "Masculino", 2: "Feminino"},
    "RACACOR": {
        1: "Branca",
        2: "Preta",
        3: "Amarela",
        4: "Parda",
        5: "Indígena",
    },
    "ESC2010": {
        0: "Sem escolaridade",
        1: "Fundamental I",
        2: "Fundamental II",
        3: "Ensino médio",
        4: "Superior incompleto",
        5: "Superior completo",
    },
    "ESCMAE2010": {
        0: "Sem escolaridade",
        1: "Fundamental I",
        2: "Fundamental II",
        3: "Ensino médio",
        4: "Superior incompleto",
        5: "Superior completo",
    },
    "CIRCOBITO": {0: "Natural", 1: "Não natural"},
    "UFRES": {
        11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP",
        17: "TO", 21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB",
        26: "PE", 27: "AL", 28: "SE", 29: "BA", 31: "MG", 32: "ES",
        33: "RJ", 35: "SP", 41: "PR", 42: "SC", 43: "RS", 50: "MS",
        51: "MT", 52: "GO", 53: "DF",
    },
}

ROTULOS_VARIAVEIS = {
    "IDADE": "Idade ao óbito (anos)",
    "IDADEMAE": "Idade da mãe (anos)",
    "SEXO": "Sexo",
    "RACACOR": "Raça/cor",
    "ESC2010": "Escolaridade do falecido",
    "ESCMAE2010": "Escolaridade da mãe",
    "CIRCOBITO": "Circunstância do óbito",
    "UFRES": "UF de residência",
}


def carregar_dados(caminho: str | Path | None = None) -> pd.DataFrame:
    """Carrega o recorte, valida sua estrutura e trata códigos ignorados."""
    caminho = Path(caminho) if caminho is not None else CAMINHO_DADOS
    df = pd.read_csv(caminho, sep=";")
    ausentes = COLUNAS_OBRIGATORIAS.difference(df.columns)
    if ausentes:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(ausentes)}")

    df = df.copy()
    for coluna in ["IDADE", "IDADEMAE", "CIRCOBITO"]:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

    # No SIM, 99 representa idade materna ignorada, e não uma idade observada.
    df.loc[df["IDADEMAE"].eq(99), "IDADEMAE"] = np.nan

    if df["IDADE"].isna().any() or not df["IDADE"].between(0, 17).all():
        raise ValueError("IDADE contém valores ausentes ou fora do intervalo de 0 a 17 anos.")
    if df["CIRCOBITO"].isna().any() or not df["CIRCOBITO"].isin([0, 1]).all():
        raise ValueError("CIRCOBITO deve estar integralmente codificado como 0 ou 1.")

    df["IDADE"] = df["IDADE"].astype(int)
    df["CIRCOBITO"] = df["CIRCOBITO"].astype(int)
    df.index = pd.RangeIndex(len(df), name="id_registro")
    return df


def selecionar_amostra(
    df: pd.DataFrame, n: int = N_AMOSTRA, seed: int = SEED
) -> pd.DataFrame:
    """Seleciona uma amostra aleatória simples sem reposição."""
    if not 0 < n <= len(df):
        raise ValueError("O tamanho amostral deve ser positivo e não exceder a população.")
    return df.sample(n=n, replace=False, random_state=seed).sort_index()


def calcular_tamanho_amostra(
    n_populacao: int,
    confianca: float = CONFIANCA,
    erro: float = MARGEM_ERRO,
    proporcao: float = P_DIMENSIONAMENTO,
) -> dict[str, float | int]:
    """Dimensiona uma AAS para proporção, com correção de população finita."""
    if n_populacao <= 1:
        raise ValueError("A população deve ter mais de um elemento.")
    if not 0 < confianca < 1 or not 0 < erro < 1 or not 0 < proporcao < 1:
        raise ValueError("Confiança, erro e proporção devem estar entre 0 e 1.")

    z = stats.norm.ppf(1 - (1 - confianca) / 2)
    n_infinito = z**2 * proporcao * (1 - proporcao) / erro**2
    n_finito = (
        n_populacao
        * z**2
        * proporcao
        * (1 - proporcao)
        / (erro**2 * (n_populacao - 1) + z**2 * proporcao * (1 - proporcao))
    )
    n_teto = ceil(n_finito)
    return {
        "N": n_populacao,
        "z": z,
        "n_infinito": n_infinito,
        "n_finito": n_finito,
        "n": n_teto,
        "fracao_amostral": n_teto / n_populacao,
    }


def medidas_descritivas(serie: pd.Series, populacao: bool = False) -> dict[str, float | int | str]:
    """Resume uma variável quantitativa; usa ddof=0 para parâmetros populacionais."""
    validos = pd.to_numeric(serie, errors="coerce").dropna()
    ddof = 0 if populacao else 1
    if validos.empty:
        return {"n_validos": 0, "n_ausentes": int(serie.isna().sum())}

    modas = validos.mode()
    moda: float | str
    if len(modas) == 1:
        moda = float(modas.iloc[0])
    else:
        moda = ", ".join(f"{valor:g}" for valor in modas.tolist())

    media = validos.mean()
    return {
        "n_validos": int(validos.size),
        "n_ausentes": int(serie.isna().sum()),
        "media": media,
        "mediana": validos.median(),
        "moda": moda,
        "variancia": validos.var(ddof=ddof),
        "desvio_padrao": validos.std(ddof=ddof),
        "minimo": validos.min(),
        "q1": validos.quantile(0.25),
        "q3": validos.quantile(0.75),
        "maximo": validos.max(),
        "amplitude": validos.max() - validos.min(),
        "intervalo_interquartil": validos.quantile(0.75) - validos.quantile(0.25),
        "coeficiente_variacao_pct": 100 * validos.std(ddof=ddof) / media if media else np.nan,
        "assimetria": validos.skew(),
    }


def _rotulo(valor: float, coluna: str) -> str:
    if pd.isna(valor):
        return "Não informado"
    codigo = int(valor) if float(valor).is_integer() else valor
    return MAPAS_ROTULOS.get(coluna, {}).get(codigo, str(codigo))


def frequencia_qualitativa(serie: pd.Series, coluna: str) -> pd.DataFrame:
    """Calcula frequências sobre o total e proporções entre respostas válidas."""
    if serie.empty:
        return pd.DataFrame(
            columns=["categoria", "frequencia", "percentual_total", "percentual_validos"]
        )
    categorias = serie.map(lambda valor: _rotulo(valor, coluna))
    frequencias = categorias.value_counts(dropna=False)
    n_validos = int(serie.notna().sum())
    resultado = frequencias.rename_axis("categoria").reset_index(name="frequencia")
    resultado["percentual_total"] = 100 * resultado["frequencia"] / len(serie)
    resultado["percentual_validos"] = np.where(
        resultado["categoria"].eq("Não informado") | (n_validos == 0),
        np.nan,
        100 * resultado["frequencia"] / n_validos if n_validos else np.nan,
    )
    return resultado


def intervalo_proporcao_wilson(
    sucessos: int, n: int, confianca: float = CONFIANCA
) -> dict[str, float | int]:
    """Calcula o intervalo de Wilson para uma proporção."""
    if not 0 <= sucessos <= n or n <= 0:
        raise ValueError("Informe 0 <= sucessos <= n e n > 0.")
    z = stats.norm.ppf(1 - (1 - confianca) / 2)
    proporcao = sucessos / n
    denominador = 1 + z**2 / n
    centro = (proporcao + z**2 / (2 * n)) / denominador
    meia_largura = (
        z
        * np.sqrt(proporcao * (1 - proporcao) / n + z**2 / (4 * n**2))
        / denominador
    )
    return {
        "sucessos": sucessos,
        "n": n,
        "estimativa": proporcao,
        "limite_inferior": max(0.0, centro - meia_largura),
        "limite_superior": min(1.0, centro + meia_largura),
        "confianca": confianca,
    }


def teste_proporcao(
    sucessos: int,
    n: int,
    p0: float = P_H0,
    alpha: float = ALPHA,
    alternative: str = "two-sided",
) -> dict[str, float | int | bool]:
    """Executa o teste z e uma checagem binomial sem correção de população finita."""
    if n <= 0 or not 0 <= sucessos <= n or not 0 < p0 < 1:
        raise ValueError("Parâmetros inválidos para o teste de proporção.")
    estimativa = sucessos / n
    erro_padrao = np.sqrt(p0 * (1 - p0) / n)
    z = (estimativa - p0) / erro_padrao
    if alternative == "two-sided":
        valor_p = 2 * stats.norm.sf(abs(z))
    elif alternative == "less":
        valor_p = stats.norm.cdf(z)
    elif alternative == "greater":
        valor_p = stats.norm.sf(z)
    else:
        raise ValueError("alternative deve ser 'two-sided', 'less' ou 'greater'.")

    exato = stats.binomtest(sucessos, n, p=p0, alternative=alternative)
    return {
        "n": n,
        "sucessos": sucessos,
        "estimativa": estimativa,
        "p0": p0,
        "estatistica": z,
        "valor_p": float(valor_p),
        "valor_p_binomial": float(exato.pvalue),
        "alpha": alpha,
        "rejeita_h0": bool(valor_p < alpha),
        "n_p0": n * p0,
        "n_1_menos_p0": n * (1 - p0),
    }


def intervalo_media_t(
    valores: pd.Series, confianca: float = CONFIANCA
) -> dict[str, float | int]:
    """Calcula o intervalo t de Student para a média de uma amostra."""
    dados = pd.to_numeric(valores, errors="coerce").dropna().to_numpy()
    n = len(dados)
    if n < 2:
        raise ValueError("São necessárias pelo menos duas observações válidas.")
    media = dados.mean()
    desvio = dados.std(ddof=1)
    erro_padrao = desvio / np.sqrt(n)
    gl = n - 1
    t_critico = stats.t.ppf(1 - (1 - confianca) / 2, df=gl)
    return {
        "n": n,
        "estimativa": media,
        "desvio_padrao": desvio,
        "erro_padrao": erro_padrao,
        "gl": gl,
        "t_critico": t_critico,
        "limite_inferior": media - t_critico * erro_padrao,
        "limite_superior": media + t_critico * erro_padrao,
        "confianca": confianca,
    }


def teste_media_t(
    valores: pd.Series,
    mu0: float = MU_H0,
    alpha: float = ALPHA,
    alternative: str = "two-sided",
) -> dict[str, float | int | bool]:
    """Executa o teste t de Student para uma média."""
    dados = pd.to_numeric(valores, errors="coerce").dropna()
    resultado = stats.ttest_1samp(dados, popmean=mu0, alternative=alternative)
    return {
        "n": int(dados.size),
        "estimativa": float(dados.mean()),
        "desvio_padrao": float(dados.std(ddof=1)),
        "mu0": mu0,
        "estatistica": float(resultado.statistic),
        "gl": int(dados.size - 1),
        "valor_p": float(resultado.pvalue),
        "alpha": alpha,
        "rejeita_h0": bool(resultado.pvalue < alpha),
    }


def resultados_inferencia(df: pd.DataFrame, amostra: pd.DataFrame) -> dict:
    """Reúne os resultados oficiais, calculados com a amostra integral."""
    sucessos = int(amostra["CIRCOBITO"].sum())
    n = len(amostra)
    return {
        "populacao": {
            "N": len(df),
            "proporcao_nao_natural": df["CIRCOBITO"].mean(),
            "media_idade": df["IDADE"].mean(),
        },
        "proporcao": {
            "intervalo": intervalo_proporcao_wilson(sucessos, n),
            "teste": teste_proporcao(sucessos, n),
        },
        "media": {
            "intervalo": intervalo_media_t(amostra["IDADE"]),
            "teste": teste_media_t(amostra["IDADE"]),
        },
    }
