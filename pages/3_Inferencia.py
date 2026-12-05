"""Painel 3 — intervalos de confiança, testes de hipótese e pressupostos."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

from src.analise import (
    ALPHA,
    CONFIANCA,
    MU_H0,
    N_AMOSTRA,
    P_H0,
    SEED,
    carregar_dados,
    resultados_inferencia,
    selecionar_amostra,
)

st.set_page_config(page_title="Painel 3 — Inferência", page_icon="📈", layout="wide")
st.title("Painel 3 — Inferência estatística e comparação")
st.caption(
    f"ICs de {100 * CONFIANCA:.0f}% e testes com α = {ALPHA:.2f}, calculados com a amostra "
    f"integral de {N_AMOSTRA} registros (semente {SEED})."
)

df = carregar_dados()
amostra = selecionar_amostra(df)
resultados = resultados_inferencia(df, amostra)
pop = resultados["populacao"]
ic_p = resultados["proporcao"]["intervalo"]
teste_p = resultados["proporcao"]["teste"]
ic_m = resultados["media"]["intervalo"]
teste_m = resultados["media"]["teste"]


def texto_decisao(rejeita: bool) -> str:
    return "Rejeitar H₀" if rejeita else "Não rejeitar H₀"


def grafico_intervalo(
    estimativa: float,
    inferior: float,
    superior: float,
    parametro_populacional: float,
    referencia_h0: float,
    titulo: str,
    eixo: str,
    percentual: bool = False,
) -> go.Figure:
    fator = 100 if percentual else 1
    figura = go.Figure()
    figura.add_trace(
        go.Scatter(
            x=[estimativa * fator],
            y=["Estimativa amostral"],
            mode="markers",
            marker={"size": 12, "color": "#1565c0"},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [(superior - estimativa) * fator],
                "arrayminus": [(estimativa - inferior) * fator],
            },
            name="IC de 95%",
        )
    )
    figura.add_vline(
        x=parametro_populacional * fator,
        line_dash="dash",
        line_color="#2e7d32",
        annotation_text="Parâmetro populacional",
        annotation_position="top left",
    )
    figura.add_vline(
        x=referencia_h0 * fator,
        line_dash="dot",
        line_color="#c62828",
        annotation_text="H₀",
        annotation_position="bottom right",
    )
    figura.update_layout(title=titulo, xaxis_title=eixo, yaxis_title="", showlegend=False)
    return figura


aba_proporcao, aba_media, aba_pressupostos, aba_limites = st.tabs(
    ["Proporção", "Média", "Q–Q plot e pressupostos", "Interpretação e limitações"]
)

with aba_proporcao:
    st.subheader("Proporção de óbitos não naturais")
    st.latex(r"H_0: p = 0{,}15 \qquad \text{versus} \qquad H_1: p \ne 0{,}15")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sucessos / n", f"{ic_p['sucessos']} / {ic_p['n']}")
    col2.metric("Proporção amostral", f"{ic_p['estimativa']:.2%}")
    col3.metric("Proporção populacional", f"{pop['proporcao_nao_natural']:.2%}")
    col4.metric("Valor-p", f"{teste_p['valor_p']:.6f}")

    st.plotly_chart(
        grafico_intervalo(
            ic_p["estimativa"],
            ic_p["limite_inferior"],
            ic_p["limite_superior"],
            pop["proporcao_nao_natural"],
            P_H0,
            "IC de Wilson para a proporção",
            "Proporção (%)",
            percentual=True,
        ),
        width="stretch",
    )
    st.write(
        f"**IC de 95%:** [{ic_p['limite_inferior']:.2%}; {ic_p['limite_superior']:.2%}]. "
        f"O intervalo foi estimado somente com a amostra; a linha populacional é uma referência posterior."
    )

    tabela_p = pd.DataFrame(
        {
            "Elemento": [
                "Nível de significância",
                "Estatística z",
                "Valor-p bilateral (aproximação normal)",
                "Valor-p (binomial, sem correção de população finita)",
                "Decisão",
                "n·p₀",
                "n·(1 − p₀)",
            ],
            "Resultado": [
                f"{ALPHA:.2f}",
                f"{teste_p['estatistica']:.4f}",
                f"{teste_p['valor_p']:.6f}",
                f"{teste_p['valor_p_binomial']:.6f}",
                texto_decisao(teste_p["rejeita_h0"]),
                f"{teste_p['n_p0']:.2f}",
                f"{teste_p['n_1_menos_p0']:.2f}",
            ],
        }
    )
    st.dataframe(tabela_p, width="stretch", hide_index=True)
    if teste_p["rejeita_h0"]:
        st.success("Há evidência amostral, ao nível de 5%, contra a hipótese de que a proporção seja 15%.")
    else:
        st.warning(
            "Não há evidência amostral suficiente, ao nível de 5%, para rejeitar p = 15%. "
            "Isso não prova que a proporção seja exatamente 15%."
        )

with aba_media:
    st.subheader("Idade média ao óbito")
    st.latex(r"H_0: \mu = 5\text{ anos} \qquad \text{versus} \qquad H_1: \mu \ne 5\text{ anos}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Média amostral", f"{ic_m['estimativa']:.3f} anos")
    col2.metric("Média populacional", f"{pop['media_idade']:.3f} anos")
    col3.metric("Desvio-padrão amostral", f"{ic_m['desvio_padrao']:.3f}")
    col4.metric("Valor-p", f"{teste_m['valor_p']:.6f}")

    st.plotly_chart(
        grafico_intervalo(
            ic_m["estimativa"],
            ic_m["limite_inferior"],
            ic_m["limite_superior"],
            pop["media_idade"],
            MU_H0,
            "IC t de Student para a idade média",
            "Idade média (anos)",
        ),
        width="stretch",
    )
    st.write(
        f"**IC de 95%:** [{ic_m['limite_inferior']:.3f}; {ic_m['limite_superior']:.3f}] anos. "
        f"A estatística usa s/√n e {ic_m['gl']} graus de liberdade."
    )
    tabela_m = pd.DataFrame(
        {
            "Elemento": ["Nível de significância", "Estatística t", "Graus de liberdade", "Valor-p bilateral", "Decisão"],
            "Resultado": [
                f"{ALPHA:.2f}",
                f"{teste_m['estatistica']:.4f}",
                f"{teste_m['gl']}",
                f"{teste_m['valor_p']:.6f}",
                texto_decisao(teste_m["rejeita_h0"]),
            ],
        }
    )
    st.dataframe(tabela_m, width="stretch", hide_index=True)
    if teste_m["rejeita_h0"]:
        st.success("Há evidência amostral, ao nível de 5%, contra a hipótese de idade média igual a 5 anos.")
    else:
        st.warning(
            "Não há evidência amostral suficiente, ao nível de 5%, para rejeitar μ = 5 anos. "
            "Não se deve concluir que a média seja exatamente 5 anos."
        )

with aba_pressupostos:
    st.subheader("Q–Q plot da idade amostral")
    (quantis_teoricos, quantis_observados), (slope, intercept, _) = stats.probplot(
        amostra["IDADE"], dist="norm"
    )
    figura_qq = go.Figure()
    figura_qq.add_trace(
        go.Scatter(
            x=quantis_teoricos,
            y=quantis_observados,
            mode="markers",
            name="Quantiles observados",
            marker={"color": "#1565c0", "size": 7},
        )
    )
    ordenado = np.array([min(quantis_teoricos), max(quantis_teoricos)])
    figura_qq.add_trace(
        go.Scatter(x=ordenado, y=intercept + slope * ordenado, mode="lines", name="Reta de referência")
    )
    figura_qq.update_layout(
        title="Quantiles da idade amostral versus quantiles normais teóricos",
        xaxis_title="Quantiles normais teóricos",
        yaxis_title="Quantiles observados (anos)",
    )
    st.plotly_chart(figura_qq, width="stretch")
    st.markdown(
        """
A concentração de óbitos aos zero anos produz degraus e afastamentos da reta. Portanto, a variável
idade não segue uma distribuição normal. O teste t, entretanto, trata da **distribuição da média
amostral**. As observações foram obtidas por AAS sem reposição e, portanto, não são estritamente
independentes. Como a fração amostral é de apenas 0,8148%, essa dependência é pequena e a aproximação
usual da distribuição da média, fundamentada no Teorema Central do Limite para populações finitas,
é razoável. Essa justificativa é uma aproximação, não uma garantia de normalidade dos dados brutos.
"""
    )
    fracao = len(amostra) / len(df)
    st.write(
        f"Fração amostral: **{100 * fracao:.3f}%**. Por ser inferior a 5%, a dependência induzida pela "
        "seleção sem reposição é pequena e a correção de população finita teria efeito desprezível nos ICs."
    )
    st.write(
        f"Para o teste de proporção: n·p₀ = **{teste_p['n_p0']:.2f}** e "
        f"n·(1 − p₀) = **{teste_p['n_1_menos_p0']:.2f}**, ambos maiores que 10."
    )
    st.caption(
        "A checagem binomial apresentada pressupõe independência e não aplica correção de população "
        "finita. Ela é uma sensibilidade aproximada, não a distribuição exata do desenho sem reposição; "
        "nessa interpretação estritamente finita, a referência seria a distribuição hipergeométrica."
    )

with aba_limites:
    st.subheader("Leitura conjunta dos resultados")
    st.markdown(
        f"""
- A proporção populacional observada é **{pop['proporcao_nao_natural']:.2%}**, enquanto a estimativa amostral é **{ic_p['estimativa']:.2%}**.
- A idade média populacional é **{pop['media_idade']:.3f} anos**, e a estimativa amostral é **{ic_m['estimativa']:.3f} anos**.
- Diferenças entre esses valores são compatíveis com a ideia de variabilidade amostral; não se deve escolher outra amostra para obter um resultado preferido.
- Os parâmetros populacionais foram calculados diretamente e usados apenas na comparação. ICs e testes dependem exclusivamente da amostra.
- Um valor-p mede a compatibilidade dos dados com H₀ e o modelo do teste; não é a probabilidade de H₀ ser verdadeira.
- Não rejeitar H₀ não equivale a demonstrar igualdade.
"""
    )
    st.subheader("Limitações")
    st.markdown(
        """
1. O recorte representa registros do SIM de 2024, não necessariamente todos os óbitos ocorridos ou registros de outros anos.
2. A classificação de causas depende da qualidade do preenchimento de `CIRCOBITO` e `CAUSABAS`.
3. Há muitas ausências em atributos maternos e escolares; análises envolvendo essas variáveis usam casos válidos e podem sofrer viés de ausência.
4. A idade codificada como zero reúne óbitos com menos de um ano, limitando análises etárias mais refinadas.
5. Os valores 15% e 5 anos são referências de trabalho para ilustrar os testes, não metas normativas do Ministério da Saúde.
"""
    )
