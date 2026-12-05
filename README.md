# IAA003 — Amostragem e inferência na mortalidade de menores de 18 anos

Trabalho final da disciplina **IAA003 — Probabilidade e Estatística para IA**. O estudo analisa **46.880 óbitos não fetais de menores de 18 anos registrados no Brasil em 2024**, com amostragem aleatória simples, estatística descritiva, intervalos de confiança e testes de hipóteses.

Os microdados são do Sistema de Informações sobre Mortalidade (SIM), disponibilizados pelo [Portal de Dados Abertos do Ministério da Saúde](https://dadosabertos.saude.gov.br/dataset/sim).

## Entregáveis

- [`entrega_trabalho.ipynb`](entrega_trabalho.ipynb): fundamentação, cálculos, gráficos, interpretações e resultados.
- `app.py` e `pages/`: três painéis interativos em Streamlit — população, amostra e inferência.
- `src/analise.py`: funções compartilhadas pelo notebook e pelos painéis.
- `tests/`: testes de integridade, reprodutibilidade, cálculos estatísticos e funcionamento dos painéis.
- [`filtrar_traduzir.ipynb`](filtrar_traduzir.ipynb): preparação reproduzível do recorte a partir da base original.
- [`CSV da análise`](data/Mortalidade_Geral_2024_menores_18.csv): 46.880 registros e 11 variáveis.

## Como executar

O projeto foi validado com Python 3.14. Na raiz do repositório:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Notebook

```bash
jupyter notebook entrega_trabalho.ipynb
```

Para conferir uma execução completa sem abrir a interface:

```bash
jupyter nbconvert --to notebook --execute --inplace entrega_trabalho.ipynb \
  --ExecutePreprocessor.timeout=600
```

### Dashboards

```bash
streamlit run app.py
```

O endereço local exibido normalmente é `http://localhost:8501`. O menu lateral contém:

1. **População:** medidas, distribuições, boxplots, frequências e proporções dos 46.880 registros.
2. **Amostra:** as mesmas análises para a AAS de 382 registros e comparação com a população.
3. **Inferência:** ICs de 95%, testes de hipóteses, estatísticas, valores-p, Q–Q plot e limitações.

Os filtros dos dois primeiros painéis são apenas descritivos. A inferência oficial utiliza sempre a amostra integral selecionada com semente `316`.

### Testes

```bash
python -m unittest discover -s tests -v
```

## Metodologia resumida

- **População:** 46.880 Declarações de Óbito não fetais de menores de 18 anos no recorte do SIM de 2024.
- **Amostragem:** AAS sem reposição, confiança de 95%, margem de erro de 5 pontos percentuais e proporção conservadora de 0,5 no dimensionamento.
- **Tamanho amostral:** 381,0317 antes do arredondamento e **382 registros** após o teto.
- **Proporção analisada:** óbitos não naturais; IC de Wilson e teste z, com teste binomial sem correção de população finita como checagem aproximada.
- **Média analisada:** idade ao óbito; IC e teste t de Student.
- **Reprodutibilidade:** a mesma função e semente são usadas no notebook e no Streamlit.

## Regeneração do recorte

Não é necessário processar a base original para executar a análise. Caso seja preciso regenerar o CSV, mantenha `data/Mortalidade_Geral_2024.csv` e execute `filtrar_traduzir.ipynb`. O dicionário de referência está em `data/Dicionario_SIM_2025.pdf`.

A preparação converte códigos ignorados, traduz a idade para anos completos e classifica a circunstância do óbito usando o campo original e o Capítulo XX da CID-10. As limitações de cobertura, ausências e classificação estão discutidas no notebook e em `explicacao.md`.
