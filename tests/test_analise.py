"""Testes de regressão dos cálculos e da reprodutibilidade amostral."""

import unittest

import numpy as np
from scipy import stats

from src.analise import (
    N_AMOSTRA,
    SEED,
    calcular_tamanho_amostra,
    carregar_dados,
    intervalo_media_t,
    intervalo_proporcao_wilson,
    resultados_inferencia,
    selecionar_amostra,
    teste_media_t,
    teste_proporcao,
)


class TestesEstatisticos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = carregar_dados()
        cls.amostra = selecionar_amostra(cls.df)

    def test_estrutura_e_limpeza(self):
        self.assertEqual(self.df.shape, (46880, 11))
        self.assertTrue(self.df["IDADE"].between(0, 17).all())
        self.assertTrue(self.df["CIRCOBITO"].isin([0, 1]).all())
        self.assertFalse(self.df["IDADEMAE"].eq(99).any())
        self.assertEqual(int(self.df["CIRCOBITO"].sum()), 8316)

    def test_dimensionamento(self):
        resultado = calcular_tamanho_amostra(len(self.df))
        self.assertAlmostEqual(resultado["n_finito"], 381.0317450376527)
        self.assertEqual(resultado["n"], 382)
        self.assertLess(resultado["fracao_amostral"], 0.05)

    def test_amostra_reprodutivel_e_sem_reposicao(self):
        outra = selecionar_amostra(self.df)
        self.assertEqual(len(self.amostra), N_AMOSTRA)
        self.assertTrue(self.amostra.index.is_unique)
        self.assertTrue(self.amostra.index.equals(outra.index))
        self.assertTrue(self.amostra.equals(outra))
        diferente = selecionar_amostra(self.df, seed=SEED + 1)
        self.assertFalse(self.amostra.index.equals(diferente.index))

    def test_ic_wilson_confere_com_scipy(self):
        resultado = intervalo_proporcao_wilson(70, 382)
        esperado = stats.binomtest(70, 382).proportion_ci(confidence_level=0.95, method="wilson")
        self.assertAlmostEqual(resultado["limite_inferior"], esperado.low)
        self.assertAlmostEqual(resultado["limite_superior"], esperado.high)

    def test_teste_proporcao_confere_com_formula(self):
        resultado = teste_proporcao(70, 382)
        p_hat = 70 / 382
        z = (p_hat - 0.15) / np.sqrt(0.15 * 0.85 / 382)
        self.assertAlmostEqual(resultado["estatistica"], z)
        self.assertAlmostEqual(resultado["valor_p"], 2 * stats.norm.sf(abs(z)))
        self.assertGreater(resultado["n_p0"], 10)
        self.assertGreater(resultado["n_1_menos_p0"], 10)

    def test_media_e_ic_conferem_com_scipy(self):
        intervalo = intervalo_media_t(self.amostra["IDADE"])
        teste = teste_media_t(self.amostra["IDADE"])
        esperado = stats.ttest_1samp(self.amostra["IDADE"], popmean=5)
        self.assertAlmostEqual(teste["estatistica"], esperado.statistic)
        self.assertAlmostEqual(teste["valor_p"], esperado.pvalue)
        erro = self.amostra["IDADE"].std(ddof=1) / np.sqrt(len(self.amostra))
        t = stats.t.ppf(0.975, df=len(self.amostra) - 1)
        self.assertAlmostEqual(intervalo["limite_inferior"], self.amostra["IDADE"].mean() - t * erro)
        self.assertAlmostEqual(intervalo["limite_superior"], self.amostra["IDADE"].mean() + t * erro)

    def test_resultados_oficiais_usam_amostra_integral(self):
        resultados = resultados_inferencia(self.df, self.amostra)
        self.assertEqual(resultados["proporcao"]["intervalo"]["n"], N_AMOSTRA)
        self.assertEqual(resultados["proporcao"]["intervalo"]["sucessos"], 70)
        self.assertEqual(resultados["media"]["intervalo"]["n"], N_AMOSTRA)
        self.assertAlmostEqual(resultados["populacao"]["proporcao_nao_natural"], 8316 / 46880)

    def test_regressao_dos_resultados_oficiais(self):
        resultados = resultados_inferencia(self.df, self.amostra)
        ic_p = resultados["proporcao"]["intervalo"]
        teste_p = resultados["proporcao"]["teste"]
        ic_m = resultados["media"]["intervalo"]
        teste_m = resultados["media"]["teste"]
        conferencias = [
            (resultados["populacao"]["proporcao_nao_natural"], 0.17738907849829352),
            (resultados["populacao"]["media_idade"], 4.020029863481229),
            (ic_p["estimativa"], 0.18324607329842932),
            (ic_p["limite_inferior"], 0.1476693724851079),
            (ic_p["limite_superior"], 0.22513001320127904),
            (teste_p["estatistica"], 1.8197718686801452),
            (teste_p["valor_p"], 0.06879375343581258),
            (teste_p["valor_p_binomial"], 0.07307569992912682),
            (ic_m["estimativa"], 4.4214659685863875),
            (ic_m["desvio_padrao"], 6.269775847977198),
            (ic_m["erro_padrao"], 0.3207896392154107),
            (ic_m["limite_inferior"], 3.790726201442011),
            (ic_m["limite_superior"], 5.052205735730764),
            (teste_m["estatistica"], -1.8034685684631044),
            (teste_m["valor_p"], 0.07210450783661161),
        ]
        for obtido, esperado in conferencias:
            with self.subTest(obtido=obtido, esperado=esperado):
                self.assertAlmostEqual(obtido, esperado, places=12)


if __name__ == "__main__":
    unittest.main()
