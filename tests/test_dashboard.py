"""Testes de fumaça da página inicial e dos três painéis Streamlit."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[1]


class TestesStreamlit(unittest.TestCase):
    def executar(self, arquivo):
        app = AppTest.from_file(str(RAIZ / arquivo), default_timeout=60).run()
        self.assertFalse(
            app.exception,
            [(erro.message, erro.stack_trace) for erro in app.exception],
        )
        return app

    def test_pagina_inicial(self):
        app = self.executar("app.py")
        self.assertIn("Mortalidade", app.title[0].value)

    def test_tres_paineis(self):
        for arquivo in [
            "pages/1_Populacao.py",
            "pages/2_Amostra.py",
            "pages/3_Inferencia.py",
        ]:
            with self.subTest(arquivo=arquivo):
                app = self.executar(arquivo)
                self.assertEqual(len(app.title), 1)

    def test_filtros_descritivos(self):
        for arquivo in ["pages/1_Populacao.py", "pages/2_Amostra.py"]:
            with self.subTest(arquivo=arquivo):
                app = self.executar(arquivo)
                app.multiselect[0].set_value([35]).run()
                self.assertFalse(app.exception)
                app.selectbox[0].set_value("IDADEMAE").run()
                self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
