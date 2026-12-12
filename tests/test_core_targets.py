import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.core.Core import CarregadorDados
from src.core.mrf_core import (
    CarregadorDados as CarregadorDadosCanonical,
    Configuracao,
    GerenciadorCache,
)
from src.core.validation.sufficiency import executar_experimento_suficiencia


class TargetConstructionTests(unittest.TestCase):
    def test_legacy_core_import_points_to_canonical_module(self):
        self.assertIs(CarregadorDados, CarregadorDadosCanonical)

    def test_legacy_sufficiency_explains_missing_dependency(self):
        with self.assertRaisesRegex(RuntimeError, "Preds"):
            executar_experimento_suficiencia()

    def test_direction_targets_match_gk_codes(self):
        behavior = pd.DataFrame({"gk_ch": [0, 1, 2, 1]})

        self.assertEqual(
            CarregadorDados._coluna_binaria_por_lado(behavior, "esquerda").tolist(),
            [1, 0, 0, 0],
        )
        self.assertEqual(
            CarregadorDados._coluna_binaria_por_lado(behavior, "meio").tolist(),
            [0, 1, 0, 1],
        )
        self.assertEqual(
            CarregadorDados._coluna_binaria_por_lado(behavior, "direita").tolist(),
            [0, 0, 1, 0],
        )

    def test_missing_behavior_target_raises(self):
        with self.assertRaisesRegex(ValueError, "gk_ch"):
            CarregadorDados._coluna_binaria_por_lado(pd.DataFrame(), "esquerda")

    def test_combination_cache_round_trips_as_json(self):
        with TemporaryDirectory() as pasta_temporaria:
            cache = GerenciadorCache(
                Configuracao(CAMINHO_CACHE=pasta_temporaria)
            )

            primeira = cache.obter_ou_criar_combinacoes([1, 2, 3], 2)
            segunda = cache.obter_ou_criar_combinacoes([1, 2, 3], 2)

            self.assertEqual(primeira, [(1, 2), (1, 3), (2, 3)])
            self.assertEqual(segunda, primeira)
            arquivos_cache = list(Path(pasta_temporaria, "combinacoes").glob("*.json"))
            self.assertEqual(len(arquivos_cache), 1)


if __name__ == "__main__":
    unittest.main()
