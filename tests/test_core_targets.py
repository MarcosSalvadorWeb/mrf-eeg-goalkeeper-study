import unittest

import pandas as pd

from src.core.Core import CarregadorDados
from src.core.mrf_core import CarregadorDados as CarregadorDadosCanonical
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


if __name__ == "__main__":
    unittest.main()
