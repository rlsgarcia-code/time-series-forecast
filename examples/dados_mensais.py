"""Dados sintéticos. Substitua pela importação da sua base, árvore e fórmulas."""

import numpy as np
import pandas as pd

from time_series_lab import HierarchyNode, HierarchyVersion, MonthlyData


meses = pd.date_range("2020-01-31", "2025-03-31", freq="ME", tz="UTC")
rng = np.random.default_rng(42)
realizados = pd.DataFrame({
    "volume_a": 100 + rng.normal(0, 5, len(meses)),
    "volume_b": 60 + rng.normal(0, 3, len(meses)),
    "taxa": 2.0,
}, index=meses)

# Calendário fictício divulgado integralmente no primeiro mês do histórico.
alvos = pd.date_range(meses[0], meses[-1] + pd.offsets.MonthEnd(48), freq="ME")
calendario = pd.DataFrame({
    "input_name": "taxa", "target": alvos, "as_of": meses[0], "value": 2.0,
})
dados = MonthlyData(realizados, initial_cutoff="2025-01-31", known=("taxa",), vintages=calendario)

arvore = HierarchyVersion((
    HierarchyNode("raiz", None, "total", "total"),
    HierarchyNode("a", "raiz", "leaf", "folha_a", "a", "1"),
    HierarchyNode("b", "raiz", "leaf", "folha_b", "b", "1"),
))
formulas = {
    ("a", "1"): lambda v: v["volume_a"] * v["taxa"],
    ("b", "1"): lambda v: v["volume_b"] * v["taxa"],
}
