"""Prueba de cordura del simulador contra un valor conocido de la física de granos.

Esferas de un solo tamaño vertidas al azar ocupan entre ~0.55 (empaque suelto con fricción) y ~0.64
(empaque compacto al azar). Si la simulación da algo fuera de ese rango, algo está mal en las fuerzas.
"""

import unittest

from esferas.modelos import BoxSpec, Mixture
from esferas.simulacion import PackingSimulation, SimulationSettings


class SimulacionTest(unittest.TestCase):
    def test_un_solo_tamano_ocupa_lo_esperado(self) -> None:
        # Solo esferas de 2 cm en una caja chica (rápido).
        box = BoxSpec(width_cm=16, thickness_cm=12, fill_height_cm=14, side_margin_cm=3)
        sim = PackingSimulation(Mixture((0, 1, 0)), box, seed=3,
                                settings=SimulationSettings(duration_s=1.6, growth_s=0.5))
        result = sim.run()
        self.assertGreater(result.packing_fraction, 0.52)
        self.assertLess(result.packing_fraction, 0.66)

    def test_misma_semilla_mismo_resultado(self) -> None:
        box = BoxSpec(width_cm=12, thickness_cm=8, fill_height_cm=10, side_margin_cm=2)
        settings = SimulationSettings(duration_s=0.4, growth_s=0.2)
        a = PackingSimulation(Mixture((0, 1, 0)), box, seed=5, settings=settings).run()
        b = PackingSimulation(Mixture((0, 1, 0)), box, seed=5, settings=settings).run()
        self.assertEqual(a.packing_fraction, b.packing_fraction)


if __name__ == "__main__":
    unittest.main()
