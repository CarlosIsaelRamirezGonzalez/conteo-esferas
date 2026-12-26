"""Pruebas de la parte matemática (sin simular)."""

import math
import unittest

from esferas.estimacion import adjust_mixture, estimate_total, photo_visible_fractions
from esferas.modelos import SIZES, BoxSpec, Mixture, PackingResult, PhotoCounts, SizeStats


def fake_result(total: tuple[float, ...], visible: tuple[float, ...], seed: int = 0) -> PackingResult:
    """Una simulación inventada con densidades dadas (por cm²).

    Args:
        total: Total por cm² de cada tamaño.
        visible: Visibles por cm² por cara de cada tamaño.
        seed: Semilla para identificarla.

    Returns:
        El resultado falso.
    """
    return PackingResult(
        mixture=Mixture((1, 1, 1)).normalized(),
        box=BoxSpec(),
        packing_fraction=0.62,
        per_size=tuple(SizeStats(s, t, v, v) for s, t, v in zip(SIZES, total, visible)),
        spheres=1000,
        measured_area_cm2=500,
        seed=seed,
    )


class EstimacionTest(unittest.TestCase):
    def test_total_es_visibles_por_proporcion_por_area(self) -> None:
        # Por cada visible hay 4, 6 y 8 en total; en la foto se ven 10, 100 y 200 en 1000 cm².
        result = fake_result(total=(0.4, 6.0, 16.0), visible=(0.1, 1.0, 2.0))
        photo = PhotoCounts(face_area_cm2=1000, front=(10, 100, 200))
        est = estimate_total([result], photo)
        self.assertEqual(est.per_size, (40, 600, 1600))
        self.assertEqual(est.total, 2240)

    def test_promedia_enfrente_y_atras(self) -> None:
        photo = PhotoCounts(face_area_cm2=100, front=(10, 20, 30), back=(20, 40, 50))
        self.assertEqual(photo.visible_per_cm2(), (0.15, 0.3, 0.4))

    def test_ajustar_mezcla_sube_lo_que_falta_en_la_simulacion(self) -> None:
        # En la foto la mitad de lo visible son chicas; en la simulación solo una cuarta parte.
        result = fake_result(total=(1, 1, 1), visible=(0.25, 0.5, 0.25))
        photo = PhotoCounts(face_area_cm2=100, front=(25, 25, 50))
        new = adjust_mixture(Mixture((1 / 3, 1 / 3, 1 / 3)), result, photo)
        self.assertGreater(new.volume_fractions[2], new.volume_fractions[1])
        self.assertAlmostEqual(sum(new.volume_fractions), 1.0)

    def test_fracciones_de_la_foto_suman_uno(self) -> None:
        self.assertAlmostEqual(sum(photo_visible_fractions(PhotoCounts(100, (5, 50, 70)))), 1.0)

    def test_mezcla_invalida(self) -> None:
        with self.assertRaises(ValueError):
            Mixture((0, 0, 0)).normalized()

    def test_volumen_de_esfera(self) -> None:
        self.assertAlmostEqual(SIZES[0].volume_cm3, 4 / 3 * math.pi * 27)


if __name__ == "__main__":
    unittest.main()
