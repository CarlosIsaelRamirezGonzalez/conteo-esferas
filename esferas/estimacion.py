"""Combina lo visible en las fotos con las simulaciones para estimar cuántas esferas hay en total.

Idea: en la simulación se sabe todo, lo visible y lo escondido. De ahí sale, para cada tamaño, cuántas
hay en total por cada una que toca el acrílico. Esa proporción se aplica a lo que se contó en las fotos:

    total del tamaño = visibles por cm² en la foto × (total / visibles en la simulación) × área de la cara

Además, la mezcla que se vierte en la simulación se ajusta hasta que lo visible en la simulación tenga la
misma proporción de tamaños que lo visible en las fotos.
"""

import numpy as np

from esferas.modelos import SIZES, Estimate, Mixture, PackingResult, PhotoCounts


def visible_fractions(result: PackingResult) -> tuple[float, ...]:
    """Proporción de cada tamaño entre las esferas visibles (enfrente y atrás) de una simulación.

    Args:
        result: Una simulación.

    Returns:
        Fracción en número por tamaño, en el orden de `SIZES`; suman 1.
    """
    visible = [s.visible_front_per_cm2 + s.visible_back_per_cm2 for s in result.per_size]
    total = sum(visible)
    return tuple(v / total for v in visible)


def photo_visible_fractions(photo: PhotoCounts) -> tuple[float, ...]:
    """Proporción de cada tamaño entre las esferas visibles en las fotos.

    Args:
        photo: Lo contado en las fotos.

    Returns:
        Fracción en número por tamaño, en el orden de `SIZES`; suman 1.
    """
    dens = photo.visible_per_cm2()
    return tuple(d / sum(dens) for d in dens)


def adjust_mixture(mixture: Mixture, result: PackingResult, photo: PhotoCounts) -> Mixture:
    """Corrige la mezcla para que lo visible en la simulación se parezca más a lo visible en las fotos.

    Si en la simulación se ven proporcionalmente menos esferas de un tamaño que en las fotos, se aumenta
    ese tamaño en la mezcla (y viceversa), en la misma proporción.

    Args:
        mixture: La mezcla que se simuló.
        result: Lo que dio la simulación.
        photo: Lo contado en las fotos.

    Returns:
        Una mezcla nueva, normalizada.
    """
    sim = visible_fractions(result)
    target = photo_visible_fractions(photo)
    fractions = mixture.normalized().volume_fractions
    return Mixture(tuple(f * t / max(s, 1e-9) for f, t, s in zip(fractions, target, sim))).normalized()


def estimate_total(results: list[PackingResult], photo: PhotoCounts) -> Estimate:
    """Estima el total con varias simulaciones de la misma mezcla (distintas semillas).

    Cada simulación da su propia proporción total/visible; el valor central usa el promedio y el rango
    los percentiles 10 y 90 entre simulaciones.

    Args:
        results: Simulaciones (idealmente 5 o más, con la mezcla ya ajustada).
        photo: Lo contado en las fotos.

    Returns:
        El total por tamaño y su rango.

    Raises:
        ValueError: Si no hay simulaciones.
    """
    if not results:
        raise ValueError("Hace falta al menos una simulación")
    visible = photo.visible_per_cm2()
    totals = np.array([
        [v * s.total_per_visible * photo.face_area_cm2 for v, s in zip(visible, r.per_size)]
        for r in results
    ])
    per_size = tuple(int(round(x)) for x in totals.mean(axis=0))
    sums = totals.sum(axis=1)
    return Estimate(
        per_size=per_size,
        low=int(round(np.percentile(sums, 10))),
        high=int(round(np.percentile(sums, 90))),
    )


def describe(result: PackingResult) -> str:
    """Resumen legible de una simulación.

    Args:
        result: Una simulación.

    Returns:
        Texto de varias líneas.
    """
    lines = [
        f"semilla {result.seed}: {result.spheres} esferas, empaque {result.packing_fraction:.3f}, "
        f"región {result.measured_area_cm2:.0f} cm²"
    ]
    for s in result.per_size:
        lines.append(
            f"  {s.size.name:>5}: {s.total_per_cm2:.3f}/cm² en total, "
            f"{(s.visible_front_per_cm2 + s.visible_back_per_cm2) / 2:.3f}/cm² visibles por cara, "
            f"total/visible = {s.total_per_visible:.2f}"
        )
    return "\n".join(lines)


__all__ = ["SIZES", "adjust_mixture", "describe", "estimate_total", "photo_visible_fractions", "visible_fractions"]
