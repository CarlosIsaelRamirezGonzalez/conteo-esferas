"""Corre las simulaciones y estima el total de esferas de la mariposa.

Uso:
    .venv/bin/python simular.py                       # valores medidos en las fotos de WhatsApp
    .venv/bin/python simular.py --grosor 11 --semillas 8

Pasos:
    1. Ajusta la mezcla (2 rondas) para que lo visible en la simulación se parezca a lo de las fotos.
    2. Con esa mezcla corre varias semillas en paralelo.
    3. Aplica la proporción total/visible de cada tamaño a los conteos de las fotos.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import time

from esferas.estimacion import adjust_mixture, describe, estimate_total, photo_visible_fractions, visible_fractions
from esferas.modelos import SIZES, BoxSpec, Mixture, PackingResult, PhotoCounts
from esferas.simulacion import PackingSimulation, SimulationSettings

# Conteo de frente en la foto 2 (WhatsApp, 1280 px): valores centrales de los rangos estimados.
# Se reemplazan cuando se cuenten las fotos originales.
DEFAULT_PHOTO = PhotoCounts(face_area_cm2=4905, front=(60, 550, 550))


def _run(args: tuple[Mixture, BoxSpec, int, SimulationSettings]) -> PackingResult:
    """Corre una simulación (función de nivel superior para poder usarla en procesos aparte).

    Args:
        args: Mezcla, caja, semilla y ajustes.

    Returns:
        El resultado de la simulación.
    """
    mixture, box, seed, settings = args
    return PackingSimulation(mixture, box, seed=seed, settings=settings).run()


def main() -> None:
    """Lee los argumentos, corre las simulaciones e imprime la estimación."""
    parser = argparse.ArgumentParser(description="Estima el total de esferas de la mariposa")
    parser.add_argument("--grosor", type=float, default=12.0, help="grosor interior en cm")
    parser.add_argument("--semillas", type=int, default=6, help="simulaciones finales en paralelo")
    parser.add_argument("--ancho", type=float, default=48.0, help="ancho de la caja virtual en cm")
    parser.add_argument("--alto", type=float, default=36.0, help="altura de llenado de la caja en cm")
    parser.add_argument("--frente", type=int, nargs=3, metavar=("G6", "M2", "C1"),
                        help="visibles de frente: 6 cm, 2 cm y 1 cm")
    parser.add_argument("--atras", type=int, nargs=3, metavar=("G6", "M2", "C1"),
                        help="visibles por detrás: 6 cm, 2 cm y 1 cm")
    parser.add_argument("--area", type=float, default=DEFAULT_PHOTO.face_area_cm2, help="área de la cara en cm²")
    args = parser.parse_args()

    photo = PhotoCounts(
        face_area_cm2=args.area,
        front=tuple(args.frente) if args.frente else DEFAULT_PHOTO.front,
        back=tuple(args.atras) if args.atras else (),
    )
    box = BoxSpec(width_cm=args.ancho, thickness_cm=args.grosor, fill_height_cm=args.alto, side_margin_cm=8)
    settings = SimulationSettings(duration_s=2.4, growth_s=0.6)
    target = photo_visible_fractions(photo)
    print("Visibles en las fotos (proporción en número):",
          ", ".join(f"{s.name} {f:.1%}" for s, f in zip(SIZES, target)))

    mixture = Mixture((0.44, 0.45, 0.11))
    with ProcessPoolExecutor() as pool:
        for round_ in range(1, 3):
            t0 = time.time()
            calib = list(pool.map(_run, [(mixture, box, 100 + round_ * 10 + s, settings) for s in range(3)]))
            sim_vis = [sum(v) / len(calib) for v in zip(*(visible_fractions(r) for r in calib))]
            print(f"\nRonda {round_} ({time.time() - t0:.0f} s): mezcla en volumen "
                  + ", ".join(f"{s.name} {f:.1%}" for s, f in zip(SIZES, mixture.volume_fractions)))
            print("  visibles en la simulación: " + ", ".join(f"{s.name} {f:.1%}" for s, f in zip(SIZES, sim_vis)))
            merged = replace(calib[0], per_size=tuple(
                replace(ps, visible_front_per_cm2=sum(r.per_size[k].visible_front_per_cm2 for r in calib) / len(calib),
                        visible_back_per_cm2=sum(r.per_size[k].visible_back_per_cm2 for r in calib) / len(calib))
                for k, ps in enumerate(calib[0].per_size)))
            mixture = adjust_mixture(mixture, merged, photo)

        t0 = time.time()
        results = list(pool.map(_run, [(mixture, box, s, settings) for s in range(args.semillas)]))
    print(f"\nSimulaciones finales ({time.time() - t0:.0f} s), mezcla "
          + ", ".join(f"{s.name} {f:.1%}" for s, f in zip(SIZES, mixture.volume_fractions)))
    for r in results:
        print(describe(r))

    est = estimate_total(results, photo)
    print(f"\nGrosor {args.grosor} cm, área {photo.face_area_cm2:.0f} cm²")
    for s, n in zip(SIZES, est.per_size):
        print(f"  {s.name:>5}: ~{n:,}")
    print(f"  TOTAL: ~{est.total:,}  (rango {est.low:,} – {est.high:,})")


if __name__ == "__main__":
    main()
