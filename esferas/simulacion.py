"""Simulación de esferas vertidas en una caja del grosor de la mariposa (método de elementos discretos).

Cada esfera es un cuerpo suave: cuando dos se enciman un poco, se empujan con un resorte amortiguado
(proporcional a lo que se enciman) y se frenan con una fricción tangencial limitada por Coulomb. Las
paredes (piso, acrílico de enfrente y de atrás, y los lados) hacen lo mismo. Con gravedad, las esferas
caen, chocan y se acomodan como en la realidad.

Para que no empiecen encimadas, arrancan en posiciones al azar en una columna alta con el 35 % de su
tamaño y crecen hasta su tamaño real mientras caen.

Lo que se mide al final, en la franja central (lejos de los lados) y lejos del piso y de la superficie:
- qué fracción del volumen ocupan las esferas;
- cuántas hay de cada tamaño por cm² de cara, contando todo el grosor;
- cuántas tocan el acrílico de enfrente y de atrás (las que se ven en una foto).
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from esferas.modelos import SIZES, BoxSpec, Mixture, PackingResult, SizeStats

GRAVITY = 981.0  # cm/s²
# Rigidez de contacto por cm de radio efectivo (dyn/cm²). Con la presión de 30 cm de esferas, las
# esferas se enciman menos del 1 % de su radio: el acomodo es el de esferas duras.
STIFFNESS = 8e5
DAMPING_RATIO = 0.6  # amortiguamiento de cada choque (1 = sin rebote)
FRICTION = 0.4  # coeficiente de fricción entre esferas y con el acrílico
AIR_DRAG = 1.0  # 1/s; el unicel es tan ligero que el aire sí lo frena
START_SCALE = 0.35  # tamaño inicial de las esferas, como fracción del real
GUESS_PACKING = 0.62  # para calcular cuántas esferas hacen falta para llenar hasta `fill_height_cm`


@dataclass(frozen=True)
class SimulationSettings:
    """Ajustes numéricos de la simulación.

    Attributes:
        duration_s: Tiempo simulado total, en segundos.
        growth_s: En cuánto tiempo crecen las esferas de `START_SCALE` a su tamaño real.
        neighbor_skin_cm: Margen extra de la lista de vecinos; se reconstruye cuando alguna esfera se
            mueve más de la mitad de esto.
        visible_tolerance_cm: Una esfera "toca" el acrílico si su borde queda a menos de esto.
    """

    duration_s: float = 1.6
    growth_s: float = 0.5
    neighbor_skin_cm: float = 0.4
    visible_tolerance_cm: float = 0.08


def sphere_counts(mixture: Mixture, box: BoxSpec) -> tuple[int, ...]:
    """Cuántas esferas de cada tamaño hacen falta para llenar la caja hasta `fill_height_cm`.

    Args:
        mixture: Proporción de cada tamaño en el volumen de esferas.
        box: La caja.

    Returns:
        Número de esferas por tamaño, en el orden de `SIZES`.
    """
    volume = box.width_cm * box.thickness_cm * box.fill_height_cm * GUESS_PACKING
    fractions = mixture.normalized().volume_fractions
    return tuple(max(1, round(volume * f / s.volume_cm3)) for f, s in zip(fractions, SIZES))


class PackingSimulation:
    """Vierte una mezcla de esferas en la caja y mide el acomodo final."""

    def __init__(self, mixture: Mixture, box: BoxSpec, seed: int = 0,
                 settings: SimulationSettings = SimulationSettings()) -> None:
        """Prepara las esferas en posiciones al azar, todavía sin simular.

        Args:
            mixture: Proporción de cada tamaño en el volumen de esferas.
            box: La caja virtual.
            seed: Semilla del azar; la misma semilla da exactamente la misma simulación.
            settings: Ajustes numéricos.
        """
        self.mixture = mixture.normalized()
        self.box = box
        self.seed = seed
        self.settings = settings
        rng = np.random.default_rng(seed)

        counts = sphere_counts(self.mixture, box)
        self.kind = np.repeat(np.arange(len(SIZES)), counts)
        self.final_radius = np.array([SIZES[k].radius_cm for k in self.kind])
        density = np.array([SIZES[k].density_g_cm3 for k in self.kind])
        self.mass = density * 4 / 3 * math.pi * self.final_radius**3

        # Columna alta con el material suelto (~30 % de ocupación) para que casi no se enciman al inicio.
        n = len(self.kind)
        column = box.fill_height_cm * GUESS_PACKING / 0.3
        r0 = self.final_radius * START_SCALE
        self.pos = np.column_stack([
            rng.uniform(r0, box.width_cm - r0),
            rng.uniform(r0, column),
            rng.uniform(r0, box.thickness_cm - r0),
        ])
        self.vel = np.zeros((n, 3))
        r_min = SIZES[int(np.argmin([s.radius_cm for s in SIZES]))]
        light = min(SIZES[k].density_g_cm3 * SIZES[k].volume_cm3 for k in range(len(SIZES)))
        # Paso de tiempo: una décima del periodo de choque más rápido (la esfera más ligera).
        k_max = STIFFNESS * max(s.radius_cm for s in SIZES) / 2
        self.dt = 0.1 * 2 * math.pi * math.sqrt((light / 2) / k_max)
        del r_min

    def radius_at(self, t: float) -> np.ndarray:
        """Radios en el instante `t`: crecen linealmente durante `growth_s`.

        Args:
            t: Tiempo simulado en segundos.

        Returns:
            Radio de cada esfera en cm.
        """
        scale = min(1.0, START_SCALE + (1 - START_SCALE) * t / self.settings.growth_s)
        return self.final_radius * scale

    def run(self) -> PackingResult:
        """Simula hasta que se acomodan y mide.

        Returns:
            El resultado medido.
        """
        steps = int(self.settings.duration_s / self.dt)
        skin = self.settings.neighbor_skin_cm
        pairs = np.empty((0, 2), dtype=np.int64)
        ref_pos = self.pos.copy()
        r_max = self.final_radius.max()
        for step in range(steps):
            t = step * self.dt
            radius = self.radius_at(t)
            moved = np.max(np.linalg.norm(self.pos - ref_pos, axis=1))
            if step == 0 or moved > skin / 2 or t < self.settings.growth_s:
                if step % 5 == 0 or moved > skin / 2 or step == 0:
                    pairs = self._neighbor_pairs(radius, r_max, skin)
                    ref_pos = self.pos.copy()
            force = self._contact_forces(pairs, radius) + self._wall_forces(radius)
            force[:, 1] -= self.mass * GRAVITY
            force -= AIR_DRAG * self.mass[:, None] * self.vel
            # Euler semi-implícito: estable para resortes con este paso de tiempo.
            self.vel += force / self.mass[:, None] * self.dt
            self.pos += self.vel * self.dt
        return self._measure()

    def _neighbor_pairs(self, radius: np.ndarray, r_max: float, skin: float) -> np.ndarray:
        """Pares de esferas lo bastante cerca como para tocarse antes de la próxima reconstrucción.

        Args:
            radius: Radios actuales.
            r_max: Radio máximo final (límite de búsqueda).
            skin: Margen extra en cm.

        Returns:
            Arreglo (m, 2) de índices de esferas.
        """
        tree = cKDTree(self.pos)
        pairs = tree.query_pairs(2 * r_max + skin, output_type="ndarray")
        if len(pairs) == 0:
            return pairs
        i, j = pairs[:, 0], pairs[:, 1]
        d = np.linalg.norm(self.pos[i] - self.pos[j], axis=1)
        return pairs[d < radius[i] + radius[j] + skin]

    def _contact_forces(self, pairs: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """Fuerzas de contacto entre esferas que se enciman (resorte + amortiguador + fricción).

        Args:
            pairs: Pares candidatos.
            radius: Radios actuales.

        Returns:
            Fuerza sobre cada esfera, (n, 3).
        """
        force = np.zeros_like(self.pos)
        if len(pairs) == 0:
            return force
        i, j = pairs[:, 0], pairs[:, 1]
        delta = self.pos[i] - self.pos[j]
        dist = np.linalg.norm(delta, axis=1)
        overlap = radius[i] + radius[j] - dist
        touching = overlap > 0
        if not touching.any():
            return force
        i, j, delta, dist, overlap = i[touching], j[touching], delta[touching], dist[touching], overlap[touching]
        normal = delta / np.maximum(dist, 1e-9)[:, None]
        r_eff = radius[i] * radius[j] / (radius[i] + radius[j])
        m_eff = self.mass[i] * self.mass[j] / (self.mass[i] + self.mass[j])
        f = self._contact(normal, overlap, self.vel[i] - self.vel[j], r_eff, m_eff)
        np.add.at(force, i, f)
        np.add.at(force, j, -f)
        return force

    def _wall_forces(self, radius: np.ndarray) -> np.ndarray:
        """Fuerzas de las cinco paredes: piso, lados y acrílico de enfrente y de atrás.

        Args:
            radius: Radios actuales.

        Returns:
            Fuerza sobre cada esfera, (n, 3).
        """
        force = np.zeros_like(self.pos)
        box = self.box
        walls = (  # (eje, posición de la pared, dirección de la normal hacia adentro)
            (1, 0.0, 1.0),
            (0, 0.0, 1.0),
            (0, box.width_cm, -1.0),
            (2, 0.0, 1.0),
            (2, box.thickness_cm, -1.0),
        )
        for axis, wall, sign in walls:
            overlap = radius - sign * (self.pos[:, axis] - wall)
            idx = np.nonzero(overlap > 0)[0]
            if len(idx) == 0:
                continue
            normal = np.zeros((len(idx), 3))
            normal[:, axis] = sign
            force[idx] += self._contact(normal, overlap[idx], self.vel[idx], radius[idx], self.mass[idx])
        return force

    @staticmethod
    def _contact(normal: np.ndarray, overlap: np.ndarray, rel_vel: np.ndarray, r_eff: np.ndarray,
                 m_eff: np.ndarray) -> np.ndarray:
        """Fuerza de un contacto: resorte y amortiguador en la normal, fricción limitada en la tangente.

        Args:
            normal: Normal unitaria que apunta hacia el cuerpo que recibe la fuerza, (m, 3).
            overlap: Cuánto se enciman, en cm.
            rel_vel: Velocidad relativa del cuerpo respecto al otro, (m, 3).
            r_eff: Radio efectivo del contacto.
            m_eff: Masa efectiva del contacto.

        Returns:
            Fuerza sobre el cuerpo, (m, 3).
        """
        k = STIFFNESS * r_eff
        c = 2 * DAMPING_RATIO * np.sqrt(k * m_eff)
        vn = np.einsum("ij,ij->i", rel_vel, normal)
        fn = np.maximum(k * overlap - c * vn, 0.0)  # solo empuja, nunca jala
        vt = rel_vel - vn[:, None] * normal
        vt_norm = np.linalg.norm(vt, axis=1)
        ft = np.minimum(c * vt_norm, FRICTION * fn)
        tangent = vt / np.maximum(vt_norm, 1e-9)[:, None]
        return fn[:, None] * normal - ft[:, None] * tangent

    def _measure(self) -> PackingResult:
        """Mide la franja central, lejos del piso y de la superficie libre.

        Returns:
            El resultado.
        """
        box, r, tol = self.box, self.final_radius, self.settings.visible_tolerance_cm
        r_max = r.max()
        top = np.percentile(self.pos[:, 1] + r, 98)
        x0, x1 = box.side_margin_cm, box.width_cm - box.side_margin_cm
        y0, y1 = 2 * r_max, top - 2 * r_max
        if y1 <= y0:
            raise RuntimeError("La caja quedó muy baja para medir: sube fill_height_cm")
        area = (x1 - x0) * (y1 - y0)
        inside = (self.pos[:, 0] >= x0) & (self.pos[:, 0] < x1) & (self.pos[:, 1] >= y0) & (self.pos[:, 1] < y1)
        front = self.pos[:, 2] - r < tol
        back = box.thickness_cm - (self.pos[:, 2] + r) < tol

        per_size = tuple(
            SizeStats(
                size=size,
                total_per_cm2=float(np.sum(inside & (self.kind == k))) / area,
                visible_front_per_cm2=float(np.sum(inside & front & (self.kind == k))) / area,
                visible_back_per_cm2=float(np.sum(inside & back & (self.kind == k))) / area,
            )
            for k, size in enumerate(SIZES)
        )
        return PackingResult(
            mixture=self.mixture,
            box=box,
            packing_fraction=self._packing_fraction(x0, x1, y0, y1),
            per_size=per_size,
            spheres=len(self.kind),
            measured_area_cm2=area,
            seed=self.seed,
        )

    def _packing_fraction(self, x0: float, x1: float, y0: float, y1: float, voxel: float = 0.2) -> float:
        """Fracción del volumen ocupada por esferas, contando voxeles de 2 mm dentro de la región.

        Contar por voxeles evita el error de contar esferas enteras cuyo centro cae dentro (con esferas de
        6 cm, ese error es grande).

        Args:
            x0: Límite izquierdo de la región.
            x1: Límite derecho.
            y0: Límite inferior.
            y1: Límite superior.
            voxel: Lado del voxel en cm.

        Returns:
            La fracción ocupada, de 0 a 1.
        """
        nx, ny, nz = (int(math.ceil(v / voxel)) for v in (x1 - x0, y1 - y0, self.box.thickness_cm))
        filled = np.zeros((nx, ny, nz), dtype=bool)
        xs = x0 + (np.arange(nx) + 0.5) * voxel
        ys = y0 + (np.arange(ny) + 0.5) * voxel
        zs = (np.arange(nz) + 0.5) * voxel
        for (cx, cy, cz), rad in zip(self.pos, self.final_radius):
            ix = np.nonzero(np.abs(xs - cx) <= rad)[0]
            iy = np.nonzero(np.abs(ys - cy) <= rad)[0]
            iz = np.nonzero(np.abs(zs - cz) <= rad)[0]
            if len(ix) == 0 or len(iy) == 0 or len(iz) == 0:
                continue
            dx = (xs[ix] - cx)[:, None, None] ** 2
            dy = (ys[iy] - cy)[None, :, None] ** 2
            dz = (zs[iz] - cz)[None, None, :] ** 2
            filled[np.ix_(ix, iy, iz)] |= dx + dy + dz <= rad**2
        return float(filled.mean())
