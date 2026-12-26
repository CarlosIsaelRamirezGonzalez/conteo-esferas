"""Modelos de datos del conteo: tamaños de esfera, mezclas, la caja simulada y sus resultados.

Unidades: centímetros, gramos y segundos.
"""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class SphereSize:
    """Un tamaño de esfera.

    Attributes:
        name: Nombre corto para mostrar, p. ej. "6 cm".
        diameter_cm: Diámetro en centímetros.
        density_g_cm3: Densidad del material (unicel ~0.03, plástico dorado ~1.05). Importa porque las
            pesadas se cuelan hacia abajo entre las ligeras al verterlas.
    """

    name: str
    diameter_cm: float
    density_g_cm3: float

    @property
    def radius_cm(self) -> float:
        """Radio en centímetros."""
        return self.diameter_cm / 2

    @property
    def volume_cm3(self) -> float:
        """Volumen de una esfera en cm³."""
        return 4 / 3 * math.pi * self.radius_cm**3


# Los tres tamaños de la mariposa.
LARGE = SphereSize("6 cm", 6.0, 0.03)
MEDIUM = SphereSize("2 cm", 2.0, 0.03)
SMALL = SphereSize("1 cm", 1.0, 1.05)
SIZES: tuple[SphereSize, ...] = (LARGE, MEDIUM, SMALL)


@dataclass(frozen=True)
class Mixture:
    """Proporción de cada tamaño en el volumen de esferas (no en número).

    Attributes:
        volume_fractions: Fracción del volumen de esferas que ocupa cada tamaño, en el orden de `SIZES`.
            Se normaliza para que sume 1.
    """

    volume_fractions: tuple[float, ...]

    def normalized(self) -> "Mixture":
        """La misma mezcla con fracciones que suman 1.

        Returns:
            Una mezcla nueva normalizada.

        Raises:
            ValueError: Si todas las fracciones son cero o alguna es negativa.
        """
        if any(f < 0 for f in self.volume_fractions) or sum(self.volume_fractions) <= 0:
            raise ValueError(f"Mezcla inválida: {self.volume_fractions}")
        total = sum(self.volume_fractions)
        return Mixture(tuple(f / total for f in self.volume_fractions))


@dataclass(frozen=True)
class BoxSpec:
    """La caja virtual: un pedazo de la mariposa con su mismo grosor.

    Attributes:
        width_cm: Ancho (eje x). Se mide solo la franja central, lejos de las paredes laterales.
        thickness_cm: Grosor interior entre el acrílico de enfrente y el de atrás (eje z).
        fill_height_cm: Altura aproximada a la que se llena (eje y, la gravedad apunta a -y).
        side_margin_cm: Franja que se descarta junto a cada pared lateral al medir.
    """

    width_cm: float = 40.0
    thickness_cm: float = 12.0
    fill_height_cm: float = 30.0
    side_margin_cm: float = 8.0


@dataclass(frozen=True)
class SizeStats:
    """Lo medido para un tamaño en la región central de la caja.

    Attributes:
        size: El tamaño de esfera.
        total_per_cm2: Esferas por cm² de cara (contando todo el grosor).
        visible_front_per_cm2: Esferas que tocan el acrílico de enfrente, por cm² de cara.
        visible_back_per_cm2: Lo mismo para el acrílico de atrás.
    """

    size: SphereSize
    total_per_cm2: float
    visible_front_per_cm2: float
    visible_back_per_cm2: float

    @property
    def total_per_visible(self) -> float:
        """Cuántas hay en total por cada una que se ve (promedio de enfrente y atrás).

        Returns:
            La proporción, o `math.inf` si no se vio ninguna.
        """
        visible = (self.visible_front_per_cm2 + self.visible_back_per_cm2) / 2
        return self.total_per_cm2 / visible if visible > 0 else math.inf


@dataclass(frozen=True)
class PackingResult:
    """Resultado de una simulación.

    Attributes:
        mixture: La mezcla que se vertió.
        box: La caja usada.
        packing_fraction: Fracción del volumen ocupada por esferas en la región medida (0 a 1).
        per_size: Lo medido para cada tamaño, en el orden de `SIZES`.
        spheres: Cuántas esferas tenía la simulación.
        measured_area_cm2: Área de cara de la región medida.
        seed: Semilla del azar usada.
    """

    mixture: Mixture
    box: BoxSpec
    packing_fraction: float
    per_size: tuple[SizeStats, ...]
    spheres: int
    measured_area_cm2: float
    seed: int


@dataclass(frozen=True)
class PhotoCounts:
    """Esferas visibles contadas en las fotos, por cara.

    Attributes:
        face_area_cm2: Área de la cara de la mariposa en cm².
        front: Visibles de frente, en el orden de `SIZES`.
        back: Visibles por detrás, en el orden de `SIZES`. Si no se contaron, igual que `front`.
    """

    face_area_cm2: float
    front: tuple[int, ...]
    back: tuple[int, ...] = field(default=())

    def visible_per_cm2(self) -> tuple[float, ...]:
        """Visibles por cm² de cara, promediando enfrente y atrás.

        Returns:
            Una densidad por tamaño, en el orden de `SIZES`.
        """
        back = self.back or self.front
        return tuple((f + b) / 2 / self.face_area_cm2 for f, b in zip(self.front, back))


@dataclass(frozen=True)
class Estimate:
    """Cuántas esferas hay en total, según fotos + simulación.

    Attributes:
        per_size: Total estimado de cada tamaño, en el orden de `SIZES`.
        low: Límite bajo del rango (percentil 10 de las simulaciones).
        high: Límite alto del rango (percentil 90).
    """

    per_size: tuple[int, ...]
    low: int
    high: int

    @property
    def total(self) -> int:
        """Total de esferas de todos los tamaños."""
        return sum(self.per_size)
