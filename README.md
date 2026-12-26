# conteo-esferas

¿Cuántas esferas hay dentro de una mariposa de acrílico? Estimación con **visión por computadora** sobre
fotos y una **simulación física** de esferas vertidas, todo con software.

La mariposa es una instalación de un centro comercial: dos caras de acrílico transparente llenas de esferas
de tres tamaños:

| Tamaño | Material | Densidad usada |
|---|---|---|
| 6 cm | unicel blanco | 0.03 g/cm³ |
| 2 cm | unicel blanco | 0.03 g/cm³ |
| 1 cm | plástico dorado | 1.05 g/cm³ |

Solo se ve la capa que toca el acrílico; el interior es una caja negra. El proyecto estima el total
combinando lo que se ve con lo que una simulación dice que hay detrás.

---

## Resultado actual

Con las fotos de WhatsApp (1280 px) y 12 cm de grosor:

| Tamaño | Estimado |
|---|---|
| 6 cm | ~210 |
| 2 cm | ~3,040 |
| 1 cm | ~3,930 |
| **Total** | **~7,200** |

Rango honesto: **~5,800 – 8,800**. Lo que más pesa es la precisión de los conteos en las fotos (ver
[Incertidumbre](#incertidumbre)). Con las fotos originales en alta resolución se espera acotarlo bastante.

---

## Proceso

### 1. Escala y medidas desde las fotos

Las esferas de 6 cm sirven de regla. En la foto de frente miden unos 70 px de diámetro:

$$
s = \frac{70\ \text{px}}{6\ \text{cm}} \approx 11.7\ \text{px/cm}
$$

Con esa escala, el contorno de la mariposa (polígono marcado a mano, `herramientas/contorno_frente.txt`)
da su tamaño y el área de una cara:

$$
A = \frac{A_{\text{px}}}{s^2} \approx 4{,}905\ \text{cm}^2 \qquad (\approx 102 \times 73\ \text{cm})
$$

El **grosor interior** sale de las fotos de lado, donde la mariposa se ve de canto: caben dos esferas de
6 cm a lo ancho, así que $t \approx 12$ cm (rango probable 10–13 cm).

### 2. Conteo de lo visible (`herramientas/contar_fotos.py`)

Con OpenCV, en la foto de frente:

1. **Doradas (1 cm):** máscara por color en HSV (tono 12–34, saturación ≥ 45, brillo ≥ 90). Cada esfera es
   un máximo local de la transformada de distancia de esa máscara, con separación mínima de $1.3\,r$.
2. **Blancas (6 y 2 cm):** transformada de Hough de círculos con radios esperados $r = (d/2)\,s$, buscando
   cada tamaño con su rango ($0.7r$–$1.3r$ para las de 6 cm; $0.65r$–$1.45r$ para las de 2 cm).
3. **Filtro de las grandes:** Hough confunde un grupo de esferas chicas con una grande. Un círculo se acepta
   como esfera de 6 cm solo si su interior es liso y blanco: más del 80 % de pixeles blancos, menos del 3 %
   dorados y menos del 3.5 % de bordes (Canny).

Conteo de frente: 6 cm = 29 detectadas (~55–65 a ojo), 2 cm = 526, doradas = 405 (~450–650). Para la
estimación se usan los valores centrales: **60, 550 y 550**.

### 3. Primera estimación: solo volumen (descartada)

Volumen interior, fracción ocupada $\phi$ supuesta y mezcla tomada de la superficie:

$$
V = A \cdot t, \qquad N_i = \frac{\phi\, V\, f_i}{v_i}, \qquad v_i = \tfrac{4}{3}\pi r_i^3
$$

donde $f_i$ es la fracción del volumen de esferas de cada tamaño, estimada con el área que cubre cada
tamaño en la foto ($f \approx 44\%,\ 45\%,\ 11\%$). Con $\phi \approx 0.60$ dio **~11,350**.

Tenía dos supuestos sin respaldo: el valor de $\phi$, y que la superficie representa el interior. La
simulación mide los dos.

### 4. Simulación por elementos discretos (`esferas/simulacion.py`)

No hace falta simular la mariposa entera: basta un pedazo con su mismo grosor. La caja virtual mide 48 cm
de ancho y 12 cm de grosor, y se llena hasta ~36 cm: unas 2,700 esferas. La gravedad apunta a $-y$ y el
grosor va en $z$.

**Contacto entre dos esferas.** Si se enciman, con traslape $\delta = r_i + r_j - \lVert \mathbf{x}_i -
\mathbf{x}_j \rVert > 0$ y normal $\hat{\mathbf n}$:

$$
r_{\text{ef}} = \frac{r_i r_j}{r_i + r_j}, \qquad m_{\text{ef}} = \frac{m_i m_j}{m_i + m_j}, \qquad
k = K\, r_{\text{ef}}, \qquad c = 2\zeta\sqrt{k\, m_{\text{ef}}}
$$

$$
F_n = \max\left(k\,\delta - c\, v_n,\ 0\right) \qquad \text{(resorte + amortiguador; solo empuja)}
$$

$$
F_t = \min\left(c\,\lVert \mathbf v_t \rVert,\ \mu F_n\right) \qquad \text{(fricción tangencial con tope de Coulomb)}
$$

$$
\mathbf F = F_n\, \hat{\mathbf n} - F_t\, \hat{\mathbf t}
$$

con $K = 8\times10^5$ dyn/cm², $\zeta = 0.6$ y $\mu = 0.4$. El piso, los lados y el acrílico de enfrente
y de atrás usan la misma fórmula, con la pared como cuerpo de masa infinita.

**Movimiento.** Además del contacto actúan la gravedad y el arrastre del aire, que frena de verdad al
unicel por lo ligero que es. Se integra con Euler semi-implícito:

$$
\mathbf a_i = \frac{\sum \mathbf F}{m_i} - g\,\hat{\mathbf y} - \beta\, \mathbf v_i, \qquad
\mathbf v_i \leftarrow \mathbf v_i + \mathbf a_i\, \Delta t, \qquad
\mathbf x_i \leftarrow \mathbf x_i + \mathbf v_i\, \Delta t
$$

con $g = 981$ cm/s² y $\beta = 1$ s⁻¹. El paso de tiempo es una décima del periodo del choque más rápido
(el de la esfera más ligera):

$$
\Delta t = 0.1 \cdot 2\pi \sqrt{\frac{m_{\min}/2}{k_{\max}}} \approx 1.4\times10^{-4}\ \text{s}
$$

**Arranque sin encimarse.** Las esferas empiezan en posiciones al azar en una columna alta, con el 35 % de
su tamaño, y crecen linealmente hasta su tamaño real en los primeros 0.6 s mientras caen. Se simulan
2.4 s en total.

**Vecinos.** Para no revisar todos los pares, se usa una lista de vecinos con un árbol k-d (SciPy) y un
margen de 0.4 cm. Se reconstruye cuando alguna esfera se mueve más de la mitad de ese margen.

**Medición.** Solo en la franja central (lejos de los lados) y lejos del piso y de la superficie libre:

- **Fracción ocupada $\phi$:** contando voxeles de 2 mm. Contar esferas enteras por su centro tiene mucho
  error con esferas de 6 cm.
- **Total por cm² de cara:** cuántos centros de esferas de cada tamaño caen en la región, entre su área:

$$
n_i = \frac{C_i}{A_{\text{región}}}, \qquad C_i = \text{número de centros de tamaño } i \text{ dentro de la región}
$$

- **Visibles por cm² de cara:** las que tocan el acrílico, con su borde a menos de 0.08 cm:
  $z - r < 0.08$ (enfrente) o $t - (z + r) < 0.08$ (atrás).
- **Proporción total/visible** de cada tamaño:

$$
R_i = \frac{n_i}{\tfrac{1}{2}\left(n^{\text{enf}}_{i,\text{vis}} + n^{\text{atr}}_{i,\text{vis}}\right)}
$$

**Prueba de cordura.** Con esferas de un solo tamaño el simulador da $\phi = 0.585$, dentro de lo que se
conoce para esferas vertidas con fricción (0.55–0.64) y un poco abajo por el efecto de las paredes
(`tests/test_simulacion.py`).

### 5. Calibrar la mezcla con las fotos (`esferas/estimacion.py`)

La mezcla interior no se conoce. Se ajusta hasta que la proporción de tamaños **visibles** en la
simulación ($p^{\text{sim}}_i$) coincida con la de las fotos ($p^{\text{foto}}_i$), corrigiendo la
fracción en volumen de cada tamaño:

$$
f_i' = \frac{f_i \cdot p^{\text{foto}}_i / p^{\text{sim}}_i}{\sum_j f_j \cdot p^{\text{foto}}_j / p^{\text{sim}}_j}
$$

Dos rondas, con tres simulaciones por ronda:

| | 6 cm | 2 cm | 1 cm |
|---|---|---|---|
| Visibles en las fotos | 5.2 % | 47.4 % | 47.4 % |
| Mezcla inicial (volumen) | 44.0 % | 45.0 % | 11.0 % |
| → visibles en la simulación | 2.4 % | 39.0 % | 58.6 % |
| Mezcla ronda 2 | 59.8 % | 34.5 % | 5.6 % |
| → visibles en la simulación | 6.0 % | 45.6 % | 48.4 % |
| **Mezcla final** | **55.4 %** | **38.7 %** | **5.9 %** |

### 6. Estimación final

Con la mezcla calibrada se corren 6 simulaciones con distintas semillas. Cada una da sus $R_i$, que se
aplican a lo visible en las fotos:

$$
N_i = \underbrace{\frac{V^{\text{enf}}_i + V^{\text{atr}}_i}{2A}}_{\text{visibles por cm}^2\ \text{en la foto}} \cdot R_i \cdot A
$$

El valor central es el promedio entre simulaciones, y el rango de la simulación, los percentiles 10 y 90
del total.

| | 6 cm | 2 cm | 1 cm |
|---|---|---|---|
| Total/visible ($R_i$, promedio) | ~3.5 | ~5.5 | ~7.1 |
| Fracción ocupada $\phi$ | | 0.68 | |
| **Total estimado** | **~210** | **~3,040** | **~3,930** |

**Total ≈ 7,200** (entre simulaciones: 6,930 – 7,490).

### Qué aprendimos de la simulación

- **La superficie no representa el interior.** Las esferas chicas se acomodan mejor contra la pared plana,
  y las grandes quedan más adentro. Por eso, para ver en la superficie la misma proporción que en las fotos,
  el interior necesita más esferas grandes (55 % del volumen, no 44 %), y el total baja de ~11,350 a ~7,200.
- **La mezcla de tamaños se acomoda más apretada:** $\phi \approx 0.68$ en lugar del 0.60 supuesto, porque
  las chicas llenan los huecos entre las grandes.
- **El dato de la foto encaja:** las doradas visibles en la simulación (0.117/cm²) casi coinciden con las de
  la foto (0.112/cm²).

---

## Incertidumbre

El rango de 6,930 – 7,490 solo cubre la variación entre simulaciones. Faltan dos fuentes que pesan más:

| Fuente | Efecto en el total |
|---|---|
| Conteo de doradas en la foto comprimida (450–650) | ~6,200 – 8,200 |
| Grosor interior (10–13 cm) | ±8 % por cada cm |
| Lo escondido en el centro (no se ve en ninguna foto) | no se puede eliminar; la simulación lo modela en promedio |

Rango combinado: **~5,800 – 8,800**.

Límites del modelo: la fricción no simula la rotación de las esferas; se supone que se vertieron
mezcladas (en las fotos las grandes se ven arriba de las alas, lo que sugiere cierta separación por tamaño);
y la caja representa la parte central, sin los bordes curvos de las alas.

## Siguiente paso

1. Contar en las **fotos originales**, sin la compresión de WhatsApp: las doradas de 1 cm se distinguen
   mejor, y se puede contar también la cara de atrás.
2. Medir el grosor en las fotos de lado con más precisión.
3. Mapa por zonas (arriba, centro, abajo), cada una con su mezcla calibrada.

---

## Uso

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m unittest discover -s tests      # pruebas (≈ 6 s)
.venv/bin/python simular.py                          # calibra y estima (≈ 3 min en 12 núcleos)
.venv/bin/python simular.py --grosor 11 --frente 60 550 550 --atras 62 540 600
.venv/bin/python herramientas/contar_fotos.py foto.jpg marcada.jpg 11.7 "$(cat herramientas/contorno_frente.txt)"
```

| Opción de `simular.py` | Qué es |
|---|---|
| `--grosor` | grosor interior en cm (12) |
| `--frente G6 M2 C1` | visibles de frente: 6 cm, 2 cm y 1 cm |
| `--atras G6 M2 C1` | visibles por detrás (si no se da, se usa el frente) |
| `--area` | área de una cara en cm² (4905) |
| `--semillas` | simulaciones finales (6) |
| `--ancho`, `--alto` | tamaño de la caja virtual en cm (48 × 36) |

## Estructura

```
esferas/
  modelos.py      tamaños, mezcla, caja, resultados (dataclasses)
  simulacion.py   simulación por elementos discretos y medición
  estimacion.py   calibración de la mezcla y estimación del total
herramientas/
  contar_fotos.py       conteo de esferas visibles en una foto (OpenCV)
  contorno_frente.txt   contorno de la mariposa en la foto de frente
simular.py        corre todo en paralelo e imprime la estimación
tests/            pruebas (unittest)
```

Dependencias: `numpy`, `scipy` y `opencv-python`. No se usa un motor de física externo: PyBullet no tiene
versión para Python 3.14, y el simulador cabe en ~300 líneas.

El código está en inglés; los comentarios y la documentación, en español.
