# Añadir un componente

Un componente es un módulo que define un objeto llamado `SPEC`. Su nombre es su ruta: `src/quantlab/models/reference/ewma.py` es `reference.ewma`. No hay ninguna lista que tocar. En cuanto el archivo existe, los experimentos pueden nombrarlo y las pruebas de contrato lo ejecutan.

## Qué se puede añadir

| Carpeta de `src/quantlab/` | `SPEC` es | Qué escribes |
|---|---|---|
| `features/` | `FeatureSpec` | Una función que recibe el panel y las tablas y devuelve matrices de sesión y activo |
| `models/` | `ModelSpec` | Una clase con `fit`, `predict` y `save`, y una función que la lee del disco |
| `models/neural/`, `models/fusion/` | `network_model(...)` | Solo la red: el bucle de entrenamiento y la lectura del panel son comunes |
| `postprocess/` | `StepSpec` | Un paso que corrige un pronóstico con resultados que ya se conocían |
| `placebos/` | `PlaceboSpec` | Una función que rompe una fuente de datos y deja las demás igual |
| `sources/` | `SourceSpec` | La ficha de la fuente y una función que convierte sus archivos en tablas |
| `readers/` | `ReaderSpec` | Una función que abre una versión de los datos |
| `commands/` | `Command` | La ayuda, los argumentos y lo que hace la orden |

Los contratos están en `src/quantlab/contracts/`. Un módulo que empieza por `_` es un auxiliar y nadie lo busca.

## Una variable, paso a paso

1. **Mira una que ya funciona.** `features/market/momentum.py` son veinte líneas.

2. **Escribe la tuya.** Por ejemplo, `features/market/swing.py`:

   ```python
   """Usual size of a daily move over the last 21 sessions."""

   import numpy as np

   from quantlab.contracts.components import FeatureSpec
   from quantlab.contracts.panel import Compact, Panel
   from quantlab.contracts.tables import TableReader
   from quantlab.rolling import trailing


   def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
       return {"21": np.sqrt(trailing(panel.returns**2, 21)).astype(np.float32)}


   SPEC = FeatureSpec(compute)
   ```

3. **Pasa las pruebas de contrato.** Encuentran el archivo ellas solas:

   ```sh
   uv run --no-sync pytest tests/test_contracts.py -k market.swing
   ```

4. **Úsala.** En un experimento, `features = ["market.swing"]`. La matriz llega al modelo con el nombre `market.swing.21`.

## Qué comprueban las pruebas de contrato

| Componente | Qué se le hace | Qué tiene que pasar |
|---|---|---|
| Variable | Se le corta el futuro, se le cambia por valores absurdos y se le barajan las filas | Nada del pasado cambia |
| Modelo | Se le pide un bloque entero y algunas de sus fechas sueltas; se repite; se guarda y se lee | Siempre los mismos números |
| Modelo | Se ajusta con el panel de un día y con otro construido años después y cortado en ese día | Lo mismo: no aprende de quien aún no estaba en el universo |
| Paso y sustituto | Se le corta el futuro | Nada del pasado cambia |
| Sustituto | Se compara con el panel de verdad en todo lo que no son variables ni textos | Es igual: los precios y el universo deciden los resultados |
| Fuente | Se lee su ficha | Tiene licencia, cita y una huella por archivo |
| Orden | Se le pide `--help` | Se explica |

`tests/traps/` guarda componentes mal hechos a propósito, uno por cada fallo que ya se ha visto. Si se te ocurre una forma nueva de ver el futuro que las pruebas no cazan, añade ahí la trampa y arregla la prueba.

## Fallos que se repiten

- **Calcular una media a mano.** `quantlab.rolling` tiene las que hacen falta, y todas miran solo atrás.
- **Contar a todas las columnas.** Una media del mercado cuenta solo a `panel.members`. El panel también lleva columnas de empresas que entrarán años después.
- **Leer una tabla sin decir para cuándo.** `tables.scan(tabla, instante)` da lo que se sabía en ese instante. Para saber en qué sesión entra cada fila y de qué activo habla, usa `placing.place`.
- **Poner un cero donde no hay dato.** Un hueco es `NaN`.
- **Importar una biblioteca pesada fuera de su sitio.** Se importa en el módulo que la adapta. Una orden la importa dentro de `run`, porque la línea de órdenes carga todos los módulos de `commands/` para escribir la ayuda.
- **Guardar un modelo con `pickle`.** Leerlo ejecuta el código que lleve dentro. Se guardan números en `safetensors` o en `.npz`, y los ajustes en JSON.

## Un modelo

Copia `models/reference/ewma.py`, que no estima nada, o `models/reference/log_har.py`, que sí. Hay cuatro cosas que no se ven a primera vista:

- `fit` recibe un panel que acaba el día del ajuste. Las etiquetas que aún no se conocían son `NaN`: déjalas fuera.
- `variance` es la varianza total del horizonte, no la diaria, y es una media, nunca una mediana.
- `smoke` son los ajustes más pequeños con los que el modelo todavía aprende. Las pruebas usan esos.
- Un campo desconocido en `params` es un error, así que una errata en un experimento no pasa inadvertida.

Después, escribe su archivo en `configs/experiments/<familia>/<nombre>.toml`. El `id` tiene que coincidir con la ruta:

```toml
id = "reference.ewma"
hypothesis = "Who learns nothing is the one to beat"

[model]
name = "reference.ewma"

[refit]
window = "expanding"
every = 252
```

Y ejecútalo: `quantlab run reference.ewma --span A`.

## Una red

La red recibe un `Batch` con lo que cada pareja de fecha y activo sabía al cierre, y devuelve dos cosas: la corrección que hace a un pronóstico de partida, para cada una de las 21 sesiones siguientes, y un estado del que se leen las demás cantidades. Acaba en la capa `quiet`, que empieza a cero: una red sin entrenar no corrige nada. `models/neural/gru.py` son treinta líneas y sirve de plantilla.

## Una fuente

La ficha lleva la página, la licencia, si se puede redistribuir, la cita y, para cada archivo, su dirección y su huella SHA-256. Sin huella, la descarga no empieza. Hay dos casos especiales:

- El editor corrige el archivo sin cambiarle la dirección: márcalo con `revised=True`. Una huella distinta se anota en el manifiesto, no se rechaza.
- El archivo es enorme y solo hace falta una parte: `reduce` recibe el original ya comprobado y escribe esa parte, que es lo que se queda en el disco.

`normalize` recibe la carpeta con los archivos y devuelve tablas. Cada fila lleva sus tres fechas. Si dudas entre dos horas para `available_at`, pon la más tardía: una marca que llega tarde quita señal, y una que llega pronto inventa un resultado.
