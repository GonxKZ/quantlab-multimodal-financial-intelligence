# QuantLab

[![CI](https://github.com/GonxKZ/quantlab-multimodal-financial-intelligence/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GonxKZ/quantlab-multimodal-financial-intelligence/actions/workflows/ci.yml)

QuantLab estudia hasta dónde se puede anticipar la volatilidad, los retornos y las pérdidas extremas de acciones y fondos cotizados de Estados Unidos con datos diarios públicos. Compara con las mismas reglas una regresión de tres medias, árboles, redes profundas y modelos ya preentrenados, y mide si las noticias, la macroeconomía y las cuentas de las empresas añaden algo.

En este terreno es más fácil engañarse que acertar: basta con que un dato entre un día antes de tiempo. Por eso hay tres cosas que el código no deja hacer: leer un dato antes de que se publicara, ajustar un modelo con días posteriores a los que predice y mirar el periodo de prueba sin haber publicado antes el plan.

## Qué quiere contestar

- ¿Se puede predecir el retorno de mañana?
- ¿Algún modelo aprendido mejora a una regresión con tres medias de la volatilidad pasada?
- ¿Cuánto de lo que acierta un modelo preentrenado es memoria de los años que ya leyó?
- ¿Aportan la macroeconomía, los hechos relevantes y las cuentas, o lo mismo que un sustituto sin información?
- ¿La ventaja está siempre, o solo cuando la volatilidad ya era alta?
- ¿Combinar las fuentes dentro de una red mejora a promediar modelos?
- ¿Una predicción mejor cambia una cartera después de pagar costes?

Un «no» y un «con esta muestra no se puede saber» se publican igual que un «sí».

## Probarlo

Hace falta Linux en un procesador x86-64, un compilador de C++20 y [uv](https://docs.astral.sh/uv/), que instala Python 3.12 si no lo tienes. Con el repositorio clonado:

```bash
uv sync --frozen --extra cpu
uv run --no-sync quantlab demo
```

La demostración inventa un mercado, ajusta dos modelos avanzando día a día y compara lo que dijeron con lo que pasó. No descarga datos, no pide una tarjeta gráfica y no deja nada en el disco. Esto es lo que escribe:

```text
An invented market of 9 companies and 2 funds, 2010-01-04 to 2014-12-31. No price in it is real.
Forecasts of the variance over the next sessions, made at every close from 2014-01-02 to 2014-12-31.

QLIKE, the lower the better        1 ahead     5 ahead    21 ahead
reference.ewma                     -8.0931     -6.4763     -5.0318
reference.log_har                  -8.0997     -6.4822     -5.0375
```

Las columnas son horizontes de 1, 5 y 21 sesiones de bolsa. QLIKE mide cuánto se aleja la varianza prevista de la que hubo y castiga más quedarse corto que pasarse. Sale negativo porque la varianza de un día es un número muy pequeño y la fórmula toma su logaritmo. `reference.ewma` es una media de los días pasados que da más peso a los últimos; `reference.log_har`, una regresión con las medias de un día, una semana y un mes. Que una gane aquí no dice nada de un mercado real.

## Lanzar un experimento

Un experimento es un archivo TOML: qué modelo, con qué variables y cada cuánto se reajusta. Los del estudio completo están en `configs/` y necesitan los datos reales, que aún no se descargan solos. El estudio corto de la demostración sirve para probar las órdenes:

```bash
export QUANTLAB_CONFIGS=src/quantlab/demo
uv run --no-sync quantlab run reference.log_har --span B
uv run --no-sync quantlab search reference.log_har --span A
```

`--span` elige el tramo de fechas: `A` y `B` son las dos validaciones. Cada ejecución aparece entera en `runs/<fecha>-<huella>/`, con lo que predijo, su configuración, las huellas de los datos que leyó y el modelo. Si la cortas a mitad y repites la orden, sigue por donde iba y llega a los mismos números. Si ya estaba hecha, la enseña sin volver a calcularla. El tramo `test` está sellado: pedirlo da un error mientras nadie haya abierto un plan publicado.

## Qué hay y qué falta

| Pieza | Estado |
|---|---|
| Contratos, recorrido en el tiempo, ejecuciones que se reanudan, descarga por huella y mercado inventado | Funcionan |
| Modelos | Media exponencial, Log-HAR y una red GRU. El ajuste de GARCH en C++ está probado, pero aún no lo usa ningún modelo |
| Datos reales: precios, universo, macroeconomía, cuentas y avisos | Faltan |
| Árboles, ocho redes, modelos preentrenados y fusión de fuentes | Faltan |
| Contrastes estadísticos, plan y apertura de la prueba | Faltan |
| Registro de modelos, API y vigilancia | Faltan |
| Simulador de cartera con costes y límites de liquidez | Falta |

Todavía no hay ningún resultado con datos reales.

## Privacidad

QuantLab no informa a nadie de cómo lo usas. Las bibliotecas de Hugging Face informan a sus autores de cómo se usan si nadie les dice lo contrario: QuantLab lo apaga antes de cargarlas. Si ya habías fijado `HF_HUB_DISABLE_TELEMETRY`, respeta tu valor. Las descargas no mandan cookies, nombre ni correo.

## Documentación

- [Arquitectura](docs/arquitectura.md): los módulos, el recorrido de un dato y las reglas que impiden ver el futuro.
- [Añadir un componente](docs/guias/nuevo-componente.md): una variable, un modelo, una red, una fuente o una orden.
- [Desarrollo](docs/guias/desarrollo.md): comprobaciones, variables de entorno, integración continua y versiones.
- Decisiones: [componentes por el nombre de su módulo](docs/adr/0001-componentes-por-el-nombre-de-su-modulo.md) y [protocolo fijo y prueba sellada](docs/adr/0002-protocolo-fijo-y-prueba-sellada.md).
- [Cómo contribuir](CONTRIBUTING.md), [seguridad](SECURITY.md) y [cambios](CHANGELOG.md).

## Licencia

El código se publica con licencia [MIT](LICENSE). Los datos y los pesos de terceros conservan la suya y no se incluyen en el repositorio. Nada de esto es un consejo de inversión.
