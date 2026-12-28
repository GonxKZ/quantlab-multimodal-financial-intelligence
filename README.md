# QuantLab

QuantLab estudia hasta dónde se puede anticipar la distribución de los retornos, la volatilidad y las pérdidas extremas de un mercado. Combina precios, datos macroeconómicos, cuentas de empresas y noticias, y compara modelos sencillos, redes profundas y modelos ya preentrenados con las mismas reglas. Cada dato lleva la fecha en la que de verdad se pudo conocer, para que ningún modelo aprenda del futuro.

## Probarlo

Hace falta Linux en un procesador x86-64, un compilador de C++20 y [uv](https://docs.astral.sh/uv/), que instala Python 3.12 si no lo tienes. Con el repositorio clonado:

```bash
uv sync --frozen --extra cpu
uv run --no-sync quantlab demo
```

La demostración usa un mercado inventado: no descarga datos ni pide una tarjeta gráfica.

## Estado

Están los contratos que comparten todas las piezas, dos modelos de referencia, una red recurrente y el mercado inventado. Los datos reales, los demás modelos y los resultados llegarán en los próximos cambios.

## Licencia

El código se publica con licencia [MIT](LICENSE). Los datos y los modelos de terceros conservan la suya y no se incluyen en el repositorio.
