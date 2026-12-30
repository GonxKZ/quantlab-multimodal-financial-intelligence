# Arquitectura

Este documento cuenta cómo está hecho QuantLab y por qué. Empieza por las reglas que ordenan el diseño, sigue con los módulos y acaba con lo que queda guardado en el disco. Las decisiones que costó tomar tienen su propia página en [adr/](adr/).

## Cinco reglas

El código impone las cuatro primeras. La quinta hoy solo se aplica en `quantlab demo`.

1. **Nada se usa antes de tiempo.** Quien lee una tabla dice para qué instante, y recibe solo las filas que ya se conocían entonces.
2. **El futuro no está en memoria.** Para ajustar un modelo, el panel se recorta en la fecha del ajuste; para predecir un bloque de fechas, en la última de ellas. Un modelo con un fallo aún podría mirar adelante dentro del bloque. Por eso cada bloque repite una fecha al azar con el panel cortado ahí, y si el número cambia lanza `LookAheadError`.
3. **Quién va a entrar en el universo también es futuro.** El panel tiene una columna por cada activo que pertenece al universo en algún momento. Un modelo común a todos aprende solo de los días en que cada activo ya pertenecía.
4. **La prueba está sellada.** Pedir un pronóstico del último tramo lanza `SealedPeriodError` si no hay un plan abierto. Lo explica [la decisión 2](adr/0002-protocolo-fijo-y-prueba-sellada.md).
5. **Los que se comparan se puntúan en las mismas filas y con la misma verdad.** Si un método no da un número en una fila, esa fila sale para todos. Falta la orden que puntuará un estudio entero, que es donde más importa.

## Los módulos

![Quién llama a quién en QuantLab](diagramas/modulos.svg)

Una orden abre un `Workspace`, que reúne los ajustes de la máquina, el protocolo, las tablas y las ejecuciones guardadas. Después pide a `experiments` que ejecute un archivo de configuración. Los componentes de la tercera franja no se inscriben en ninguna lista: `discovery` los encuentra por el nombre de su módulo ([decisión 1](adr/0001-componentes-por-el-nombre-de-su-modulo.md)).

| Módulo | Qué hace |
|---|---|
| `contracts` | Tablas, panel, pronóstico, modelo, componentes y ejecuciones: lo que comparten todos |
| `discovery` | Encuentra componentes por el nombre de su módulo |
| `config` | Lee y valida los ajustes de la máquina, el protocolo y los experimentos |
| `workspace` | Abre todo lo que necesita una orden y monta el panel de un tramo |
| `assemble` | Convierte tablas en panel: precios, objetivos, variables y textos |
| `placing` | Dice en qué sesión se conoció una fila y de qué activo habla |
| `rolling` | Medias que solo miran atrás; las usan todas las variables |
| `sessions` | Sesiones y cierres de la bolsa de Nueva York |
| `walkforward` | Ajusta y predice bloque a bloque |
| `experiments` | Ejecuta un experimento, lo reanuda y no repite lo que ya está hecho |
| `runs`, `files`, `provenance` | Escriben las ejecuciones enteras y anotan con qué código y en qué máquina salieron |
| `methods` | Promedia semillas y experimentos, y les aplica sus correcciones |
| `training` | Bucle de entrenamiento que comparten las redes |
| `download` | Descarga archivos por su huella y sigue tras un corte |
| `synthetic`, `demo` | El mercado inventado y el estudio corto que lo usa |

Hay más carpetas con solo su `__init__.py` (`store`, `universe`, `text`, `registry`, `serving`, `monitoring`, `portfolio`, `reporting`, `confirmatory` y `placebos`). Reservan el sitio de lo que falta.

**Quién puede importar a quién.**

- `contracts` no importa nada del resto del paquete.
- `models` no importa `evaluation`, `confirmatory` ni `reporting`, y `evaluation` no importa `models` ni `training`. Así nadie ajusta la medida al modelo.
- `evaluation` no importa `portfolio`. Predecir bien y ganar dinero son dos informes.
- Las bibliotecas pesadas o sin tipos (torch, XGBoost, LightGBM, CatBoost, scikit-learn, arch, statsmodels, chronos, timesfm, uni2ts y transformers) solo se importan en el módulo que las adapta. `quantlab --help` funciona aunque no estén instaladas.

`tests/test_boundaries.py` lee los `import` del código y falla si alguno se salta estas reglas.

No hay capas de dominio, aplicación e infraestructura. Los límites con el exterior son dos y ya tienen contrato: `TableReader`, de dónde salen los datos, y `Forecaster`, quién predice.

## El recorrido de un dato

![El recorrido de un dato en QuantLab](diagramas/recorrido.svg)

**Tablas.** Hay once, y sus columnas y claves están en `contracts/tables.py`. Las que describen el mundo llevan tres fechas: cuándo ocurrió el hecho (`event_at`), cuándo lo publicó la fuente (`published_at`) y desde cuándo puede usarlo un modelo (`available_at`). El código solo filtra por la tercera. Un informe que la empresa presenta a las 17:45 entra al día siguiente, porque el mercado ya había cerrado. `check` rechaza una fila que se use antes de ocurrir o de publicarse, una clave repetida y una columna de otro tipo.

**Panel.** Es una matriz con una fila por sesión y una columna por activo. La fila `t` contiene solo lo que se sabía al cierre de esa sesión, y un hueco es un valor que no se observó. Si un día falta el precio, el retorno de la sesión siguiente cuenta todo lo que pasó desde el último cierre visto, también las divisiones y los dividendos. `Panel.until(t)` borra de verdad todo lo posterior.

**Bloque.** Un ajuste sirve para varias fechas seguidas: ese es el bloque. En el ajuste, la etiqueta de una fecha que aún no se había resuelto es un hueco, así que el modelo no puede aprender de ella.

**Ejecución.** Cada bloque se guarda en cuanto termina. Al acabar el último, todos juntos pasan a ser una carpeta que nadie modifica después.

**Medida.** `methods.combine` promedia las semillas de cada experimento, corrige cada parte con su propia historia y promedia las partes en las fechas que comparten. Lo que sale se compara con la varianza que hubo.

## Las fechas

El protocolo real está en `configs/protocol.toml` y se fijó antes de entrenar ningún modelo.

| Tramo | Se predice desde | Se puntúa | Para qué |
|---|---|---|---|
| Validación A | 3-1-2006 | 2-1-2008 a 31-12-2010 | Que lo elegido haya pasado por una crisis |
| Apilado (`stack`) | 3-1-2011 | Nunca | Dar a los modelos que corrigen a otro un pronóstico que corregir |
| Validación B | 2-1-2014 | 2-1-2015 a 31-12-2018 | Elegir variables, ajustes y modelos |
| Prueba 1 | 2-1-2019 | 2-1-2019 a 15-1-2025 | Contrastes principales |
| Prueba 2 | El mismo recorrido | 16-1-2025 a 23-12-2026 | Modelos preentrenados, en fechas que no habían leído |

Cada validación empieza a predecir antes de puntuar, porque las correcciones de un método necesitan pronósticos propios ya resueltos.

## Lo que queda en el disco

```text
runs/
  20261228T101500Z-9f3a1c2e/   una ejecución: un experimento, un tramo y una semilla
    run.json                   configuración, huellas, fechas, máquina, duración y cada ajuste
    forecasts.parquet          sesión, activo, horizonte y lo que dijo el modelo
    curves.parquet             curvas del entrenamiento
    model/                     el último ajuste
  .partial/                    bloques ya predichos de una ejecución sin terminar
```

- **Un corte no pierde el trabajo.** Al repetir la orden se leen los bloques que haya y se sigue por el siguiente. Los números son los mismos que sin el corte.
- **Una ejecución aparece entera o no aparece.** Se escribe aparte, se sincroniza con el disco y se renombra. Las que fallan también se guardan, con su error.
- **Repetir no cuesta nada.** Si ya hay una ejecución con los mismos ajustes, fechas y semilla que leyó las mismas tablas, `quantlab run` la devuelve. El nombre y la hipótesis no cuentan; los valores por defecto del modelo, sí.
- **Si el código ha cambiado, se avisa.** La orden enseña la ejecución guardada y dice que se hizo con otro código. `--again` la repite.

Las descargas siguen la misma idea: cada archivo se guarda con el nombre de su huella en `data/raw/objects/` y cada fuente lo enlaza. Dos fuentes que comparten un archivo lo tienen una sola vez.

## El mercado inventado

`synthetic.invent` da las mismas tablas que los datos reales, con una varianza conocida y con las trampas en las que se suele caer. Solo falta `symbol_bar`, que guarda los precios como los publica cada fuente, antes de saber de qué empresa son. Sirve para la demostración, para las pruebas y para la integración continua, que no puede usar datos reales por su licencia y por su tamaño.

| Trampa | Qué pasa si se cae en ella |
|---|---|
| Una división de acciones | Un precio que se divide entre cuatro parece una caída del 75 % |
| Un dividendo | El precio baja sin que nadie haya perdido dinero |
| Un dividendo la víspera de una división | Si esos días falta el precio, se suma lo que cobró una acción antigua al precio de una nueva |
| Una empresa que deja de cotizar | Si se borra, el pasado parece mejor de lo que fue |
| Un símbolo que pasa a otra empresa | Las cuentas de una se cuelgan de los precios de la otra |
| Una empresa con precios que entra tarde en el universo | Un modelo aprende de alguien que nadie sabía que iba a importar |
| Un dato macroeconómico corregido | Se usa una cifra que se publicó meses después |
| Avisos y cuentas presentados a las 17:45 | Se usan en un cierre que no los conocía |
| Una deuda que la empresa corrige al año siguiente | Se cambia el pasado con el informe de hoy |

Las pruebas están en `tests/test_synthetic.py` y `tests/test_contracts.py`.

## El núcleo en C++

Python no llega en un solo sitio: ajustar GARCH, un modelo en el que la varianza de cada día depende de la del anterior y que por eso no se puede calcular de una vez para todas las fechas. `native/garch.cpp` lo ajusta con BFGS, un método que sigue la pendiente de la verosimilitud, con la pendiente exacta. Se compila con pybind11 dentro del paquete, con los avisos como errores. El CI lo prueba con AddressSanitizer, que detecta accesos fuera de sitio, y con UBSan, que detecta operaciones sin definir. `tests/native/test_garch_and_arch.py` comprueba que en un punto da la misma verosimilitud que `arch`; no compara los ajustes de los dos. Que el ajuste acierta se prueba en `tests/native/test_garch.py`, con series inventadas de parámetros conocidos.
