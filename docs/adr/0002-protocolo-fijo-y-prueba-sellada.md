# 2. Las fechas se fijan antes de entrenar y la prueba está sellada

Fecha: 28 de diciembre de 2026. Estado: aceptada.

## El problema

Quien compara veinte modelos en el mismo periodo y publica el mejor no ha medido nada: con suficientes intentos, alguno acierta por azar. Pasa lo mismo si se eligen las fechas después de ver los resultados, si cada experimento lleva las suyas o si se mira la prueba «solo un momento» para decidir un ajuste. No hace falta mala intención. Una norma escrita no basta, porque se incumple sin darse cuenta.

## La decisión

**Un solo archivo tiene las fechas.** `configs/protocol.toml` dice qué versión de los datos se usa, qué tramos se predicen y cuáles se puntúan. Un experimento no puede llevar fechas: dice qué modelo y con qué variables, y la orden recibe el tramo. El protocolo se escribió antes de entrenar ningún modelo. Al leerlo se comprueba que los tramos van en orden, que ninguna validación llega al periodo sellado y que el modelo que convierte los textos en números dejó de aprender antes de lo que se puntúa.

**La prueba no se puede mirar sin querer.** El código que recorre las fechas se niega a predecir desde el 2 de enero de 2019 si no recibe un permiso. El permiso sale de un plan publicado (`results/plan.json`) con los métodos que van a competir, los contrastes que se harán y la huella de cada experimento. Abrirlo añade una línea a `results/openings.jsonl`, y así queda a la vista cuántas veces se ha mirado.

**Abierta la prueba, solo corre lo que estaba en el plan.** Si después cambian los ajustes de un experimento, el plan, el protocolo, los datos o las fechas, la ejecución se rechaza antes de escribir nada.

El estudio corto de la demostración tiene su propio tramo sellado, y las pruebas ensayan con él todos estos casos.

## Lo que se descartó

- **Validación cruzada normal.** Ajusta con días posteriores a los que evalúa. En una serie temporal eso es ver el futuro.
- **Que cada experimento lleve sus fechas.** Se cambian sin querer, y dos resultados dejan de ser comparables.
- **Guardar la prueba en otro sitio.** Los datos son públicos: esconder un archivo no impide mirarlos, y complica repetir el trabajo.
- **Fiarse de una revisión.** Se revisa igual, pero cuando alguien lo ve ya ha mirado.

## Lo que trae

- Los resultados de la prueba valen aunque salgan mal, porque nada se pudo elegir después de verlos.
- Cambiar una fecha o un ajuste obliga a repetir las ejecuciones afectadas.
- Si aparece un fallo de código con la prueba ya abierta, se corrige en un commit aparte y se abre otra vez. Quedan las dos líneas.
- No protege de quien quiera hacer trampas: puede cambiar el código. Protege de las equivocaciones y deja huella de lo demás.
- Quien diseñó el protocolo ya sabía lo que pasó en los mercados entre 2019 y 2026. Ningún umbral se fijó con esas fechas, pero no se puede desaprender, y los informes tendrán que decirlo.

La orden que publica y abre el plan todavía no existe. Hoy el código comprueba el permiso, y las pruebas lo escriben a mano.
