# 1. Un componente se encuentra por el nombre de su módulo

Fecha: 28 de diciembre de 2026. Estado: aceptada.

## El problema

QuantLab va a tener decenas de modelos, variables, fuentes y órdenes, escritos por varios equipos a la vez. Un experimento los nombra en un archivo de texto y el programa tiene que encontrarlos. Lo habitual es una lista central: un diccionario que relaciona cada nombre con su clase. Esa lista la tocan todos, y cada equipo choca con los demás en la misma línea. Además, un modelo que alguien olvida inscribir existe, pero ninguna prueba lo ejecuta.

## La decisión

Un componente es un módulo que define `SPEC`, y su nombre es su ruta: `quantlab/models/trees/xgboost.py` es `trees.xgboost`. `quantlab.discovery` recorre las carpetas con `pkgutil`, que lista los módulos sin importarlos, y al cargar uno comprueba que su `SPEC` es del tipo que promete su carpeta. Los módulos que empiezan por `_` son auxiliares.

Las pruebas de contrato usan la misma búsqueda. Basta con que exista el archivo para que lo pongan a prueba.

Los archivos de configuración siguen la regla: `trees.xgboost` es también `configs/experiments/trees/xgboost.toml`, y el archivo tiene que decir su propio nombre.

## Lo que se descartó

- **Un diccionario o una fábrica.** Obliga a tocar un archivo común cada vez, y se puede olvidar.
- **Un decorador que inscribe la clase.** Solo funciona si alguien importa antes el módulo, y para eso hace falta otra lista. Importarlos todos carga PyTorch y otras bibliotecas pesadas solo para escribir la ayuda.
- **Los puntos de entrada de Python** (`entry_points`). Sirven para añadir piezas desde otro paquete. Aquí todas viven en este, y habría que reinstalarlo cada vez que se añade una.

## Lo que trae

- Añadir un componente no toca ningún archivo común, y dos equipos no chocan.
- Un componente no puede quedarse sin probar.
- Cambiar de sitio un módulo cambia su nombre. Hay que cambiar también los experimentos que lo usan, y las ejecuciones guardadas conservan el nombre antiguo.
- Un error al importar un módulo aparece al usarlo, no al arrancar. Las pruebas de contrato los importan todos, así que el CI lo ve.
- La línea de órdenes sí importa todos los módulos de `commands/`, porque necesita su ayuda. Por eso una orden importa lo pesado dentro de `run`.
