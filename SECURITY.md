# Seguridad

## Avisar de un problema

Usa el [aviso privado de vulnerabilidades de GitHub](https://github.com/GonxKZ/quantlab-multimodal-financial-intelligence/security/advisories/new). Solo lo ve quien mantiene el proyecto. Cuenta qué hiciste, qué pasó y con qué versión o commit. No abras un issue público hasta que haya arreglo.

Se corrige la última versión publicada y la rama `main`.

## Qué entra de fuera

| Qué entra | Qué podría hacer alguien con mala intención | Qué lo para | Prueba |
|---|---|---|---|
| Archivos descargados | Cambiar el archivo en el servidor o por el camino | Se compara su huella SHA-256 con la de la ficha y, si no coincide, no queda nada en el disco | `test_another_digest_is_refused_and_nothing_stays` |
| Direcciones de una ficha | Llevar la descarga a una página sin cifrar, también con una redirección | Solo se acepta `https`, en cada salto | `test_an_address_without_https_is_refused`, `test_a_redirection_cannot_leave_https` |
| Nombres de archivo de una ficha | Escribir fuera de su carpeta con `../`, o tomar el nombre del manifiesto para cambiar lo guardado | Se rechaza el nombre, también si da un rodeo como `./manifest.json` | `test_a_name_that_leaves_its_folder_or_is_ours_is_refused` |
| Archivos descargados | Llenar el disco | La descarga se detiene si va a quedar menos de 1 GiB libre | `test_a_disk_that_fills_up_stops_the_download` |
| Una fuente que corrige sus archivos | Devolver una página de error en lugar del archivo | Se rechaza una página web donde se esperaba un archivo | `test_a_page_that_says_sorry_is_not_a_correction` |
| Nombres escritos en una orden | Leer un archivo de fuera de `configs/` con `../x` | Un nombre solo lleva letras pequeñas, números, guiones y puntos | `test_a_name_never_leaves_its_folder` |
| Archivos de configuración | Colar un ajuste que nadie espera | Un campo desconocido es un error | `test_an_unknown_field_is_an_error` |
| Ejecuciones guardadas | Cambiar un pronóstico o añadir un archivo junto al modelo | Cada archivo se compara con la huella anotada, y uno que la ejecución no escribió no se carga | `test_a_file_that_somebody_changed_is_not_read`, `test_a_file_that_the_run_did_not_write_is_not_loaded_with_the_model` |
| Modelos guardados | Llevar código que se ejecuta al leerlos | No se usa `pickle`: solo `safetensors`, `.npz` sin objetos y JSON | Bandit y las reglas de seguridad de Ruff, en cada PR |
| Bibliotecas | Traer un fallo conocido | pip-audit y Trivy, en cada PR y cada lunes. Las excepciones llevan motivo y fecha de caducidad | `tests/ci/test_audit.py`, `tests/ci/test_exceptions.py` |
| Acciones de GitHub e imágenes | Cambiar lo que hay detrás de una etiqueta | Las acciones van fijadas por su SHA y las imágenes por su huella | `test_every_action_is_pinned_by_its_whole_digest` |
| Un PR de otra persona | Usar los permisos del CI | Los workflows solo pueden leer, y no reciben ningún secreto | `test_a_workflow_may_only_read_unless_a_job_says_more` |

## Lo que esto no cubre

- La huella dice que el archivo es el que se esperaba, no que sus datos sean ciertos.
- Las huellas de una ejecución están en su propia carpeta. Descubren un archivo cambiado, no a quien pueda reescribir la carpeta entera.
- Una excepción de seguridad puede estar equivocada. Por eso caduca.
- La API todavía no existe. Cuando exista, traerá sus propias filas a esta tabla.
