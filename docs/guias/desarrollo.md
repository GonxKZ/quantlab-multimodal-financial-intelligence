# Desarrollo

## Preparar el entorno

Hace falta lo mismo que para la demostración (Linux x86-64, un compilador de C++20 y [uv](https://docs.astral.sh/uv/)) y, para las comprobaciones de seguridad, Docker.

```sh
make setup    # todas las bibliotecas, sin tarjeta gráfica
make check    # formato, lint, tipos y pruebas: lo que tiene que pasar antes de cada commit
```

Las bibliotecas están repartidas en grupos opcionales. `cpu` y `gpu` se excluyen; `text`, `foundation` y `serve` se suman a cualquiera de los dos. La demostración solo pide `cpu`. `make check` necesita los cuatro (`cpu`, `text`, `foundation` y `serve`), porque Pyright tiene que ver todas las bibliotecas.

## Las órdenes de `make`

El CI ejecuta estas mismas órdenes. Si una falla allí, se repite aquí tal cual.

| Orden | Qué comprueba |
|---|---|
| `make lint` | Formato y reglas de Ruff |
| `make types` | Pyright en modo estricto |
| `make test` | Todo lo que no necesita red ni tarjeta gráfica |
| `make network` | Lo que descarga algo pequeño |
| `make native` | El núcleo en C++, con AddressSanitizer y UBSan |
| `make package` | Construye el paquete y lo prueba en un entorno vacío, fuera del repositorio |
| `make image` y `make image-check` | Construye la imagen y la arranca sin privilegios, sin red, con el disco de solo lectura y 2 GB |
| `make security` | Secretos, código, dependencias, licencias y workflows |

Las pruebas marcadas con `gpu` no corren en el CI. Hacen falta una tarjeta de NVIDIA y el grupo `gpu`:

```sh
uv sync --frozen --extra gpu
uv run --no-sync pytest -m gpu
```

`make test` reparte las pruebas en cuatro procesos. Si la máquina está ocupada, pide menos: `make test WORKERS=2`.

## Variables de entorno

Ninguna ruta está escrita en el código.

| Variable | Valor por defecto | Para qué |
|---|---|---|
| `QUANTLAB_CONFIGS` | `configs` | Protocolo, experimentos, búsquedas, métodos y estudios |
| `QUANTLAB_DATA` | `data` | Lo descargado y las tablas |
| `QUANTLAB_RUNS` | `runs` | Las ejecuciones |
| `QUANTLAB_RESULTS` | `results` | Lo que se publica: tablas, plan y aperturas de la prueba |
| `QUANTLAB_REGISTRY` | `registry` | Modelos registrados; todavía no lo usa nadie |
| `QUANTLAB_WEIGHTS` | `weights` | Pesos preentrenados |
| `QUANTLAB_DEVICE` | `cpu` | `cpu` o `cuda` |
| `QUANTLAB_THREADS` | `1` | Hilos de cada ajuste |

`QUANTLAB_HOST`, `QUANTLAB_PORT`, `QUANTLAB_API_KEY` y `QUANTLAB_SEC_CONTACT` también se leen, pero lo que las usará (la API y la descarga directa de la SEC) aún no existe.

## Pruebas

- Las de contrato (`tests/test_contracts.py`) descubren los componentes y los atacan. Se explican en [Añadir un componente](nuevo-componente.md).
- `tests/test_traps.py` comprueba que las de contrato cazan a los componentes tramposos de `tests/traps/`.
- `tests/test_boundaries.py` lee quién importa a quién.
- Casi todas trabajan con el mercado inventado. Una prueba no descarga nada, salvo que lleve la marca `network`.
- Escribe primero la prueba que falla y mírala fallar.

## Integración continua

| Workflow | Cuándo | Qué hace |
|---|---|---|
| `ci.yml` | Cada PR y `main` | Formato, tipos, pruebas, núcleo nativo y paquete. Llama a los dos siguientes |
| `security.yml` | Dentro de `ci.yml`, y cada lunes | gitleaks, Bandit, Semgrep, pip-audit, Trivy, licencias, imagen, `actionlint` y `zizmor` |
| `integration.yml` | Dentro de `ci.yml` | Ejecuta las órdenes del README en un clon limpio, los guiones de `scripts/integration/` y las pruebas con red |
| `release.yml` | Una etiqueta `v*` | Construye, firma la procedencia y publica |

El job `required` depende de todos los demás, y es el único que exige la rama principal. Si añades un job a `ci.yml`, ponlo en su lista: una prueba falla si se te olvida.

Las órdenes del README son los bloques marcados como `bash`. `scripts/ci/readme.py` los saca del propio archivo y los ejecuta en orden. Un bloque que no deba ejecutarse se marca como `sh` o `text`.

## Dependencias

- Para añadir una: ponla en `pyproject.toml`, ejecuta `uv lock` y mira su licencia. `uv` no acepta versiones publicadas hace menos de una semana.
- **Licencias.** `.github/accepted-licences.toml` lista las que pueden viajar con el proyecto. Si aparece una que no está, el CI falla hasta que alguien la lea y la añada.
- **Avisos de seguridad.** Un aviso conocido hace fallar el CI. Si no hay una versión corregida y el fallo no se puede alcanzar desde aquí, se escribe una excepción en `.github/security-exceptions.toml` con el motivo y una fecha de caducidad. El CI vuelve a fallar al día siguiente de esa fecha, y también cuando la excepción ya no tapa nada.
- `pip-audit` se salta PyTorch cuando su versión acaba en `+cpu`. `scripts/ci/audit.py` quita ese sufijo antes de preguntar y falla si algún paquete se queda sin mirar.

Dependabot abre cada semana un PR con las versiones nuevas de las bibliotecas, de las acciones y de las imágenes.

## Publicar una versión

1. En `CHANGELOG.md`, cambia `Unreleased` por la versión y la fecha: `## 0.1.0 - 2027-01-15`. La versión tiene que ser la de `pyproject.toml`.
2. Fusiona ese cambio y espera a que `required` esté en verde en `main`.
3. Sube la etiqueta: `git tag v0.1.0 && git push origin v0.1.0`.

El workflow no publica si la etiqueta, el paquete y el registro de cambios no coinciden, ni si `required` no pasó en ese commit.

Para ensayarlo sin publicar nada, pon la etiqueta `rehearse release` en un PR, o lánzalo a mano desde la página de Actions. Construye el paquete, lo firma, comprueba la firma y se detiene antes de publicar.
