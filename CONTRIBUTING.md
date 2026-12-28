# Cómo contribuir

Los fallos y las propuestas van en los [issues](https://github.com/GonxKZ/quantlab-multimodal-financial-intelligence/issues). Si es un problema de seguridad, no abras un issue: sigue lo que dice [SECURITY.md](SECURITY.md).

## Antes de enviar un cambio

1. Prepara el entorno como cuenta [la guía de desarrollo](docs/guias/desarrollo.md).
2. Crea una rama con un nombre que diga qué hace: `feat/swing-feature`, `fix/half-session`.
3. Escribe primero la prueba que falla. Si añades un componente, [esta guía](docs/guias/nuevo-componente.md) dice cuáles se ejecutan solas.
4. Pasa `make check`.
5. Abre el PR. Se fusiona cuando el job `required` está en verde y otra persona lo ha revisado.

## Qué se espera de un cambio

- **Una cosa por PR.** Un arreglo y una reorganización van por separado.
- **Los commits siguen [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)** y cuentan el cambio con sus palabras: `fix(walkforward): refit when the last block is shorter`.
- **El código, los commits y los PR se escriben en inglés; la documentación, en español.**
- **Una cifra lleva detrás la orden que la produce.** No se aceptan números sin la ejecución de la que salen.
- **Un resultado malo se publica igual.** Si un modelo no mejora al sencillo, eso es lo que se escribe.
- **Ni datos ni pesos.** Muchos no se pueden redistribuir. En el repositorio van la dirección, la huella y la licencia.

Al enviar un cambio aceptas que se publique con la licencia [MIT](LICENSE) del proyecto.
