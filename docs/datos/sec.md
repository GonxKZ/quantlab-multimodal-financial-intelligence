# Avisos y cuentas de la SEC

Las empresas que cotizan en Estados Unidos mandan a la SEC sus cuentas (el 10-K cada año y el 10-Q cada trimestre) y un aviso, el 8-K, cuando les pasa algo importante. Tres módulos de `quantlab.sources` leen todo eso:

| Módulo | Qué da | Tabla | De dónde sale | Licencia |
|---|---|---|---|---|
| `ziplime_8k` | Hora, partidas y empresas de 1.795.996 avisos, de agosto de 2004 a diciembre de 2026 | `filing_event` | [ZipLime](https://huggingface.co/datasets/ZipLime/sec-8k-events) | Apache 2.0 |
| `kl3m_text` | Un texto por aviso, de 2011 al 16 de septiembre de 2026 | `document` | [KL3M](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-8-k) | CC BY 4.0 para la colección. Cada texto es de la empresa que lo escribió, así que no se publica ninguno |
| `sec_facts` | Trece importes de cada 10-K y 10-Q, desde 2009 | `fundamental_fact` | [Los archivos trimestrales de la SEC](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets), en sus copias de Internet Archive | Dominio público |

## Desde cuándo se sabe cada dato

La SEC escribe la hora de Nueva York sin decirlo. Las tablas la guardan en UTC, y el cambio de hora lo resuelve la base de zonas horarias.

| Caso | `available_at` | ¿Estimada? |
|---|---|---|
| Cuentas con fecha posterior al día en que se aceptaron | 09:30 de Nueva York de esa fecha | Sí |
| Las demás cuentas | La hora de aceptación más un minuto | No |
| Aviso con su hora | La que da ZipLime: la de aceptación o, si llegó tarde, las 09:30 del siguiente día hábil | Solo en el segundo caso |
| Aviso sin hora, o que no está en el índice | La apertura de la sesión siguiente a su fecha | Sí |

La fecha manda sobre la hora porque «después de las 17:30, al día siguiente» tiene miles de excepciones. Un informe corregido es otra fila, con su propia hora: el primero no se toca.

De los 1.795.996 avisos, 48 tienen una hora de fuera de 06:00 a 22:30 en Nueva York (el 0,003 %). Treinta y nueve de ellos llevan una medianoche puesta de relleno y esperan a la sesión siguiente. Si un archivo trae más de uno por mil fuera de esa franja, se rechaza: su hora sería de otra zona.

## Qué se guarda

- **Avisos.** Una fila por aviso, partida y empresa. Un grupo presenta a veces un solo aviso por varias de sus empresas, y les llega a todas.
- **Textos.** La nota de prensa del aviso y, si no la hay, el formulario sin portada ni firmas. Solo entran las 967 empresas de `configs/text/companies.csv`, que son todas las que han tenido el símbolo de una del universo. La colección ocupa 24 GB: cada archivo se baja, se comprueba su huella, se reduce a esas empresas y se borra.
- **Cuentas.** Los importes en dólares de la empresa entera, sin segmentos ni filiales, de periodos de un año como mucho. Las fechas vienen redondeadas a fin de mes. Un importe de un mes que aún no había llegado es un error de la empresa y no entra.

La SEC marca con `prevrpt` los informes que se corrigieron **después**. Nadie lo sabía ese día, así que no se lee, y una prueba comprueba que no aparece en ninguna tabla.

## Cómo se bajan

```python
from pathlib import Path

from quantlab.download import fetch_source
from quantlab.sources.ziplime_8k import SPEC

folder = fetch_source("ziplime_8k", SPEC, Path("data"))
for table, rows in SPEC.normalize(folder):
    print(table, len(rows))
```

Ninguna petición dice quién la hace. La SEC responde 403 a quien no deja un contacto, y por eso las cuentas salen de Internet Archive. `sec_facts.direct` pide un trimestre a la propia SEC si existe la variable `QUANTLAB_SEC_CONTACT`; sin ella, se detiene con un mensaje. **Esa descarga está sin probar contra la SEC**: solo se ha ejecutado con respuestas inventadas.
