# shared

`match.schema.json` (JSON Schema 2020-12) is the single source of truth for the match JSON that the pipeline writes and the web viewer reads. It is a **draft** (`schema_version` 0.1.0): break it freely until 1.0.0.

After editing the schema, regenerate both sides and commit everything together:

```bash
./shared/generate.sh
```

| Output | Generator |
| --- | --- |
| `pipeline/src/clearshot/schema/match.py` (Pydantic v2) | datamodel-code-generator |
| `web/src/types/match.ts` | json-schema-to-typescript |

`examples/minimal.match.json` is a hand-written valid file; `pipeline/tests/test_schema.py` validates it.

Schema conventions:
- Units are metres, seconds and m/s, with suffixes in names (`_m`, `_s`, `_px`, `_mps`).
- Court frame: origin at the net centre on the floor, x across, y along (+y = far side from the camera), z up.
- Write a `$ref` that has a description as `{"allOf": [{"$ref": ...}], "description": ...}`. A sibling next to a bare `$ref` makes json2ts emit duplicate aliases (`Vec31`, `Vec32`, …).
