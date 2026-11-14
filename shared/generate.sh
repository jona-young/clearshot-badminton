#!/usr/bin/env bash
# Regenerate Python and TypeScript types from shared/match.schema.json.
# Run after every schema change and commit the generated files with it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCHEMA="$ROOT/shared/match.schema.json"

uv run --project "$ROOT/pipeline" datamodel-codegen \
  --input "$SCHEMA" \
  --input-file-type jsonschema \
  --output "$ROOT/pipeline/src/clearshot/schema/match.py" \
  --output-model-type pydantic_v2.BaseModel \
  --target-python-version 3.11 \
  --use-standard-collections \
  --use-union-operator \
  --use-schema-description \
  --use-field-description \
  --field-constraints \
  --use-annotated \
  --use-type-alias \
  --formatters builtin \
  --disable-timestamp \
  --custom-file-header "# GENERATED from shared/match.schema.json by shared/generate.sh. Do not edit."

pnpm --dir "$ROOT/web" exec json2ts \
  --input "$SCHEMA" \
  --output "$ROOT/web/src/types/match.ts" \
  --cwd "$ROOT/shared" \
  --bannerComment "/* GENERATED from shared/match.schema.json by shared/generate.sh. Do not edit. */" \
  --additionalProperties false

echo "Generated pipeline/src/clearshot/schema/match.py and web/src/types/match.ts"
