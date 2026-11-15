// Copy shared/examples/*.json into public/examples/ so the viewer can fetch them.
// shared/ stays the single source of truth; public/examples/ is gitignored.
import { copyFileSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(web, "..", "shared", "examples");
const dst = join(web, "public", "examples");
mkdirSync(dst, { recursive: true });
for (const f of readdirSync(src).filter((f) => f.endsWith(".json"))) {
  copyFileSync(join(src, f), join(dst, f));
}
