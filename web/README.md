# web

Next.js (App Router) + TypeScript + React Three Fiber. Deployed on Vercel.

```bash
pnpm install
pnpm dev          # http://localhost:3000
pnpm typecheck
pnpm lint
pnpm gen:types    # regenerate src/types/match.ts (and the Python models) from shared/match.schema.json
```

`src/types/match.ts` is generated; never edit it by hand. Env vars: copy the `NEXT_PUBLIC_*` and server keys from the root `.env.example` into `web/.env.local`.

On Vercel, set Root Directory to `web/`.
