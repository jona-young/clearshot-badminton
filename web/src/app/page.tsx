import type { Match } from "@/types/match";

// Placeholder until the 3D viewer lands (PLAN.md, session 4), which will load match JSON from R2.
const formats: Match["format"][] = ["singles", "doubles"];

export default function Home() {
  return (
    <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col gap-4 px-4 py-24">
      <h1 className="text-3xl font-semibold tracking-tight">Clearshot</h1>
      <p className="text-zinc-600 dark:text-zinc-400">
        Badminton match video to 3D rally replay ({formats.join(" and ")}).
      </p>
    </main>
  );
}
