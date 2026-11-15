import Link from "next/link";

import type { Match } from "@/types/match";

const formats: Match["format"][] = ["singles", "doubles"];

export default function Home() {
  return (
    <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col gap-4 px-4 py-24">
      <h1 className="text-3xl font-semibold tracking-tight">Clearshot</h1>
      <p className="text-zinc-600 dark:text-zinc-400">
        Badminton match video to 3D rally replay ({formats.join(" and ")}).
      </p>
      <Link href="/replay" className="w-fit rounded bg-zinc-900 px-3 py-2 text-white dark:bg-white dark:text-black">
        Open the 3D replay (simulated match)
      </Link>
    </main>
  );
}
