import type { Metadata } from "next";

import ReplayLoader from "./ReplayLoader";

export const metadata: Metadata = {
  title: "Replay · Clearshot",
  description: "3D rally replay from match JSON",
};

// Loads /examples/simulated.match.json by default; ?src=<url> loads another match JSON,
// and "Open…" loads a local file.
export default function ReplayPage() {
  return (
    <main className="flex min-h-dvh flex-1 flex-col bg-[#0d1117]">
      <ReplayLoader />
    </main>
  );
}
