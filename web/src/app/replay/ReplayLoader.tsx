"use client";

import dynamic from "next/dynamic";

// WebGL only exists in the browser: load the viewer client-side, never prerender it.
const ReplayViewer = dynamic(() => import("@/components/replay/ReplayViewer"), {
  ssr: false,
  loading: () => (
    <div className="flex flex-1 items-center justify-center text-zinc-400">Loading viewer…</div>
  ),
});

export default function ReplayLoader() {
  return <ReplayViewer />;
}
