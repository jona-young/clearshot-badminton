"use client";

import dynamic from "next/dynamic";

// Reads the URL and local files: render in the browser only, never prerender.
const ResultsView = dynamic(() => import("@/components/results/ResultsView"), {
  ssr: false,
  loading: () => (
    <div className="page-wrap py-20 text-muted-foreground">Loading results…</div>
  ),
});

export default function ResultsLoader() {
  return <ResultsView />;
}
