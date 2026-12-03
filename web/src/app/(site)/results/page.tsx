import type { Metadata } from "next";

import ResultsLoader from "./ResultsLoader";

export const metadata: Metadata = {
  title: "Results · Clearshot",
  description: "Match stats from match JSON, each number linked to its video moments",
};

// Loads /examples/simulated.match.json by default; ?src=<url> loads another match JSON,
// ?you=<player id> picks the uploader, ?video=<url> or "Open video…" loads the match video.
export default function ResultsPage() {
  return <ResultsLoader />;
}
