"use client";

import { useCallback, useEffect, useState } from "react";

import type { Match } from "@/types/match";

import { checkMatch } from "./replay";

/**
 * Loads a match JSON from ?src=<url> (else `defaultSrc`); `load` swaps in a local file.
 */
export function useMatch(defaultSrc: string): {
  match: Match | null;
  error: string | null;
  load: (f: File) => void;
} {
  const [match, setMatch] = useState<Match | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const src = new URLSearchParams(window.location.search).get("src") ?? defaultSrc;
    let cancelled = false;
    fetch(src)
      .then((r) => {
        if (!r.ok) throw new Error(`${src}: HTTP ${r.status}`);
        return r.json();
      })
      .then((d) => !cancelled && setMatch(checkMatch(d)))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [defaultSrc]);

  const load = useCallback((file: File) => {
    file
      .text()
      .then((txt) => {
        setMatch(checkMatch(JSON.parse(txt)));
        setError(null);
      })
      .catch((e: Error) => setError(`${file.name}: ${e.message}`));
  }, []);

  return { match, error, load };
}
