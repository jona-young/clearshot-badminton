"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  checkMatch,
  type FlownRally,
  formatClock,
  peakHeight,
  shotIndexAt,
  speedKmh,
  withFlights,
} from "@/lib/replay";
import type { Match } from "@/types/match";

import type { Clock } from "./clock";
import { ReplayCanvas, type ViewPreset } from "./ReplayCanvas";

const RATES = [0.25, 0.5, 1, 2];
const PRESETS: { id: ViewPreset; label: string }[] = [
  { id: "broadcast", label: "Behind" },
  { id: "side", label: "Side" },
  { id: "top", label: "Top" },
  { id: "phone", label: "Phone" },
];
const DEFAULT_SRC = "/examples/simulated.match.json";

function useMatch(): { match: Match | null; error: string | null; load: (f: File) => void } {
  const [match, setMatch] = useState<Match | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const src = new URLSearchParams(window.location.search).get("src") ?? DEFAULT_SRC;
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
  }, []);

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

export default function ReplayViewer() {
  const { match, error, load } = useMatch();
  if (error) {
    return <Centered>Could not load match: {error}</Centered>;
  }
  if (!match) return <Centered>Loading match…</Centered>;
  if (match.rallies.length === 0) return <Centered>This match has no rallies.</Centered>;
  return <Player key={match.match_id} match={match} onOpen={load} />;
}

function Centered({ children }: { children: React.ReactNode }) {
  return <div className="flex flex-1 items-center justify-center p-8 text-zinc-400">{children}</div>;
}

function Player({ match, onOpen }: { match: Match; onOpen: (f: File) => void }) {
  const [rallyIdx, setRallyIdx] = useState(0);
  const [preset, setPreset] = useState<ViewPreset>("broadcast");
  // the replay draws only shots with a fitted flight
  const rally = useMemo(() => withFlights(match.rallies[rallyIdx]), [match, rallyIdx]);
  const clockRef = useRef<Clock>({
    t: rally.start_s,
    playing: false,
    rate: 1,
    start: rally.start_s,
    end: rally.end_s,
  });

  // UI mirror of the clock, refreshed once per animation frame.
  const [ui, setUi] = useState({ t: rally.start_s, playing: false, rate: 1, shot: 0 });
  useEffect(() => {
    const clock = clockRef.current;
    let id = 0;
    const tick = () => {
      const shot = shotIndexAt(rally, clock.t);
      setUi((u) =>
        u.t === clock.t && u.playing === clock.playing && u.rate === clock.rate && u.shot === shot
          ? u
          : { t: clock.t, playing: clock.playing, rate: clock.rate, shot },
      );
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [rally]);

  const selectRally = useCallback(
    (i: number) => {
      const r = match.rallies[Math.max(0, Math.min(match.rallies.length - 1, i))];
      setRallyIdx(match.rallies.indexOf(r));
      Object.assign(clockRef.current, { t: r.start_s, start: r.start_s, end: r.end_s, playing: false });
    },
    [match],
  );
  const seek = useCallback(
    (t: number) => {
      const clock = clockRef.current;
      clock.t = Math.max(clock.start, Math.min(clock.end, t));
    },
    [],
  );
  const togglePlay = useCallback(() => {
    const clock = clockRef.current;
    if (clock.t >= clock.end) clock.t = clock.start;
    clock.playing = !clock.playing;
  }, []);
  const jumpShot = useCallback(
    (d: number) => {
      const now = shotIndexAt(rally, clockRef.current.t);
      const i = Math.max(0, Math.min(rally.shots.length - 1, now + d));
      seek(rally.shots[i].hit_s);
    },
    [rally, seek],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowRight") jumpShot(1);
      else if (e.key === "ArrowLeft") jumpShot(-1);
      else if (e.key === "ArrowDown") selectRally(rallyIdx + 1);
      else if (e.key === "ArrowUp") selectRally(rallyIdx - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay, jumpShot, selectRally, rallyIdx]);

  const shot = rally.shots[ui.shot];
  const players = useMemo(() => new Map(match.players.map((p) => [p.id, p])), [match]);

  return (
    <div className="flex h-dvh w-full flex-col bg-[#0d1117] text-zinc-100 md:flex-row">
      <div className="relative min-h-[55vh] flex-1">
        <ReplayCanvas match={match} rally={rally} shot={shot} clock={clockRef} preset={preset} />
        <div className="absolute left-3 top-3 flex gap-1">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              onClick={() => setPreset(p.id)}
              className={`rounded px-2 py-1 text-xs ${preset === p.id ? "bg-white text-black" : "bg-black/60 text-zinc-200 hover:bg-black/80"}`}
            >
              {p.label}
            </button>
          ))}
        </div>
        <Transport
          ui={ui}
          rally={rally}
          onToggle={togglePlay}
          onSeek={seek}
          onRate={(r) => (clockRef.current.rate = r)}
          onShot={jumpShot}
        />
      </div>

      <aside className="flex w-full flex-col gap-4 overflow-y-auto border-t border-white/10 p-4 text-sm md:w-80 md:border-l md:border-t-0">
        <header className="flex items-start justify-between gap-2">
          <div>
            <h1 className="font-semibold">{match.match_id}</h1>
            <p className="text-xs text-zinc-400">
              {match.format} · {match.rallies.length} rallies
            </p>
          </div>
          <label className="cursor-pointer rounded bg-white/10 px-2 py-1 text-xs hover:bg-white/20">
            Open…
            <input
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e) => e.target.files?.[0] && onOpen(e.target.files[0])}
            />
          </label>
        </header>

        {shot && (
          <section>
            <h2 className="mb-1 text-xs uppercase tracking-wide text-zinc-500">Shot {ui.shot + 1} of {rally.shots.length}</h2>
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
              <dt className="text-zinc-400">Hitter</dt>
              <dd>
                {shot.hitter_id}
                {players.get(shot.hitter_id)?.team ? ` (team ${players.get(shot.hitter_id)?.team})` : ""}
              </dd>
              <dt className="text-zinc-400">Speed off racket</dt>
              <dd className="font-mono">{speedKmh(shot).toFixed(0)} km/h</dd>
              <dt className="text-zinc-400">Peak height</dt>
              <dd className="font-mono">{peakHeight(shot).toFixed(2)} m</dd>
              <dt className="text-zinc-400">Flight time</dt>
              <dd className="font-mono">{(shot.end_s - shot.hit_s).toFixed(2)} s</dd>
              {shot.landing && (
                <>
                  <dt className="text-zinc-400">Landing</dt>
                  <dd className={shot.landing.in_bounds ? "text-green-400" : "text-red-400"}>
                    {shot.landing.in_bounds ? "In" : "Out"} ({shot.landing.p_m.map((v) => v.toFixed(2)).join(", ")} m)
                  </dd>
                </>
              )}
            </dl>
          </section>
        )}

        <section>
          <h2 className="mb-1 text-xs uppercase tracking-wide text-zinc-500">Shots</h2>
          <ol className="flex flex-col">
            {rally.shots.map((s, i) => (
              <li key={s.id}>
                <button
                  onClick={() => seek(s.hit_s)}
                  className={`flex w-full justify-between rounded px-2 py-0.5 text-left ${i === ui.shot ? "bg-white/15" : "hover:bg-white/5"}`}
                >
                  <span>
                    {i + 1}. {s.hitter_id}
                  </span>
                  <span className="font-mono text-zinc-400">
                    {speedKmh(s).toFixed(0)} km/h · {peakHeight(s).toFixed(1)} m
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </section>

        <section>
          <h2 className="mb-1 text-xs uppercase tracking-wide text-zinc-500">Rallies</h2>
          <ol className="flex flex-col">
            {match.rallies.map((r, i) => (
              <li key={r.id}>
                <button
                  onClick={() => selectRally(i)}
                  className={`flex w-full justify-between rounded px-2 py-0.5 text-left ${i === rallyIdx ? "bg-white/15" : "hover:bg-white/5"}`}
                >
                  <span>Rally {i + 1}</span>
                  <span className="text-zinc-400">
                    {r.shots.length} shots{r.winner_team ? ` · ${r.winner_team} won` : ""}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </section>

        <p className="mt-auto text-xs text-zinc-500">
          Space play/pause · ←/→ shot · ↑/↓ rally · drag to orbit, scroll to zoom
        </p>
      </aside>
    </div>
  );
}

function Transport({
  ui,
  rally,
  onToggle,
  onSeek,
  onRate,
  onShot,
}: {
  ui: { t: number; playing: boolean; rate: number };
  rally: FlownRally;
  onToggle: () => void;
  onSeek: (t: number) => void;
  onRate: (r: number) => void;
  onShot: (d: number) => void;
}) {
  return (
    <div className="absolute inset-x-3 bottom-3 flex items-center gap-2 rounded-lg bg-black/70 px-3 py-2 text-xs">
      <button onClick={() => onShot(-1)} className="px-1 hover:text-white" aria-label="Previous shot">
        ⏮
      </button>
      <button onClick={onToggle} className="w-12 rounded bg-white/15 py-1 hover:bg-white/25">
        {ui.playing ? "Pause" : "Play"}
      </button>
      <button onClick={() => onShot(1)} className="px-1 hover:text-white" aria-label="Next shot">
        ⏭
      </button>
      <input
        type="range"
        min={rally.start_s}
        max={rally.end_s}
        step={0.001}
        value={ui.t}
        onChange={(e) => onSeek(Number(e.target.value))}
        className="flex-1 accent-white"
        aria-label="Rally time"
      />
      <span className="w-28 text-right font-mono tabular-nums">
        {formatClock(ui.t - rally.start_s)} / {formatClock(rally.end_s - rally.start_s)}
      </span>
      <select
        value={ui.rate}
        onChange={(e) => onRate(Number(e.target.value))}
        className="rounded bg-white/10 px-1 py-0.5"
        aria-label="Playback speed"
      >
        {RATES.map((r) => (
          <option key={r} value={r} className="bg-black">
            {r}×
          </option>
        ))}
      </select>
    </div>
  );
}
