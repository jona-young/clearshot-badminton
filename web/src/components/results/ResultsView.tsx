"use client";

import { useMemo, useRef, useState } from "react";

import { HighlightLast, MarkerNote } from "@/components/site/Brand";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { COURT, formatClock } from "@/lib/replay";
import {
  DEEP_ZONE_M,
  type DepthStat,
  depthStat,
  distFromBaseline,
  groupBy,
  hitCorner,
  lostOnShot,
  NET_TOO_HIGH_M,
  netStat,
  type Role,
  ROLE_LABEL,
  roles,
  type ShotRef,
  shotsBy,
} from "@/lib/results";
import { useMatch } from "@/lib/useMatch";
import { cn } from "@/lib/utils";
import type { Match } from "@/types/match";

const DEFAULT_SRC = "/examples/simulated.match.json";
/** Seconds of video shown before the hit, so the hit is seen in context. */
const LEAD_S = 2;
/** Court and line colours from the landing page's court drawing (CourtPicture). */
const COURT_GREEN = "#1E5E47";
const VOLT = "#C8F03C";

export default function ResultsView() {
  const { match, error, load } = useMatch(DEFAULT_SRC);
  if (error) return <Centered>Could not load match: {error}</Centered>;
  if (!match) return <Centered>Loading match…</Centered>;
  return <Results key={match.match_id} match={match} onOpen={load} />;
}

function Centered({ children }: { children: React.ReactNode }) {
  return <div className="page-wrap py-20 text-muted-foreground">{children}</div>;
}

type Selection = { title: string; refs: ShotRef[] };

function Results({ match, onOpen }: { match: Match; onOpen: (f: File) => void }) {
  // the uploader: ?you=<player id>, else the first player in the file
  const [youId] = useState(() => {
    const q = new URLSearchParams(window.location.search).get("you");
    return match.players.some((p) => p.id === q) ? q! : match.players[0].id;
  });
  const roleOf = useMemo(() => roles(match.players, youId), [match, youId]);
  const byRole = useMemo(() => new Map([...roleOf].map(([id, r]) => [r, id])), [roleOf]);
  const [role, setRole] = useState<Role>("you");
  const playerId = byRole.get(role) ?? youId;

  const shots = useMemo(() => shotsBy(match, playerId), [match, playerId]);
  const clears = useMemo(() => depthStat(shots, "clear"), [shots]);
  const lifts = useMemo(() => depthStat(shots, "lift"), [shots]);
  const net = useMemo(() => netStat(shots), [shots]);
  const lost = useMemo(() => lostOnShot(match, playerId), [match, playerId]);

  const [videoUrl, setVideoUrl] = useState<string | null>(
    () => new URLSearchParams(window.location.search).get("video"),
  );
  const videoRef = useRef<HTMLVideoElement>(null);
  const [selection, setSelection] = useState<Selection | null>(null);

  const play = (r: ShotRef) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, r.shot.hit_s - LEAD_S);
    void v.play();
  };
  const pick = (title: string, refs: ShotRef[]) => {
    setSelection({ title, refs });
    if (refs[0]) play(refs[0]);
  };
  const who = ROLE_LABEL[role];
  const whose = role === "you" ? "your" : `${who}'s`;

  return (
    <>
      <div className="page-wrap flex flex-col gap-5 pt-10 pb-8 md:pt-14">
        <MarkerNote>match {match.match_id}, with receipts</MarkerNote>
        <h1 className="text-[44px] leading-[1.02] font-extrabold tracking-[-0.04em] md:text-[60px]">
          <HighlightLast text="Your match, broken down." />
        </h1>
        <p className="max-w-[560px] text-[19px] leading-normal text-muted-foreground">
          {who}: {shots.length} shots in {match.rallies.length} rallies. Click any number to watch those
          moments.
        </p>
        <div className="flex flex-wrap items-center gap-2.5">
          {(Object.keys(ROLE_LABEL) as Role[])
            .filter((r) => byRole.has(r))
            .map((r) => (
              <button
                key={r}
                onClick={() => {
                  setRole(r);
                  setSelection(null);
                }}
                className={buttonVariants({ variant: r === role ? "default" : "outline", size: "lg" })}
              >
                {ROLE_LABEL[r]}
                <span className="font-mono text-xs font-normal opacity-70">{byRole.get(r)}</span>
              </button>
            ))}
          <span className="mx-1 hidden h-8 w-px bg-border sm:block" />
          <FileButton label="Open match…" accept=".json,application/json" onFile={onOpen} />
          <FileButton label="Open video…" accept="video/*" onFile={(f) => setVideoUrl(URL.createObjectURL(f))} />
        </div>
      </div>

      <div className="page-wrap flex flex-col gap-8 pb-20 lg:flex-row lg:items-start">
        <section className="flex min-w-0 flex-col gap-6 lg:w-[56%]">
          <Card>
            <CardHeader>
              <CardTitle>Do {whose} clears and lifts land deep enough?</CardTitle>
              <CardDescription>
                Deep = lands in the last {DEEP_ZONE_M.toFixed(2)} m before the baseline (behind the doubles
                back service line).
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-wrap items-start gap-6">
              <div className="flex min-w-[240px] flex-1 flex-col gap-4">
                <DepthRow stat={clears} name="Clears" pick={pick} />
                <DepthRow stat={lifts} name="Lifts" pick={pick} />
              </div>
              <LandingMap stats={[clears, lifts]} onDot={(r) => pick("One landing", [r])} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Are {whose} net shots too high?</CardTitle>
              <CardDescription>
                Too high = crosses more than {Math.round(NET_TOO_HIGH_M * 100)} cm above the net tape.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <p className="text-[17px]">
                <Num refs={net.tooHigh} title="Net shots too high" pick={pick} /> of{" "}
                <Num refs={net.measured} title="Net shots with a height" pick={pick} /> net shots too high
                {net.medianAboveNet !== null && (
                  <>
                    ; the middle one crosses{" "}
                    <span className="font-mono font-bold">{Math.round(net.medianAboveNet * 100)} cm</span> above
                    the net
                  </>
                )}
                .
              </p>
              <NetGap refs={shots.filter((r) => r.shot.shot_type === "net_shot")} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Which shot and which corner lose the rally most often?</CardTitle>
              <CardDescription>
                Rallies {whose} team lost where {role === "you" ? "you" : who} hit the last shot. Corner = where
                the hit was, seen facing the net.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              <p className="text-[17px]">
                <Num refs={lost} title={`Rallies lost on ${whose} last shot`} pick={pick} /> rallies lost on{" "}
                {whose} last shot.
              </p>
              <div className="grid grid-cols-2 gap-6 text-[15px]">
                <Breakdown
                  head="By shot"
                  groups={groupBy(lost, (r) => r.shot.shot_type ?? "unsure")}
                  of={(k) => shots.filter((r) => (r.shot.shot_type ?? "unsure") === k).length}
                  pick={pick}
                />
                <Breakdown head="By corner" groups={groupBy(lost, (r) => hitCorner(r.shot))} pick={pick} />
              </div>
            </CardContent>
          </Card>
        </section>

        <aside className="flex min-w-0 flex-col gap-5 lg:sticky lg:top-28 lg:w-[44%]">
          <div className="relative pt-9">
            <p className="absolute top-0 right-2 rotate-[4deg] font-marker text-xl lowercase">
              {selection ? "that's the moment ↓" : "your video ↓"}
            </p>
            <div className="rounded-[22px] border-[3px] border-foreground bg-white p-2.5 shadow-[8px_8px_0_var(--foreground)]">
              {videoUrl ? (
                <video ref={videoRef} src={videoUrl} controls className="block w-full rounded-[14px] bg-black" />
              ) : (
                <div
                  className="flex aspect-video items-center justify-center rounded-[14px] px-6 text-center text-[15px] text-white/80"
                  style={{ background: COURT_GREEN }}
                >
                  Open the match video to watch moments.
                </div>
              )}
            </div>
          </div>
          {selection && (
            <div className="rounded-[16px] border-[3px] border-foreground bg-card p-4">
              <div className="mb-3 font-extrabold">
                {selection.title} <span className="font-mono font-normal text-muted-foreground">({selection.refs.length})</span>
              </div>
              <div className="flex flex-wrap gap-2">
                {selection.refs.map((r) => (
                  <button
                    key={r.shot.id}
                    onClick={() => play(r)}
                    className="rounded-[10px] border-2 border-foreground bg-background px-2.5 py-0.5 font-mono text-sm tabular-nums hover:bg-volt"
                    title={`${r.shot.shot_type ?? "?"} · rally ${r.rally.id} shot ${r.index + 1}`}
                  >
                    {formatClock(r.shot.hit_s).replace(/\.\d+$/, "")}
                  </button>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </>
  );
}

type Pick = (title: string, refs: ShotRef[]) => void;

/** A count that, when clicked, lists its video moments. Volt underline like the site's links. */
function Num({ refs, title, pick }: { refs: ShotRef[]; title: string; pick: Pick }) {
  return (
    <button
      onClick={() => pick(title, refs)}
      disabled={refs.length === 0}
      className="font-mono font-bold underline decoration-volt decoration-[3px] underline-offset-4 hover:bg-volt disabled:text-muted-foreground disabled:no-underline"
    >
      {refs.length}
    </button>
  );
}

/** Dashed note, like the site's draft notice, for numbers the data can't support yet. */
function DataNote({ children }: { children: React.ReactNode }) {
  return (
    <p className="rounded-[12px] border-2 border-dashed border-foreground bg-volt/30 px-3 py-1.5 text-[13px]">
      {children}
    </p>
  );
}

function Gap({ total, measured, what }: { total: number; measured: number; what: string }) {
  if (total === measured) return null;
  return (
    <DataNote>
      {total - measured} of {total} {what} have no flight, so they can&apos;t be measured.
    </DataNote>
  );
}

/** Net shots without a crossing height, split by why: no flight, or a flight that never crosses. */
function NetGap({ refs }: { refs: ShotRef[] }) {
  const missing = refs.filter((r) => r.shot.net_height_m === undefined);
  if (missing.length === 0) return null;
  const noFlight = missing.filter((r) => !r.shot.trajectory).length;
  const noCross = missing.length - noFlight;
  return (
    <DataNote>
      {missing.length} of {refs.length} net shots can&apos;t be measured: {noFlight} have no flight,{" "}
      {noCross} have a flight that doesn&apos;t cross the net.
    </DataNote>
  );
}

function DepthRow({ stat, name, pick }: { stat: DepthStat; name: string; pick: Pick }) {
  return (
    <div className="flex flex-col gap-1.5 text-[15px]">
      <div>
        <span className="font-extrabold">{name}:</span>{" "}
        <Num refs={stat.deep} title={`${name} landed deep`} pick={pick} /> deep,{" "}
        <Num refs={stat.short} title={`${name} landed short`} pick={pick} /> short,{" "}
        <Num refs={stat.long} title={`${name} past the baseline`} pick={pick} /> past the baseline
      </div>
      {stat.medianFromBaseline !== null && (
        <div className="text-[13px] text-muted-foreground">
          Middle one lands {Math.abs(stat.medianFromBaseline).toFixed(2)} m{" "}
          {stat.medianFromBaseline >= 0 ? "inside" : "past"} the baseline.
        </div>
      )}
      <Gap total={stat.total} measured={stat.measured.length} what={name.toLowerCase()} />
    </div>
  );
}

function Breakdown({
  head,
  groups,
  of,
  pick,
}: {
  head: string;
  groups: [string, ShotRef[]][];
  of?: (k: string) => number;
  pick: Pick;
}) {
  return (
    <div>
      <div className="mb-1.5 font-extrabold">{head}</div>
      {groups.length === 0 && <div className="text-muted-foreground">none</div>}
      {groups.map(([k, refs]) => (
        <div key={k}>
          {k.replace("_", " ")}: <Num refs={refs} title={`Lost on ${k.replace("_", " ")}`} pick={pick} />
          {of && <span className="text-muted-foreground"> of {of(k)}</span>}
        </div>
      ))}
    </div>
  );
}

/**
 * The receiving half of the court seen from above, every measured landing as a dot. Landings
 * on either end are folded onto one half so all of them read the same way.
 */
function LandingMap({ stats, onDot }: { stats: DepthStat[]; onDot: (r: ShotRef) => void }) {
  const W = COURT.halfWidthDoubles;
  const L = COURT.halfLength;
  const PAD = 1; // show landings up to 1 m past the lines
  const S = 22; // px per metre
  const w = (2 * W + 2 * PAD) * S;
  const h = (L + 2 * PAD) * S;
  // x across, y = distance from the net, baseline at the top
  const px = (x: number) => (x + W + PAD) * S;
  const py = (dNet: number) => (L + PAD - dNet) * S;
  const colour = (r: ShotRef) => {
    const d = distFromBaseline(r.shot.landing!.p_m[1]);
    // deep = Volt, short = white, past the baseline = hollow
    return d < 0 ? "none" : d <= DEEP_ZONE_M ? VOLT : "#FFFFFF";
  };
  return (
    <figure className="flex flex-col gap-2">
    <svg
      width={w}
      height={h}
      className="rounded-[14px] border-[3px] border-foreground"
      style={{ background: COURT_GREEN }}
      aria-label="Landing spots"
    >
      <g stroke="#FFFFFF" strokeOpacity={0.75} strokeWidth={2} fill="none">
        <rect x={px(-W)} y={py(L)} width={2 * W * S} height={L * S} />
        <line x1={px(-W)} x2={px(W)} y1={py(COURT.doublesLongService)} y2={py(COURT.doublesLongService)} />
        <line x1={px(-W)} x2={px(W)} y1={py(COURT.shortService)} y2={py(COURT.shortService)} />
        <line x1={px(0)} x2={px(0)} y1={py(L)} y2={py(COURT.shortService)} />
      </g>
      <line x1={px(-W) - 4} x2={px(W) + 4} y1={py(0)} y2={py(0)} stroke="#FFFFFF" strokeWidth={4} />
      {stats.flatMap((s) =>
        s.measured.map((r) => {
          const [x, y] = r.shot.landing!.p_m;
          // fold onto one half; mirror x on the near end so left/right match the far end's view
          const fx = y >= 0 ? x : -x;
          return (
            <circle
              key={r.shot.id}
              cx={px(Math.max(-W - PAD, Math.min(W + PAD, fx)))}
              cy={py(Math.max(-PAD, Math.min(L + PAD, Math.abs(y))))}
              r={s.shotType === "clear" ? 6 : 4}
              fill={colour(r)}
              stroke={colour(r) === "none" ? "#FFFFFF" : "#0B1220"}
              strokeWidth={colour(r) === "none" ? 2 : 1.5}
              className="cursor-pointer"
              onClick={() => onDot(r)}
            >
              <title>
                {s.shotType} · {formatClock(r.shot.hit_s)}
              </title>
            </circle>
          );
        }),
      )}
    </svg>
      <figcaption className="flex flex-wrap gap-3 font-mono text-[11px] text-muted-foreground">
        <Key fill={VOLT} label="deep" />
        <Key fill="#FFFFFF" label="short" />
        <Key fill={COURT_GREEN} label="past the baseline" />
        <span>big = clear</span>
      </figcaption>
    </figure>
  );
}

function Key({ fill, label }: { fill: string; label: string }) {
  return (
    <span className="flex items-center gap-1">
      <span className="inline-block size-2.5 rounded-full border-[1.5px] border-foreground" style={{ background: fill }} />
      {label}
    </span>
  );
}

function FileButton({ label, accept, onFile }: { label: string; accept: string; onFile: (f: File) => void }) {
  return (
    <label className={cn(buttonVariants({ variant: "outline", size: "lg" }), "cursor-pointer")}>
      {label}
      <input
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFile(f);
        }}
      />
    </label>
  );
}
