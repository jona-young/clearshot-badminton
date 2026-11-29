"use client";

import { Html, Line } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { type ComponentRef, type RefObject, useMemo, useRef } from "react";
import type { Mesh } from "three";

import {
  apex,
  courtToThree,
  type FlownRally,
  type FlownShot,
  pathUntil,
  peakHeight,
  rallyPositionAt,
} from "@/lib/replay";

import type { Clock } from "./clock";

const SHOT_COLORS = ["#ffd166", "#4cc9f0"]; // alternate per hitter side

function shotColor(shot: FlownShot): string {
  return shot.trajectory.p0_m[1] < 0 ? SHOT_COLORS[0] : SHOT_COLORS[1];
}

/** Faint full path of every shot in the rally, for context. */
export function RallyPaths({ rally }: { rally: FlownRally }) {
  return (
    <>
      {rally.shots.map((shot) => (
        <Line
          key={shot.id}
          points={shot.trajectory.samples.map((s) => courtToThree(s.p))}
          color={shotColor(shot)}
          lineWidth={1}
          transparent
          opacity={0.18}
        />
      ))}
    </>
  );
}

/** The moving shuttle, a bright trail for the current shot, and a floor shadow. */
export function ShuttleBall({ rally, clock }: { rally: FlownRally; clock: RefObject<Clock> }) {
  const ball = useRef<Mesh>(null);
  const shadow = useRef<Mesh>(null);
  const trail = useRef<ComponentRef<typeof Line>>(null);
  const initial = useMemo(
    () => (rally.shots[0]?.trajectory.samples ?? []).slice(0, 2).map((s) => courtToThree(s.p)),
    [rally],
  );

  useFrame(() => {
    const t = clock.current.t;
    const { shot, p } = rallyPositionAt(rally, t);
    const [x, y, z] = courtToThree(p);
    ball.current?.position.set(x, y, z);
    shadow.current?.position.set(x, 0.004, z);
    const s = rally.shots[shot];
    const pts = pathUntil(s, t - s.hit_s).flatMap((q) => courtToThree(q));
    if (trail.current && pts.length >= 6) {
      trail.current.geometry.setPositions(pts);
      (trail.current.material as { color: { set: (c: string) => void } }).color.set(shotColor(s));
    }
  });

  return (
    <>
      <mesh ref={ball} castShadow>
        <sphereGeometry args={[0.05, 16, 16]} />
        <meshStandardMaterial color="#ffffff" emissive="#ffffff" emissiveIntensity={0.6} />
      </mesh>
      <mesh ref={shadow} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.06, 16]} />
        <meshBasicMaterial color="#000000" transparent opacity={0.35} />
      </mesh>
      <Line ref={trail} points={initial} color={SHOT_COLORS[0]} lineWidth={3} />
    </>
  );
}

/** Apex label and landing marker for the selected shot. */
export function ShotMarkers({ shot, format }: { shot: FlownShot; format: "singles" | "doubles" }) {
  const top = courtToThree(apex(shot));
  const landing = shot.landing;
  return (
    <>
      <Line points={[top, [top[0], 0.005, top[2]]]} color="#ffffff" lineWidth={1} dashed dashSize={0.1} gapSize={0.08} transparent opacity={0.5} />
      <Html position={top} center distanceFactor={14} style={{ pointerEvents: "none" }}>
        <div className="-translate-y-5 whitespace-nowrap rounded bg-black/70 px-1.5 py-0.5 font-mono text-[11px] text-white">
          {peakHeight(shot).toFixed(2)} m
        </div>
      </Html>
      {landing && (
        <mesh
          position={courtToThree([landing.p_m[0], landing.p_m[1], 0.006])}
          rotation={[-Math.PI / 2, 0, 0]}
        >
          <ringGeometry args={[0.12, 0.18, 32]} />
          <meshBasicMaterial color={landing.in_bounds ? "#22c55e" : "#ef4444"} />
          <Html center distanceFactor={14} style={{ pointerEvents: "none" }}>
            <div className="translate-y-5 whitespace-nowrap rounded bg-black/70 px-1.5 py-0.5 font-mono text-[11px] text-white">
              {landing.in_bounds ? "IN" : "OUT"} ({format})
            </div>
          </Html>
        </mesh>
      )}
    </>
  );
}
