"use client";

import { COURT, courtToThree } from "@/lib/replay";

const LINE_COLOR = "#f5f5f0";
const LIFT = 0.002; // keep lines above the floor (no z-fighting)

/** One painted line as a thin floor rectangle between (x1, y1) and (x2, y2), court frame. */
function Line({ x1, y1, x2, y2 }: { x1: number; y1: number; x2: number; y2: number }) {
  const w = COURT.line;
  const sx = Math.abs(x2 - x1) || w;
  const sy = Math.abs(y2 - y1) || w;
  const [cx, , cz] = courtToThree([(x1 + x2) / 2, (y1 + y2) / 2, LIFT]);
  return (
    <mesh position={[cx, LIFT, cz]} rotation={[-Math.PI / 2, 0, 0]}>
      <planeGeometry args={[sx, sy]} />
      <meshBasicMaterial color={LINE_COLOR} />
    </mesh>
  );
}

function Lines() {
  const { halfLength: L, halfWidthDoubles: D, halfWidthSingles: S, shortService: SS } = COURT;
  const LS = COURT.doublesLongService;
  const lines: [number, number, number, number][] = [
    // baselines and doubles sidelines
    [-D, -L, D, -L],
    [-D, L, D, L],
    [-D, -L, -D, L],
    [D, -L, D, L],
    // singles sidelines
    [-S, -L, -S, L],
    [S, -L, S, L],
    // short service lines
    [-D, -SS, D, -SS],
    [-D, SS, D, SS],
    // doubles long service lines
    [-D, -LS, D, -LS],
    [-D, LS, D, LS],
    // centre lines (short service line to baseline)
    [0, -L, 0, -SS],
    [0, SS, 0, L],
  ];
  return (
    <>
      {lines.map(([x1, y1, x2, y2], i) => (
        <Line key={i} x1={x1} y1={y1} x2={x2} y2={y2} />
      ))}
    </>
  );
}

function Net() {
  const { halfWidthDoubles: D, netHeightCentre: top, netDepth, netHeightPosts } = COURT;
  const bottom = top - netDepth;
  return (
    <group>
      {/* mesh */}
      <mesh position={[0, (top + bottom) / 2, 0]}>
        <planeGeometry args={[2 * D, netDepth]} />
        <meshStandardMaterial color="#1b1b1b" transparent opacity={0.45} side={2} />
      </mesh>
      {/* white tape along the top */}
      <mesh position={[0, top - 0.0375, 0]}>
        <boxGeometry args={[2 * D, 0.075, 0.01]} />
        <meshStandardMaterial color="#ffffff" />
      </mesh>
      {/* posts on the doubles sidelines */}
      {[-D, D].map((x) => (
        <mesh key={x} position={[x, netHeightPosts / 2, 0]}>
          <cylinderGeometry args={[0.02, 0.02, netHeightPosts, 12]} />
          <meshStandardMaterial color="#c8c8c8" />
        </mesh>
      ))}
    </group>
  );
}

export function Court() {
  const { halfLength: L, halfWidthDoubles: D } = COURT;
  return (
    <group>
      {/* surround */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.001, 0]} receiveShadow>
        <planeGeometry args={[2 * D + 8, 2 * L + 10]} />
        <meshStandardMaterial color="#2a3a4a" />
      </mesh>
      {/* playing surface */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, 0]} receiveShadow>
        <planeGeometry args={[2 * D + 0.6, 2 * L + 0.6]} />
        <meshStandardMaterial color="#2f6b4f" />
      </mesh>
      <Lines />
      <Net />
    </group>
  );
}
