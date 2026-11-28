"use client";

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { type RefObject, useEffect, useMemo } from "react";
import type { PerspectiveCamera, Vector3 } from "three";

import { courtToThree, type FlownRally, type FlownShot } from "@/lib/replay";
import type { Match } from "@/types/match";

import { advance, type Clock } from "./clock";
import { Court } from "./Court";
import { RallyPaths, ShotMarkers, ShuttleBall } from "./Shuttle";

export type ViewPreset = "broadcast" | "side" | "top" | "phone";

type View = { position: [number, number, number]; target: [number, number, number]; fov: number };

function presetView(preset: ViewPreset, match: Match): View {
  switch (preset) {
    case "side":
      return { position: [13, 6, 0], target: [0, 1, 0], fov: 50 };
    case "top":
      return { position: [0, 22, 0.01], target: [0, 0, 0], fov: 45 };
    case "phone": {
      // Recreate the recording camera from the calibration: its position, aimed through the
      // image centre, with the vertical field of view implied by fy.
      const cal = match.court.calibration;
      const fy = cal.camera_matrix[1][1];
      const fov = (2 * Math.atan(match.video.height / 2 / fy) * 180) / Math.PI;
      const pos = courtToThree(cal.camera_position_m);
      // optical axis = third row of R (court -> camera); R from Rodrigues(rvec)
      const [rx, ry, rz] = cal.rvec;
      const th = Math.hypot(rx, ry, rz) || 1e-12;
      const [kx, ky, kz] = [rx / th, ry / th, rz / th];
      const c = Math.cos(th);
      const s = Math.sin(th);
      const v = 1 - c;
      // row 3 of R
      const axis: [number, number, number] = [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v];
      const ahead = courtToThree([
        cal.camera_position_m[0] + axis[0] * 10,
        cal.camera_position_m[1] + axis[1] * 10,
        cal.camera_position_m[2] + axis[2] * 10,
      ]);
      return { position: pos, target: ahead, fov };
    }
    default:
      return { position: [0, 7, 15], target: [0, 1, 0], fov: 50 };
  }
}

type Controls = { target: Vector3; update: () => void };

function CameraRig({ view }: { view: View }) {
  const get = useThree((s) => s.get);
  useEffect(() => {
    const { camera, controls } = get();
    const cam = camera as PerspectiveCamera;
    cam.position.set(...view.position);
    cam.fov = view.fov;
    cam.updateProjectionMatrix();
    const c = controls as unknown as Controls | null;
    if (c) {
      c.target.set(...view.target);
      c.update();
    } else {
      cam.lookAt(...view.target);
    }
  }, [get, view]);
  return null;
}

function ClockDriver({ clock }: { clock: RefObject<Clock> }) {
  useFrame((_, dt) => advance(clock.current, Math.min(dt, 0.1)));
  return null;
}

export function ReplayCanvas({
  match,
  rally,
  shot,
  clock,
  preset,
}: {
  match: Match;
  rally: FlownRally;
  shot: FlownShot | undefined;
  clock: RefObject<Clock>;
  preset: ViewPreset;
}) {
  // Memoised so the camera only jumps when the preset (or file) changes, not on every re-render.
  const view = useMemo(() => presetView(preset, match), [preset, match]);
  return (
    <Canvas shadows camera={{ position: view.position, fov: view.fov, near: 0.05, far: 200 }}>
      <color attach="background" args={["#0d1117"]} />
      <ambientLight intensity={0.6} />
      <directionalLight position={[4, 12, 6]} intensity={1.4} castShadow />
      <Court />
      <RallyPaths rally={rally} />
      <ShuttleBall rally={rally} clock={clock} />
      {shot && <ShotMarkers shot={shot} format={match.format} />}
      <OrbitControls makeDefault target={view.target} maxPolarAngle={Math.PI / 2 - 0.02} />
      <CameraRig view={view} />
      <ClockDriver clock={clock} />
    </Canvas>
  );
}
