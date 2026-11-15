// Playback clock shared by the canvas (read every frame) and the controls (shown in the UI).
// Kept in a mutable object, not React state, so the 3D scene doesn't re-render 60 times a second.

export type Clock = {
  t: number; // absolute video time, s
  playing: boolean;
  rate: number;
  start: number; // current rally bounds, s
  end: number;
};

export function advance(clock: Clock, dt: number): void {
  if (!clock.playing) return;
  clock.t = Math.min(clock.end, clock.t + dt * clock.rate);
  if (clock.t >= clock.end) clock.playing = false;
}
