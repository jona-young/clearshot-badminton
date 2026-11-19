# Glossary

Plain meanings of the words used when talking about how Clearshot finds shots.
Use these words with these meanings. If something isn't here, say what the code does in
plain words instead of making up a name for it. Add a term here once it has been agreed.

## The shuttle and its path

- **Dot**: where the shuttle appears in the picture in one video frame (a spot, in pixels).
  A dot says where the shuttle *looks*, not how far away it is.
- **Flight**: the shuttle's path through the air between two hits, in 3D. Gravity and air
  drag shape it.
- **Fit**: finding the flight that matches the dots. The code guesses a flight, draws it
  into the camera picture, measures how far the drawn path is from the dots, adjusts the
  guess, and repeats until it can't get closer. Like drawing a best-fit line through points
  on a graph, except the "line" is a shuttle's arc.
- **Depth**: how far something is from the camera. One camera can't see depth directly, so
  a fit can put a flight too near or too far.

## Shots and rallies

- **Piece**: a stretch of dots that one flight matches. The code cuts the dots into pieces
  where they stop matching one flight, which is usually a hit.
- **Hit**: the moment a racket strikes the shuttle. A piece starts at a hit.
- **Shot**: a piece whose flight starts on or near the court and crosses the net at least
  1.2 m high. Not every piece is a shot: junk such as the shuttle tossed back, carried, or
  wrong dots also makes pieces.
- **Serve**: the first hit of a rally, hit from below the waist.
- **Rally**: shots close together in time, from the serve until the shuttle hits the floor.

## Rules that help a fit

- **Start pull**: a rule added to a fit: "where the flight starts, the shuttle should be
  roughly above the hitter's feet."
- **End pull**: a rule added to a fit: "where the flight ends, the shuttle should be roughly
  above the feet of the player across the net who hits it next."
  Example: A hits at frame 400; the dots stop matching the arc at frame 500 because B hits
  it back. The fit is told that at frame 500 the shuttle is near B's feet.
- **Opposite-side rule**: inside a rally, the hitter is on the other side of the net from
  the previous shot's hitter.
- **Second pass**: after rallies are found, pieces sitting between two shots of a rally are
  fit again, using the opposite-side rule from the shots around them.
- **Misplaced flight**: a fit that put the flight at the wrong depth, so it seems not to
  cross the net, crosses it too low, or starts off the court.

## Measuring

- **Bench**: the 8 labelled clips we test on, and the script that scores the pipeline on them.
- **Scorecard**: the bench's table of results, saved per commit in `bench/scores/`.
- **Recall**: of the hits labelled by hand, the share the code finds.
  Example: 264 found of 370 labelled = 71%.
- **Precision**: of the hits the code reports inside real rallies, the share that are real.
  Example: 264 real of 319 reported = 83%.
- **Fake hits between rallies**: hits the code reports when no rally is going on. Should be 0.

## Ideas, not built

- **Whole rally fit**: fit all the flights of a rally together, with each flight's end
  being exactly the same point as the next flight's start (the racket).
