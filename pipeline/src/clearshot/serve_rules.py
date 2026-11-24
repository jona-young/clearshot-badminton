"""Badminton doubles serve rules: who stands in which service court at every serve.

Rules (BWF doubles), from the score:
  - the team that wins a rally serves the next one; a game is won at 21 with a 2-point lead,
    or at 30; every game starts at 0-0
  - the server serves from the right service court when their team's score is even, from the
    left when it is odd; the receiver stands in the court diagonally opposite (the receiving
    team's court of the same name: right to right)
  - partners swap courts only when their team wins a rally it served

So once you know which player of each team started a game in the right court, every serve of
the game says which partner serves (or receives) and which stands back. On the 16 labelled
videos the rules predict the labelled server for 343 of 357 rallies.

Teams here are any two labels (e.g. "A"/"B", or a look model's two teams).
"""

from __future__ import annotations

GAME_POINTS, CAP = 21, 30


def score_before(serving: list[str]) -> list[tuple[int, dict[str, int]]]:
    """Per rally: (game number, {team: score}) before the rally, from which team served each
    rally (the team serving rally r + 1 won rally r). Every game starts at 0-0."""
    teams = sorted(set(serving))
    game, score = 0, dict.fromkeys(teams, 0)
    out = []
    for r, t in enumerate(serving):
        out.append((game, dict(score)))
        if r + 1 < len(serving):
            score[serving[r + 1]] += 1
            hi, lo = max(score.values()), min(score.values())
            if (hi >= GAME_POINTS and hi - lo >= 2) or hi >= CAP:
                game += 1
                score = dict.fromkeys(teams, 0)
        del t
    return out


def front_is_starter(serving: list[str]) -> list[dict[str, bool]]:
    """Per rally, per team: whether that team's player at the front at the serve (the server,
    or the receiver) is the one who started the game in the right service court."""
    scores = score_before(serving)
    teams = sorted(set(serving))
    swapped = dict.fromkeys(teams, False)  # partners now in each other's starting courts
    out = []
    for r, t in enumerate(serving):
        game, score = scores[r]
        if r and game != scores[r - 1][0]:
            swapped = dict.fromkeys(teams, False)
        court_right = score[t] % 2 == 0  # the server's court; the receiver's has the same name
        # in the right court now: the starter unless swapped; the front player is in court_right
        out.append({u: court_right != swapped[u] for u in teams})
        if r + 1 < len(serving) and serving[r + 1] == t:
            swapped[t] = not swapped[t]  # the serving team won: partners swap courts
    return out
