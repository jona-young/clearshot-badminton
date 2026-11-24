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

Games aren't always to 21 (one training match is played to 15), so the score doesn't decide
when a game ends on its own: when the video shows the teams changing ends, a new game starts
at 0-0, unless a team has just reached 11 (the mid-game change of ends in a deciding game).
A game reaching 21 (2 clear) or 30 also ends it, in case a change of ends is missed.

Teams here are any two labels (e.g. "A"/"B", or a look model's two teams).
"""

from __future__ import annotations

import collections

import numpy as np

GAME_POINTS, CAP = 21, 30


MID_GAME_SWITCH = 11


def score_before(
    serving: list[str], end_changes: set[int] | frozenset = frozenset()
) -> list[tuple[int, dict[str, int]]]:
    """Per rally: (game number, {team: score}) before the rally, from which team served each
    rally (the team serving rally r + 1 won rally r). end_changes: the rallies that start with
    the teams at swapped ends. Every game starts at 0-0."""
    teams = sorted(set(serving))
    game, score = 0, dict.fromkeys(teams, 0)
    out = []
    for r, t in enumerate(serving):
        if r in end_changes and max(score.values()) != MID_GAME_SWITCH and any(score.values()):
            game += 1
            score = dict.fromkeys(teams, 0)
        out.append((game, dict(score)))
        if r + 1 < len(serving):
            score[serving[r + 1]] += 1
            hi, lo = max(score.values()), min(score.values())
            if (hi >= GAME_POINTS and hi - lo >= 2) or hi >= CAP:
                game += 1
                score = dict.fromkeys(teams, 0)
        del t
    return out


def front_is_starter(
    serving: list[str], end_changes: set[int] | frozenset = frozenset()
) -> list[dict[str, bool]]:
    """Per rally, per team: whether that team's player at the front at the serve (the server,
    or the receiver) is the one who started the game in the right service court."""
    scores = score_before(serving, end_changes)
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


SWITCH_COST = 3  # look votes a change of ends must win by


def _team_on_near_side(votes: list[tuple[int, int]]) -> list[int]:
    """Per rally, which team (0 or 1) is on the near side: each rally's look votes (for team 0,
    for team 1), split into as few same-side stretches as the votes allow."""
    cost = np.zeros(2)
    back = []
    for v0, v1 in votes:
        stay, swap = cost, cost[::-1] + SWITCH_COST
        back.append(swap < stay)
        cost = np.minimum(stay, swap) + (v1, v0)  # being team 0 costs the votes for team 1
    state = int(np.argmin(cost))
    out = [0] * len(votes)
    for r in range(len(votes) - 1, -1, -1):
        out[r] = state
        if back[r][state]:
            state = 1 - state
    return out


def apply_rules(
    pairings: list[dict[int, int]],
    fronts: list[dict[bool, list[int]]],
    serve_near: list[bool],
    team_of: dict[int, int],
) -> list[dict[int, int]]:
    """Correct which partner is which in every rally with the serve rules.

    pairings: per rally {player number: match-wide name}, from the look model
      (clearshot.follow.link_rallies), whose names belong to teams team_of {name: 0 or 1}
    fronts: per rally, per side (near = True), [front, back] player numbers at the serve (the
      server or receiver, then their partner; None where not seen; clearshot.follow.serve_fronts)
    serve_near: per rally, whether the serve came from the near side
    Which team is on which side comes from the look names, changing rarely; a change of ends
    starts a new game unless a team is on 11. The score then says, at each serve, whether each
    team's front player is the one who started the game in the right court. Which of the two
    names that is, is the one the look model says most often over the game."""
    n = len(pairings)
    votes = []
    for r in range(n):
        c = collections.Counter(
            team_of.get(pairings[r].get(k, k)) for k in fronts[r].get(True, []) if k is not None
        )
        votes.append((c.get(0, 0), c.get(1, 0)))
    near = _team_on_near_side(votes)
    ends = {r for r in range(1, n) if near[r] != near[r - 1]}
    serving = [str(near[r] if serve_near[r] else 1 - near[r]) for r in range(n)]
    f = front_is_starter(serving, ends)
    games = [g for g, _ in score_before(serving, ends)]
    names = {t: sorted(g for g, tt in team_of.items() if tt == t) for t in (0, 1)}
    starter: dict[tuple[int, int], collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for r in range(n):
        for side, ks in fronts[r].items():
            t = near[r] if side else 1 - near[r]
            x = pairings[r].get(ks[0], ks[0]) if ks and ks[0] is not None else None
            if len(names[t]) != 2 or x not in names[t] or str(t) not in f[r]:
                continue
            other = names[t][0] if x == names[t][1] else names[t][1]
            starter[games[r], t][x if f[r][str(t)] else other] += 1
    out = []
    for r in range(n):
        p: dict[int, int] = {}
        for side, ks in fronts[r].items():
            t = near[r] if side else 1 - near[r]
            votes_t = starter.get((games[r], t))
            if not votes_t or not ks or str(t) not in f[r]:
                continue
            first = votes_t.most_common(1)[0][0]
            second = names[t][0] if first == names[t][1] else names[t][1]
            order = (first, second) if f[r][str(t)] else (second, first)
            for k, g in zip(ks[:2], order, strict=False):
                if k is not None:
                    p[k] = g
        # players not placed by the rules keep their look name if it is still free, else get
        # a free one: each name once per rally
        free = [g for g in sorted(team_of) if g not in p.values()]
        for k, g in sorted(pairings[r].items()):
            if k in p:
                continue
            if g in free:
                p[k] = g
                free.remove(g)
        for k in sorted(pairings[r]):
            if k not in p and free:
                p[k] = free.pop(0)
        out.append(p)
    return out
