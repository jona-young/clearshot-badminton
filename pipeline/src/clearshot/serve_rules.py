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

A video can also start mid-game (the bench clips do). Only the kind of starting score
matters: both scores even-or-odd alike (as 0-0 or 3-5) or one odd and one even (as 1-0 or
4-7). apply_rules is told which (uneven); it doesn't guess.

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
    serving: list[str], end_changes: set[int] | frozenset = frozenset(), uneven: bool = False
) -> list[dict[str, bool]]:
    """Per rally, per team: whether that team's player at the front at the serve (the server,
    or the receiver) is the one who started the game in the right service court.

    uneven: the video starts mid-game with one team on an odd score and the other on an even
    one (e.g. 1-0 or 4-7), instead of both even or both odd (0-0, 3-5). Only that matters:
    which exact score doesn't change who stands where, once the starter is picked by look.
    Later games start at 0-0."""
    scores = score_before(serving, end_changes)
    teams = sorted(set(serving))
    swapped = dict.fromkeys(teams, False)  # partners now in each other's starting courts
    out = []
    for r, t in enumerate(serving):
        game, score = scores[r]
        if r and game != scores[r - 1][0]:
            swapped = dict.fromkeys(teams, False)
        odd = uneven and game == 0 and t == teams[-1]  # one team's score is one point off
        court_right = (score[t] + odd) % 2 == 0  # the server's court; the receiver's: same name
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
    fronts: list[dict[bool, list[int | None]]],
    serve_near: list[bool],
    team_of: dict[int, int],
    looks: list[dict[int, np.ndarray | None]] | None = None,
    distance=None,
    uneven: bool = False,
) -> list[dict[int, int]]:
    """Name both partners of each team at every serve with the serve rules.

    pairings: per rally {player number: match-wide name}, from the look model
      (clearshot.follow.link_rallies), whose names belong to teams team_of {name: 0 or 1}
    fronts: per rally, per side (near = True), [front, back] player numbers at the serve (the
      server or receiver, then their partner; None where not seen; clearshot.follow.serve_fronts)
    serve_near: per rally, whether the serve came from the near side
    looks / distance: per rally each number's look (e.g. average fingerprint), and how to
      compare two looks; used to tell which player is which from one game to the next
    uneven: the video starts mid-game with one team on an odd score and the other on an even
      one (as 1-0); default: as 0-0

    Which team is on which side comes from the look names, changing rarely; a change of ends
    starts a new game unless a team is on 11. Inside a game the score says, at every serve,
    whether each team's front player is the one who started the game in the right court (the
    "starter") or their partner, so the rules alone keep partners apart all game. Between
    games, a team's starter is linked to the earlier games' starter or partner by comparing
    their looks averaged over each whole game. Without looks, a game's starter is the name the
    look model gives the starter most often."""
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
    games = [g for g, _ in score_before(serving, ends)]
    names = {t: sorted(g for g, tt in team_of.items() if tt == t) for t in (0, 1)}

    f = front_is_starter(serving, ends, uneven)
    # each placed number's role in its game: True = starter, False = partner
    role: dict[tuple[int, int], tuple[int, bool]] = {}  # (rally, number) -> (team, role)
    for r in range(n):
        for side, ks in fronts[r].items():
            t = near[r] if side else 1 - near[r]
            if str(t) not in f[r]:
                continue
            for pos, k in enumerate(ks[:2]):
                if k is not None:
                    role[r, k] = (t, (pos == 0) == f[r][str(t)])

    # which name each (game, team, role) gets
    name_of: dict[tuple[int, int, bool], int] = {}
    for t in (0, 1):
        if len(names[t]) != 2:
            continue
        for g in sorted(set(games)):
            starter_first = _starter_is_first_name(
                g, t, games, role, pairings, names[t], looks, distance, name_of, serving
            )
            first, second = names[t] if starter_first else names[t][::-1]
            name_of[g, t, True], name_of[g, t, False] = first, second

    out = []
    for r in range(n):
        p: dict[int, int] = {}
        for (rr, k), (t, is_starter) in role.items():
            if rr == r and (games[r], t, is_starter) in name_of:
                p[k] = name_of[games[r], t, is_starter]
        # players not placed by the rules keep their look name if it is still free, else get
        # a free one: each name once per rally
        free = [g for g in sorted(team_of) if g not in p.values()]
        for k, g in sorted(pairings[r].items()):
            if k not in p and g in free:
                p[k] = g
                free.remove(g)
        for k in sorted(pairings[r]):
            if k not in p and free:
                p[k] = free.pop(0)
        out.append(p)
    return out


def _starter_is_first_name(
    g, t, games, role, pairings, two, looks, distance, name_of, serving
) -> bool:
    """Whether team t's starter in game g gets the first of its two names: the pairing of this
    game's starter and partner with the two names whose looks (averaged over the earlier
    games) are closest. Only rallies team t served count for the looks: the server is placed
    far more reliably than a receiver (on BR04 the receiving rallies mixed the two players
    up). In the first game, or without looks, the name the look model gives the starter most
    often."""

    def mean_look(keep) -> np.ndarray | None:
        vs = [
            looks[r][k]
            for (r, k), (tt, st) in role.items()
            if tt == t and serving[r] == str(t) and keep(r, st) and looks[r].get(k) is not None
        ]
        return np.nanmean(np.stack(vs), axis=0) if vs else None

    if looks is not None and distance is not None and any(gg < g for gg in set(games)):
        s_now = mean_look(lambda r, st: games[r] == g and st)
        p_now = mean_look(lambda r, st: games[r] == g and not st)
        ref = [
            mean_look(
                lambda r, st, nm=nm: (
                    games[r] < g and (games[r], t, st) in name_of and name_of[games[r], t, st] == nm
                )
            )
            for nm in two
        ]
        if all(x is not None for x in (s_now, p_now, *ref)):
            keep = distance(s_now, ref[0]) + distance(p_now, ref[1])
            swap = distance(s_now, ref[1]) + distance(p_now, ref[0])
            return bool(keep <= swap)
    c = collections.Counter(
        pairings[r].get(k, k)
        for (r, k), (tt, st) in role.items()
        if games[r] == g and tt == t and st
    )
    return c.get(two[0], 0) >= c.get(two[1], 0)
