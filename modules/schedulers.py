"""
schedulers.py — Station-Satellite Matching & Pass Allocation (Tasks 10-14, plan 07-5)
========================================================================================
Implements the formulation of latex_paper_3/main.tex Section IV "Problem
Formulation" (Task 10). This module docstring mirrors that section's
notation exactly so the paper and the code stay in sync; see the LaTeX for
the full derivation and the modeling-scope discussion (acquisition time
folded into the handover penalty, background noise assumed zero / night
operation, no inter-satellite links).

STATUS: schedule_baseline (ALG-0, Task 11), match_weather_aware (ALG-1,
Task 12), and schedule_pairs_greedy / schedule_pairs_ilp / pair_key_totals
(ALG-2, Task 13) are all implemented below. This is LINK scheduling (pass
allocation to city pairs on a shared trusted-relay satellite), NOT network
routing -- no multi-hop path selection is performed, per Thầy Minh's
"selection/scheduling, not routing" framing (07-4).

Sets and decision variables
----------------------------
    G           8 ASEAN ground stations.
    S           Starlink Shell-1 satellites.
    V_g(t)      satellites visible from station g at time t (elevation
                mask determines this; 793 km ground radius at 30 deg,
                573 km at 40 deg -- modules/link_geometry.py).
    x_{g,s}(t)  in {0,1}: station g is receiving from satellite s at time t.

Per-step constraints (matching, not per-station argmax)
---------------------------------------------------------
    sum_s x_{g,s}(t) <= 1        for all g   (one optical head per station)
    sum_g x_{g,s}(t) <= 1        for all s   (one optical head per satellite)
    x_{g,s}(t) = 0               if s not in V_g(t)

Per-step objective (ALG-1, schedule_baseline / match_weather_aware below)
---------------------------------------------------------------------------
    w_{g,s}(t) = SKR_eff(g, s, t | month, local hour)   (weight; already
        encodes the diurnal cloud/rain cycle from modules/weather_stats.py,
        so no separate day/night term is needed in the objective itself)

    max_x  sum_{g,s} w_{g,s}(t) x_{g,s}(t)
           - c_h * sum_g 1[x_{g,s}(t)=1, x_{g,s}(t-1)=0, s' in V_g(t)]

    c_h folds in satellite acquisition/re-tracking time (~10-30s) so a
    separate timing sub-model is not required. Setting w_{g,s}(t) =
    -zeta_s(t) (elevation priority) with c_h = 0 recovers the sticky
    elevation-priority baseline (ALG-0).

Pass-level allocation (ALG-2, schedule_pairs_greedy / schedule_pairs_ilp)
---------------------------------------------------------------------------
    A pass is p = (g, s, [t_rise, t_set]) produced by the matching above.
    Station pairs farther than 1,587 km (30 deg mask) cannot share a single
    pass -- store-and-forward relay is required, with DIRECTIONAL latency
    (modules/citypair_feasibility.py measured a ~100x difference between
    the two directions for one ASEAN pair, driven by ascending/descending
    orbit heading). This is captured by accumulating key contributions
    across passes over time, not by a simultaneity constraint:

    y_{p,q} in {0,1}, q = (A,B) in Q      pass p credited to pair q
    sum_q y_{p,q} <= 1  for all p          each pass credited to <=1 pair
    y_{p,q} = 0 if station(p) not in q     only pairs containing that station

    Under the trusted-relay model (satellite holds both stations' keys,
    broadcasts their bitwise XOR), pair q's usable key is limited by
    whichever side received less:

    K_q = min( sum_{p: station(p)=A} k_p * y_{p,q},
               sum_{p: station(p)=B} k_p * y_{p,q} )

    where k_p = w_{station(p),sat(p)}(t_p) * (t_set - t_rise) is the key
    delivered during pass p.

    max_y  sum_q U(K_q)          (concave utility, throughput-oriented)
    or
    max_y  min_q K_q             (max-min fairness)

Fair comparison (see 07-4 for why the old +678% comparison was invalid)
---------------------------------------------------------------------------
    ALG-0, ALG-1, ALG-2 must be evaluated on the SAME stations, the SAME
    satellite constellation, and the SAME time window. Improvement claims
    must state the baseline in the same sentence (07-3 section XI).
"""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment, milp, LinearConstraint, Bounds

_BIG_COST = 1e12  # represents "not visible" -- effectively infeasible


def schedule_baseline(visibility, prev=None):
    """ALG-0: sticky, weather-blind, per-station elevation-priority baseline.

    For each station g independently: if the satellite g was serving at the
    previous step (`prev[g]`) is still in `visibility[g]`, KEEP it, even if
    another visible satellite now has higher elevation. Only hand over to
    the highest-elevation visible satellite once the current one sets
    (leaves visibility). If nothing is visible, the station is unassigned
    (None).

    Why sticky, not per-step re-evaluation (history, see CLAUDE.md
    "History of this number" and 07-4): an earlier version of this project
    re-evaluated the highest-elevation satellite at EVERY time step, even
    for the baseline. At high satellite density this let the baseline
    itself "hop" between satellites opportunistically, which inflated the
    apparent improvement of any weather-aware scheme compared against it --
    the baseline was already silently benefiting from frequent handovers,
    not just from being weather-blind. Making the baseline sticky (matching
    the thesis's pass-level operation, where a ground station stays locked
    to one satellite for the duration of a pass) isolates the value of
    weather-awareness from the value of handover frequency, which is
    exactly the comparison ALG-1 (match_weather_aware) is meant to isolate.

    This baseline is deliberately per-station and independent: it does NOT
    prevent two stations from locking onto the SAME satellite (no
    coordination). That is the actual weakness ALG-1's bipartite matching
    fixes (Section~IV of the paper); it is not a bug here, it is the
    correct definition of "no coordination" for a fair comparison.

    Parameters
    ----------
    visibility : dict[str, list[dict]]
        station -> list of {"sat_id": str, "elev_deg": float} currently
        visible from that station.
    prev : dict[str, str] | None
        station -> sat_id the station was serving at the previous step.

    Returns
    -------
    dict[str, str | None]
        station -> sat_id assigned (None if nothing visible).
    """
    prev = prev or {}
    assignment = {}

    for station, sats in visibility.items():
        prev_sat = prev.get(station)
        if prev_sat is not None and any(s["sat_id"] == prev_sat for s in sats):
            assignment[station] = prev_sat
            continue

        if sats:
            best = max(sats, key=lambda s: s["elev_deg"])
            assignment[station] = best["sat_id"]
        else:
            assignment[station] = None

    return assignment


def schedule_baseline_feasible(visibility, prev=None):
    """ALG-0-feasible: schedule_baseline (ALG-0) with double-booking
    resolved by a simple, non-optimal greedy tie-break, instead of allowing
    two or more stations to claim the same satellite at once.

    Motivation (khuyen_nghi review round 3, 2026-07-23): the headline
    comparison put ALG-2's pair-key numbers, computed only on top of the
    matched ALG-1-aware schedule, against ALG-0/ALG-1's raw network key,
    computed on ALG-0's UNCONSTRAINED schedule -- an apples-to-oranges
    comparison on two axes at once (a different metric, AND a physically
    invalid input, on the ALG-0 side). ALG-1-blind and ALG-1-aware already
    produce physically valid (matching-constraint-respecting) schedules and
    could always have been fed through ALG-2's pair allocation; ALG-0
    could not, because it was never designed to produce a conflict-free
    pass table in the first place. This function closes that specific gap
    so all three station-satellite policies can be compared on the SAME
    final metric (usable pair-key), not because ALG-0 was coded carelessly,
    but because "no coordination" was never previously distinguished from
    "no conflict resolution at all" as a modeling choice.

    Tie-break rule, deliberately simple and non-optimal (this is what keeps
    ALG-0-feasible in the spirit of a naive baseline, distinct from ALG-1's
    globally optimal Hungarian matching): at each step, every station's
    current top choice is its sticky previous satellite if still visible,
    else its highest-elevation visible satellite, considering only
    satellites not already claimed this step. Whenever two or more
    stations' top choice collides on the same satellite, the station with
    the higher elevation to that satellite keeps it; the loser(s) drop back
    to their next-best remaining visible satellite and the whole process
    repeats until every station is assigned or has no visible satellite
    left. This is a local, greedy resolution repeated to a fixed point, not
    a global re-optimization over all stations jointly.

    Parameters
    ----------
    visibility : dict[str, list[dict]]
        station -> list of {"sat_id": str, "elev_deg": float}.
    prev : dict[str, str] | None
        station -> sat_id served at the previous step.

    Returns
    -------
    dict[str, str | None]
        station -> sat_id assigned (None if nothing visible left for it),
        with the guarantee that no sat_id appears for more than one station.
    """
    prev = prev or {}
    stations = list(visibility.keys())
    assignment = {station: None for station in stations}
    claimed = set()
    unresolved = set(stations)

    while unresolved:
        choice = {}
        for station in unresolved:
            sats = [s for s in visibility[station] if s["sat_id"] not in claimed]
            if not sats:
                choice[station] = None
                continue
            prev_sat = prev.get(station)
            sticky = next((s for s in sats if s["sat_id"] == prev_sat), None)
            choice[station] = sticky if sticky is not None else max(sats, key=lambda s: s["elev_deg"])

        done_now = {station for station, c in choice.items() if c is None}
        unresolved -= done_now
        if not unresolved:
            break

        by_sat = defaultdict(list)
        for station in unresolved:
            by_sat[choice[station]["sat_id"]].append(station)

        newly_claimed = set()
        for sat_id, contenders in by_sat.items():
            winner = contenders[0] if len(contenders) == 1 else \
                max(contenders, key=lambda st: choice[st]["elev_deg"])
            assignment[winner] = sat_id
            claimed.add(sat_id)
            newly_claimed.add(winner)
        unresolved -= newly_claimed

    return assignment


def match_weather_aware(visibility, weights, prev=None, handover_cost=0.0):
    """ALG-1: max-weight bipartite matching between stations and visible
    satellites, weighted by weather-aware SKR_eff (Eq. obj_step in the
    paper's Problem Formulation).

    Unlike schedule_baseline (ALG-0, per-station and independent), this
    enforces the two hard constraints jointly: one satellite serves at
    most one station, and one station uses at most one satellite, even
    when two stations both want the same satellite (Section~IV; ~14 of 28
    ASEAN city pairs share a footprint at the 30 deg mask, so this
    conflict is not a corner case). Solved via scipy's Hungarian algorithm
    (linear_sum_assignment) on the negated weight matrix, with infeasible
    (station, satellite) pairs -- satellite not visible from that station
    -- padded to a very large cost so they are never chosen unless truly
    forced by having more stations than satellites.

    handover_cost rewards keeping the previous assignment: it is added
    directly to the weight of (station, prev[station]) before solving,
    folding satellite acquisition/re-tracking cost into the matching
    objective rather than a separate timing sub-model (07-5 Task 10
    "Modeling Scope").

    Parameters
    ----------
    visibility : dict[str, list[dict]]
        station -> list of {"sat_id": str, "elev_deg": float}.
    weights : dict[(str, str), float]
        (station, sat_id) -> SKR_eff weight.
    prev : dict[str, str] | None
        station -> sat_id served at the previous step.
    handover_cost : float
        Bonus added to the previous satellite's weight for that station.

    Returns
    -------
    dict[str, str | None]
        station -> sat_id assigned (None if no feasible pairing).
    """
    prev = prev or {}
    stations = list(visibility.keys())
    sat_ids = sorted({s["sat_id"] for sats in visibility.values() for s in sats})

    if not stations or not sat_ids:
        return {station: None for station in stations}

    visible_lookup = {
        station: {s["sat_id"] for s in sats} for station, sats in visibility.items()
    }

    cost = np.full((len(stations), len(sat_ids)), _BIG_COST)
    for i, station in enumerate(stations):
        for j, sat_id in enumerate(sat_ids):
            if sat_id not in visible_lookup[station]:
                continue
            w = weights.get((station, sat_id), 0.0)
            if prev.get(station) == sat_id:
                w += handover_cost
            cost[i, j] = -w

    row_idx, col_idx = linear_sum_assignment(cost)

    assignment = {station: None for station in stations}
    for r, c in zip(row_idx, col_idx):
        if cost[r, c] < _BIG_COST:
            assignment[stations[r]] = sat_ids[c]

    return assignment


def run_matching_over_time(visibility_sequence, weights_sequence, handover_cost=0.0):
    """Run match_weather_aware sequentially over a time series, feeding
    each step's assignment as `prev` to the next step, and counting
    handovers. Prep for Task 14's fair ALG-0/1/2 comparison harness, which
    needs a running simulation rather than isolated single-step calls.

    Parameters
    ----------
    visibility_sequence : list[dict[str, list[dict]]]
        One visibility snapshot per time step.
    weights_sequence : list[dict[(str, str), float]]
        One weights dict per time step (same length as
        visibility_sequence).
    handover_cost : float
        Passed through to match_weather_aware at every step.

    Returns
    -------
    dict
        assignments : list[dict[str, str | None]], one per time step.
        n_handovers : int, total station-satellite changes across all
            steps and stations (a station going from unassigned to
            assigned does not count as a handover; only assigned-to-a-
            different-satellite transitions do).
    """
    assignments = []
    prev = None
    n_handovers = 0

    for vis_t, w_t in zip(visibility_sequence, weights_sequence):
        cur = match_weather_aware(vis_t, w_t, prev=prev, handover_cost=handover_cost)
        if prev is not None:
            for station, sat in cur.items():
                prev_sat = prev.get(station)
                if sat is not None and prev_sat is not None and prev_sat != sat:
                    n_handovers += 1
        assignments.append(cur)
        prev = cur

    return {"assignments": assignments, "n_handovers": n_handovers}


def sweep_segments(events, use_matching, weight_of=None, handover_cost=0.0,
                    feasible_baseline=False):
    """Event-driven schedule sweep: process a sorted list of (t, typ,
    station, sat_id, elev) rise/set events and return the resulting list
    of (t_start, t_end, assignment_dict) segments, where assignment_dict
    is {station: sat_id or None}. `typ` is +1 for a satellite rising into
    view and -1 for it setting. `weight_of(t, station, sat_id, elev)` is
    used only if use_matching=True (schedule_baseline never looks at
    weight); `t` is the CURRENT event time, passed through so a
    weather-aware weight_of can look up the correct local hour at that
    specific moment rather than a fixed reference time for the whole
    sweep.

    This is the single, canonical implementation of the event sweep used
    by every full-enumeration and benchmark script (previously
    duplicated, with drifting minor differences, across 11_, 11b_, 11c_,
    11d_, and 17_; centralized here so a fix in one place reaches every
    caller). handover_cost here is the matching-level tie-breaking bonus
    of match_weather_aware (Eq. obj_step); it does NOT, by itself, apply
    any real time cost to delivered key -- see evaluate_segments for the
    actual acquisition-time accounting.

    `feasible_baseline` (only meaningful when use_matching=False) selects
    schedule_baseline_feasible (ALG-0-feasible) instead of schedule_baseline
    (ALG-0) for the per-step station-satellite assignment, so the resulting
    segments are conflict-free and can be fed into ALG-2's pair-key
    allocation on the same footing as ALG-1-blind/ALG-1-aware.
    """
    open_by_station = defaultdict(dict)
    prev = None
    cur_assignment = {}
    segments = []
    last_t = events[0][0]

    for t, typ, station, sat_id, elev in events:
        if t > last_t:
            segments.append((last_t, t, cur_assignment))
        if typ == 1:
            open_by_station[station][sat_id] = elev
        else:
            open_by_station[station].pop(sat_id, None)

        visibility = {s: [{"sat_id": sid, "elev_deg": e} for sid, e in sats.items()]
                     for s, sats in open_by_station.items()}
        if use_matching:
            weights = {(s, sid): weight_of(t, s, sid, e)
                      for s, sats in open_by_station.items() for sid, e in sats.items()}
            cur_assignment = match_weather_aware(visibility, weights, prev=prev,
                                                 handover_cost=handover_cost)
        elif feasible_baseline:
            cur_assignment = schedule_baseline_feasible(visibility, prev=prev)
        else:
            cur_assignment = schedule_baseline(visibility, prev=prev)
        prev = cur_assignment
        last_t = t

    return segments


def _segments_with_handover_cost(segments, handover_seconds):
    """Shared, single-source-of-truth handover-cost accounting for both
    evaluate_segments (ALG-0/1) and build_matched_pass_rows (ALG-2's pass
    table), so the two can never again drift into inconsistent
    definitions of "handover cost" (Task 13, 07-5: unify the pipeline
    that feeds all three algorithm groups instead of patching each one
    separately).

    THIS FUNCTION REPLACES A SECOND REAL BUG (found and fixed 2026-07-23,
    while evaluating Task 13's process concern): the first handover-cost
    fix (2026-07-22) deducted `handover_seconds` from delivered key on a
    real handover, but only from the SINGLE segment immediately following
    it, clamped to that segment's own duration -- any acquisition time
    left over once that segment ended was silently dropped, never carried
    into the next segment. Since sweep_segments cuts a new segment at
    EVERY rise/set event anywhere in the whole 8-station network, not
    just at this station's own handovers, segments are typically far
    shorter than a real 20s acquisition delay (median segment duration is
    3.3s, Chapter 8's hold-duration benchmark): measured directly, 91.1%
    of real handovers have their true 20s acquisition window span MORE
    than one segment, so the old code was charging an average of ~4.7s
    per handover instead of the intended fixed 20s -- a ~2.7x
    undercount, not a rounding-level discrepancy.

    Fix: after a real handover, a fixed `handover_seconds` acquisition
    budget is consumed across as many consecutive same-satellite segments
    as it takes to exhaust it (not clamped to the first segment alone),
    matching the physical reality that a real acquisition delay does not
    respect segment boundaries introduced by unrelated events elsewhere
    in the network.

    Yields
    ------
    (station, t_start, t_end, sat_id, effective_duration_s, lost_s, is_handover_start)
        One tuple per (station, segment) pair with sat_id not None,
        exactly mirroring the original per-segment, per-station iteration
        order of evaluate_segments/build_matched_pass_rows, so callers can
        drop in this generator without changing any other logic.
        `is_handover_start` is True only for the first segment of a real
        handover's acquisition run (used to count n_handovers exactly
        once per real transition, not once per segment it happens to
        span). Idle segments (sat_id is None) are silently skipped, and
        -- matching the original code's exact behavior -- do NOT reset a
        station's "previous satellite" memory, so a handover charged
        after an idle gap is still treated as a real handover, not a free
        fresh start.
    """
    station_runs = defaultdict(list)
    for t_start, t_end, assignment in segments:
        for station, sat_id in assignment.items():
            if sat_id is None:
                continue
            station_runs[station].append((t_start, t_end, sat_id))

    for station, seq in station_runs.items():
        prev_sat = None
        i = 0
        n = len(seq)
        while i < n:
            t_start, t_end, sat_id = seq[i]
            is_handover = prev_sat is not None and prev_sat != sat_id
            if is_handover and handover_seconds > 0:
                budget = handover_seconds
                j = i
                while j < n and budget > 0:
                    t_start_j, t_end_j, sat_j = seq[j]
                    if sat_j != sat_id:
                        break
                    duration_j = (t_end_j - t_start_j).total_seconds()
                    lost_j = min(budget, duration_j)
                    budget -= lost_j
                    yield (station, t_start_j, t_end_j, sat_j,
                           duration_j - lost_j, lost_j, j == i)
                    j += 1
                prev_sat = sat_id
                i = j
                continue
            else:
                duration_s = (t_end - t_start).total_seconds()
                yield station, t_start, t_end, sat_id, duration_s, 0.0, is_handover
            prev_sat = sat_id
            i += 1


def _find_pass_for_segment(passes_by_station_sat, station, sat_id, t_start, t_end):
    """Return the specific pass dict (from possibly several sharing the
    same (station, sat_id) key within the enumerated window) whose
    [t_rise, t_set] window contains this segment, or None if none match.

    Bug fix (Task 17, 07-5, 2026-08-04): a satellite can pass over the
    same station more than once within a single enumeration window (real
    orbital period ~95 min allows up to ~15 passes/day; measured directly
    against the real 24h/40-deg-mask headline configuration: 43% of
    unique (station, sat_id) keys collide, 61% of all passes belong to a
    colliding group). A flat dict keyed only by (station, sat_id) --
    elev_lookup = {(p['station'], p['sat_id']): p['max_elev_deg'] for p in
    all_passes} -- silently keeps only the LAST pass written for a
    colliding key, so a segment belonging to an earlier pass of the same
    satellite/station pair could be evaluated with a different pass's
    elevation entirely (observed collision example: 54.4 deg vs 44.9 deg
    for the same city/satellite on the same day). build_matched_pass_rows
    was already immune to this (it iterates all_passes directly and reads
    each pass's own max_elev_deg), but evaluate_segments used the flat
    elev_lookup and was not. Both now resolve the correct pass via this
    shared, time-containment lookup instead.

    Measured impact on the actual 620-day headline schedules (sample day,
    all three: ALG-0-feasible/ALG-1-blind/ALG-1-aware): raw network key
    shifts +0.26% to +0.30% (the two-directional elevation errors mostly
    cancel in aggregate); the fair pair-key comparison Chapter 8 reports
    was already unaffected (build_matched_pass_rows never used
    elev_lookup), confirmed by a shift of only -0.04 and -0.007
    percentage points on the fair matching-gain and weather-info-gain
    figures respectively -- inside rounding noise, no full 620-day rerun
    needed for this fix alone.
    """
    for p in passes_by_station_sat.get((station, sat_id), ()):
        if p["t_rise"] <= t_start and t_end <= p["t_set"]:
            return p
    return None


def evaluate_segments(segments, weight_fn, passes_by_station_sat, local_hour_fn, handover_seconds=0.0):
    """Total network key (bits) delivered by a fixed segment schedule
    (the output of sweep_segments), evaluated against one weight
    function, with a physically real acquisition-time cost.

    Handover cost is charged via _segments_with_handover_cost, which
    carries a real handover's full acquisition-time budget across as many
    consecutive segments as it takes to exhaust it (Task 13 fix,
    2026-07-23) rather than clamping it to the single segment immediately
    following the handover.

    Parameters
    ----------
    segments : list[(datetime, datetime, dict[str, str|None])]
        Output of sweep_segments.
    weight_fn(station, elev_deg, local_hour) -> float
        SKR in kbps for that station/satellite/time.
    passes_by_station_sat : dict[(str, str), list[dict]]
        (station, sat_id) -> list of raw passes sharing that key (from
        pass_analysis.extract_passes, each with 't_rise', 't_set',
        'max_elev_deg'). Build with:
            passes_by_station_sat = defaultdict(list)
            for p in all_passes:
                passes_by_station_sat[(p['station'], p['sat_id'])].append(p)
        Each segment's elevation is resolved to the SPECIFIC pass
        containing that segment's time window via
        _find_pass_for_segment, not a flat per-(station, sat_id) value,
        so a satellite passing the same station more than once in the
        enumerated window is not silently mis-attributed (Task 17).
    local_hour_fn(datetime, station) -> float
        Converts a UTC timestamp to that station's local hour.
    handover_seconds : float
        Real acquisition/re-tracking delay charged on every handover.
        0.0 reproduces the free-handover behavior exactly, for direct
        comparison.

    Returns
    -------
    total_bits, per_station_bits, n_handovers, bits_lost_to_handovers
    """
    total_bits = 0.0
    per_station_bits = defaultdict(float)
    n_handovers = 0
    bits_lost_to_handovers = 0.0

    for station, t_start, t_end, sat_id, eff_dur, lost_s, is_handover_start in \
            _segments_with_handover_cost(segments, handover_seconds):
        if is_handover_start:
            n_handovers += 1

        p = _find_pass_for_segment(passes_by_station_sat, station, sat_id, t_start, t_end)
        if p is None:
            continue
        elev = p["max_elev_deg"]
        local_hour = local_hour_fn(t_start, station)
        skr_kbps = weight_fn(station, elev, local_hour)

        if lost_s > 0:
            bits_lost_to_handovers += skr_kbps * 1e3 * lost_s
        bits = skr_kbps * 1e3 * eff_dur
        total_bits += bits
        per_station_bits[station] += bits

    return total_bits, per_station_bits, n_handovers, bits_lost_to_handovers


def build_matched_pass_rows(all_passes, segments, weight_fn, handover_seconds=0.0):
    """Build ALG-2's input pass table from the MATCHED schedule's segments,
    crediting each station only for the time it actually held a satellite
    under ALG-1's exclusivity constraint, instead of the raw, unconstrained
    `all_passes` list (every pass a station can physically see, at full
    nominal duration, regardless of whether another station won that same
    satellite at the same time).

    Every prior version of this pipeline (11d_algorithm_comparison_fullenum.py,
    17_all_algorithms_benchmark.py) built ALG-2's pass table directly from
    `all_passes`, ignoring the matched `segments_alg1_aware` it had already
    computed. Since ~65% of ALG-0's own scheduled time involves 2-3
    stations claiming the same satellite simultaneously (an impossibility
    under Eq. c_head_s, one satellite serves at most one station), feeding
    ALG-2 the same unconstrained pass list let it credit "phantom" key to
    stations that never actually won the satellite under any constraint-
    respecting schedule. This function fixes that by deriving each pass's
    usable duration directly from the matched segments, and dropping
    passes a station never actually won (contributing zero usable key).

    Handover cost is charged via the same _segments_with_handover_cost
    helper evaluate_segments uses for ALG-0/ALG-1, so all three algorithm
    groups are held to one, single-source-of-truth definition of
    "handover cost" that cannot drift apart again (Task 13, 07-5): a real
    handover's full acquisition-time budget is carried across as many
    consecutive same-satellite segments as it takes to exhaust it, not
    clamped to the single segment immediately following the handover
    (2026-07-23 fix -- see _segments_with_handover_cost's docstring for
    why the single-segment clamp undercounted handover cost by ~2.7x).

    Parameters
    ----------
    all_passes : list[dict]
        Raw passes from pass_analysis.extract_passes: each with 'station',
        'sat_id', 't_rise', 't_set', 'max_elev_deg', 'local_hour_peak'.
    segments : list[(datetime, datetime, dict[str, str | None])]
        Output of sweep_segments(..., use_matching=True, ...) -- the
        matched schedule (e.g. ALG-1-aware's segments_alg1_aware).
    weight_fn : callable(station, elev_deg, local_hour) -> SKR_kbps
        Same weight function used elsewhere in the day's evaluation.
    handover_seconds : float
        Real acquisition/re-tracking delay charged on every handover,
        identical in meaning to evaluate_segments' parameter of the same
        name. 0.0 reproduces the free-handover behavior exactly.

    Returns
    -------
    list[dict]
        [{"pass_id": str, "station": str, "sat_id": str, "key_bits": float,
          "t": datetime}, ...], one row per pass the station actually won
        for at least part of its duration (key_bits reflects the ACTUAL
        matched duration net of handover cost, not the full nominal
        rise-to-set window).
    """
    passes_by_station_sat = defaultdict(list)
    for p in all_passes:
        passes_by_station_sat[(p["station"], p["sat_id"])].append(p)

    usage_duration_s = defaultdict(float)
    for station, t_start, t_end, sat_id, eff_dur, lost_s, is_handover_start in \
            _segments_with_handover_cost(segments, handover_seconds):
        if eff_dur <= 0.0:
            continue
        p = _find_pass_for_segment(passes_by_station_sat, station, sat_id, t_start, t_end)
        if p is not None:
            pass_id = f"{p['sat_id']}_{p['station']}_{p['t_rise'].isoformat()}"
            usage_duration_s[pass_id] += eff_dur

    pass_rows = []
    for p in all_passes:
        pass_id = f"{p['sat_id']}_{p['station']}_{p['t_rise'].isoformat()}"
        actual_duration_s = usage_duration_s.get(pass_id, 0.0)
        if actual_duration_s <= 0.0:
            continue
        skr_kbps = weight_fn(p["station"], p["max_elev_deg"], p["local_hour_peak"])
        pass_rows.append({
            "pass_id": pass_id,
            "station": p["station"],
            "sat_id": p["sat_id"],
            "key_bits": skr_kbps * 1e3 * actual_duration_s,
            "t": p["t_rise"],
        })
    return pass_rows


def pair_key_totals(alloc, passes):
    """Compute each pair's usable key K_q = min(side-A total, side-B
    total) under the trusted-relay model (Eq. pair_key in the paper's
    Problem Formulation): the satellite holds both stations' keys and
    broadcasts their bitwise XOR, so a pair can only use as much key as
    its WORSE-served side received.

    Parameters
    ----------
    alloc : list[dict]
        [{"pass_id": str, "pair": (str, str)}, ...] as returned by
        schedule_pairs_greedy / schedule_pairs_ilp.
    passes : list[dict]
        [{"pass_id": str, "station": str, "key_bits": float, ...}, ...].

    Returns
    -------
    dict[(str, str), float]
        pair -> K_q (bits).
    """
    key_bits_by_pass = {p["pass_id"]: p["key_bits"] for p in passes}
    station_by_pass = {p["pass_id"]: p["station"] for p in passes}

    side_totals = {}
    pairs_seen = set()
    for a in alloc:
        pair = a["pair"]
        pairs_seen.add(pair)
        pid = a["pass_id"]
        station = station_by_pass[pid]
        bits = key_bits_by_pass[pid]
        side_totals[(pair, station)] = side_totals.get((pair, station), 0.0) + bits

    totals = {}
    for pair in pairs_seen:
        A, B = pair
        a_bits = side_totals.get((pair, A), 0.0)
        b_bits = side_totals.get((pair, B), 0.0)
        totals[pair] = min(a_bits, b_bits)
    return totals


def schedule_pairs_greedy(passes, pairs, demands=None):
    """ALG-2 (greedy): allocate each pass to the eligible city pair it
    helps most, one pass at a time (Eq. obj_pairs, throughput-oriented
    variant: max sum_q K_q).

    A pure "marginal gain in current K_q" rule is degenerate at a cold
    start: min(x, 0) = 0 for any x, so every candidate looks equally
    useless until BOTH sides of a pair have received at least one pass.
    Instead, passes are processed largest-key-bits first, and each pass is
    assigned to the eligible pair (station in pair) with the largest
    DEFICIT -- the other side's current total minus this station's
    current total -- which is exactly the pair that benefits most from
    more of this station's key, and naturally balances both sides of each
    pair toward a higher min(). Pairs whose demand is already met are
    skipped in favor of pairs still below their `demands` target, when
    both kinds of eligible pair are available for a given pass.

    Parameters
    ----------
    passes : list[dict]
        [{"pass_id": str, "station": str, "key_bits": float, ...}, ...].
    pairs : list[(str, str)]
        Candidate city pairs.
    demands : dict[(str, str), float] | None
        Optional per-pair key demand (bits), used only to break ties
        toward pairs not yet meeting their target.

    Returns
    -------
    list[dict]
        [{"pass_id": str, "pair": (str, str)}, ...].
    """
    demands = demands or {}
    station_pairs = {}
    for pair in pairs:
        for station in pair:
            station_pairs.setdefault(station, []).append(pair)

    side_totals = {(pair, station): 0.0 for pair in pairs for station in pair}

    def current_k(pair):
        A, B = pair
        return min(side_totals[(pair, A)], side_totals[(pair, B)])

    alloc = []
    for p in sorted(passes, key=lambda p: -p["key_bits"]):
        station = p["station"]
        candidates = station_pairs.get(station, [])
        if not candidates:
            continue

        unmet = [pair for pair in candidates
                if current_k(pair) < demands.get(pair, float("inf"))]
        eligible = unmet if unmet else candidates

        def deficit(pair):
            A, B = pair
            other = B if station == A else A
            return side_totals[(pair, other)] - side_totals[(pair, station)]

        best_pair = max(eligible, key=deficit)
        side_totals[(best_pair, station)] += p["key_bits"]
        alloc.append({"pass_id": p["pass_id"], "pair": best_pair})

    return alloc


def schedule_pairs_ilp(passes, pairs, demands=None, time_limit_s=None, mip_gap=None):
    """ALG-2 (optimal): MILP formulation of pass-to-pair allocation,
    maximizing total pair key sum_q K_q with K_q = min(side-A, side-B)
    linearized as K_q <= side-A and K_q <= side-B (Eq. obj_pairs,
    throughput-oriented variant). Solved with scipy.optimize.milp (HiGHS),
    avoiding a pulp/CBC dependency not otherwise used in this project.

    `demands` is accepted for API symmetry with schedule_pairs_greedy but
    is not a hard constraint here -- Eq. obj_pairs maximizes total pair
    key unconditionally; per-pair demand-driven power-split decisions are
    handled separately in modules/sikd_powersplit.py (Task 8-9).

    A full day's pass set (hundreds of passes x up to 7 eligible pairs each)
    is a LARGE binary MILP; HiGHS's branch-and-bound can take far longer
    than the greedy heuristic to prove optimality (benchmarked directly:
    root-node reduced-cost fixing alone exceeded 15 minutes on one real
    24h/8-station/40deg-mask instance without converging, M5c peer review
    07/2026). time_limit_s/mip_gap let a caller trade proof of optimality
    for a bounded-time run, returning the best INCUMBENT found (HiGHS
    status 1, "time/iteration limit reached") rather than only a status-0
    proven-optimal solution -- this is what
    scripts/15_alg2_optimality_benchmark.py uses.

    Parameters
    ----------
    passes : list[dict]
        [{"pass_id": str, "station": str, "key_bits": float, ...}, ...].
    pairs : list[(str, str)]
        Candidate city pairs.
    demands : dict[(str, str), float] | None
        Unused (kept for API symmetry with schedule_pairs_greedy).
    time_limit_s : float | None
        Wall-clock budget passed to HiGHS. None = no limit (may run for a
        very long time on a full day's pass set; see note above).
    mip_gap : float | None
        Relative optimality-gap termination criterion passed to HiGHS
        (`mip_rel_gap`); stop early once the proven bound is within this
        fraction of the incumbent, even before time_limit_s elapses.

    Returns
    -------
    (list[dict], dict)
        alloc: [{"pass_id": str, "pair": (str, str)}, ...] -- the best
            allocation found (empty if none feasible or no pass eligible).
        info: {"status": int, "proven_optimal": bool, "mip_gap": float|None,
            "mip_dual_bound": float|None, "node_count": int|None} -- status
            follows scipy.optimize.milp's convention (0=optimal, 1=time/
            iteration limit reached, 2=infeasible, 3=unbounded).
    """
    eligible = []
    for p in passes:
        station = p["station"]
        for pair in pairs:
            if station in pair:
                eligible.append((p["pass_id"], pair, station, p["key_bits"]))

    if not eligible:
        return [], {"status": None, "proven_optimal": False, "mip_gap": None,
                    "mip_dual_bound": None, "node_count": None}

    y_index = {(pass_id, pair): i for i, (pass_id, pair, _, _) in enumerate(eligible)}
    n_y = len(eligible)
    k_index = {pair: n_y + i for i, pair in enumerate(pairs)}
    n_vars = n_y + len(pairs)

    c = np.zeros(n_vars)
    for pair in pairs:
        c[k_index[pair]] = -1.0  # maximize sum K_q -> minimize -sum K_q

    integrality = np.zeros(n_vars)
    integrality[:n_y] = 1
    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)
    ub[n_y:] = np.inf

    constraints = []

    passes_seen = {}
    for pass_id, pair, station, key_bits in eligible:
        passes_seen.setdefault(pass_id, []).append(y_index[(pass_id, pair)])
    for pass_id, cols in passes_seen.items():
        row = np.zeros(n_vars)
        row[cols] = 1.0
        constraints.append(LinearConstraint(row, -np.inf, 1.0))

    for pair in pairs:
        A, B = pair
        for side_station in (A, B):
            row = np.zeros(n_vars)
            row[k_index[pair]] = 1.0
            for pass_id, pr, station, key_bits in eligible:
                if pr == pair and station == side_station:
                    row[y_index[(pass_id, pair)]] -= key_bits
            constraints.append(LinearConstraint(row, -np.inf, 0.0))

    options = {}
    if time_limit_s is not None:
        options["time_limit"] = time_limit_s
    if mip_gap is not None:
        options["mip_rel_gap"] = mip_gap

    res = milp(c, constraints=constraints, integrality=integrality,
              bounds=Bounds(lb, ub), options=options or None)

    alloc = []
    # status 0 = proven optimal; status 1 = time/iteration limit reached but
    # HiGHS still returns the best incumbent it found in res.x (not None
    # unless truly no feasible solution was found in time).
    if res.status in (0, 1) and res.x is not None:
        x = res.x
        for pass_id, pair, station, key_bits in eligible:
            if x[y_index[(pass_id, pair)]] > 0.5:
                alloc.append({"pass_id": pass_id, "pair": pair})

    info = {
        "status": res.status,
        "proven_optimal": bool(res.status == 0),
        "mip_gap": getattr(res, "mip_gap", None),
        "mip_dual_bound": getattr(res, "mip_dual_bound", None),
        "node_count": getattr(res, "mip_node_count", None),
    }
    return alloc, info


def schedule_pairs_greedy_maxmin(passes, pairs, demands=None):
    """ALG-2 (fairness-oriented greedy): max-min variant of
    schedule_pairs_greedy (Eq. obj_pairs's fairness-oriented alternative:
    max min_q K_q, instead of max sum_q K_q).

    schedule_pairs_greedy always assigns each pass to whichever eligible
    pair gives the largest marginal gain in K_q -- a throughput-maximizing
    rule that can abandon already-poor pairs in favor of pairs with bigger
    absolute gains. This variant instead always tries to help the
    CURRENTLY WORST-OFF pair first (standard water-filling heuristic),
    raising the floor at the cost of a lower total sum in general.

    Added after the Task 14 Monte Carlo comparison found min-pair key was
    exactly 0 in 83-88% of draws under throughput-max ALG-2: a single hub
    station (in 7 of 28 pairs) having a fully-clouded real day zeroes
    every pair through it. That is a genuine physical limit -- no
    algorithm can deliver key to a station with zero real channel
    capacity that day -- so this variant cannot always raise the floor
    above zero, but it never does WORSE on the floor than the
    throughput-max variant when there IS spare capacity to redistribute.

    Parameters
    ----------
    passes : list[dict]
        [{"pass_id": str, "station": str, "key_bits": float, ...}, ...].
    pairs : list[(str, str)]
        Candidate city pairs.
    demands : dict[(str, str), float] | None
        Unused (kept for API symmetry with schedule_pairs_greedy).

    Returns
    -------
    list[dict]
        [{"pass_id": str, "pair": (str, str)}, ...].
    """
    side_totals = {(pair, station): 0.0 for pair in pairs for station in pair}
    passes_by_station = defaultdict(list)
    for p in passes:
        passes_by_station[p["station"]].append(p)

    def current_k(pair):
        A, B = pair
        return min(side_totals[(pair, A)], side_totals[(pair, B)])

    alloc = []
    active_pairs = set(pairs)

    while active_pairs:
        worst_pair = min(active_pairs, key=current_k)
        A, B = worst_pair

        # A pair is "capped" when one side's pool is permanently empty (no
        # more passes will ever arrive for it) AND the other side already
        # meets or exceeds that fixed value -- further assignment there is
        # wasted (min() is stuck at the fixed side), so free those passes
        # for pairs that can still improve. Cold-start note: raw marginal
        # gain in min(A,B) is degenerate at 0 whenever one side is still
        # empty (min(x,0)=0 for any x), so capped-detection -- not gain --
        # is what must decide when to stop, not "gain <= 0" (that was the
        # bug caught during testing: it discarded every pair on the very
        # first iteration, before either side had received anything).
        capped = False
        for station in (A, B):
            other = B if station == A else A
            if not passes_by_station.get(other) and \
               side_totals[(worst_pair, station)] >= side_totals[(worst_pair, other)]:
                capped = True
                break
        if capped:
            active_pairs.discard(worst_pair)
            continue

        # Among the sides with passes remaining, help whichever is
        # currently furthest BEHIND (deficit) -- this is what actually
        # drives progress toward a higher min(), including from a cold
        # start where both sides are still at 0.
        best_deficit = None
        best_pass = None
        best_station = None
        for station in (A, B):
            pool = passes_by_station.get(station)
            if not pool:
                continue
            other = B if station == A else A
            deficit = side_totals[(worst_pair, other)] - side_totals[(worst_pair, station)]
            if best_deficit is None or deficit > best_deficit:
                best_deficit = deficit
                best_station = station
                best_pass = max(pool, key=lambda p: p["key_bits"])

        if best_pass is None:
            active_pairs.discard(worst_pair)
            continue

        side_totals[(worst_pair, best_station)] += best_pass["key_bits"]
        alloc.append({"pass_id": best_pass["pass_id"], "pair": worst_pair})
        passes_by_station[best_station].remove(best_pass)

    return alloc
