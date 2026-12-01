"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queued work and arrival rate, not CPU.

    * arrival rate ≈ tasks served this second + queue growth per second since the last decision
      (smoothed), so the pool tracks demand rather than CPU, which stays low for IO-bound work;
    * 20 % headroom on that rate, plus enough extra workers to drain the current backlog in ~5 s;
    * starting workers are counted in `current` (ready + starting), so they are not requested twice;
    * scale-down only to the highest recommendation of the last 10 s, so a short dip does not
      throw away workers that would cost another cold start to bring back.
    """
    headroom, drain_s, down_window, alpha = 1.2, 5.0, 10, 0.6
    cap = max(obs.capacity, 1e-9)
    prev_w = mem.get("prev_w", 0)
    lam_now = obs.running + max(0.0, (obs.waiting - prev_w) / DECIDE_EVERY)
    lam = alpha * lam_now + (1 - alpha) * mem.get("lam", lam_now)
    mem["lam"], mem["prev_w"] = lam, obs.waiting
    desired = math.ceil(lam * headroom / cap + obs.waiting / (cap * drain_s))
    current = obs.ready + obs.starting
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= down_window]
    if desired < current:
        desired = min(max(d for _, d in hist), current)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
