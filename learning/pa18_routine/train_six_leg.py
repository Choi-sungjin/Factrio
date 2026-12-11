"""Learn an endpoint interpolation action for each leg on the PA18 offline model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from itertools import product
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROUTINE = ("st", "dr", "fr", "dr", "st", "fr", "st")
DT = .01  # Sampling interval of the runtime's predicted_paths().
TICK = 2. * np.pi / 4096
FAIL_REWARD = -1000.


def score_trace(trace, start, goal):
    """Arrival, intermediate holds and variation of central joint-space speed."""
    steps = np.diff(trace, axis=0)
    speed = np.max(abs(steps), axis=1) / DT
    distance = np.cumsum(np.linalg.norm(steps, axis=1))
    error = np.max(abs(trace[1:]-goal), axis=1)
    if not np.isfinite(trace).all() or error[-1] > 1e-8 or distance[-1] < 1e-6:
        raise ValueError("The simulated leg did not reach its target.")
    moving = np.flatnonzero((error > np.deg2rad(5)) | (speed >= .03))
    # Include the settling observation window, extending the stationary endpoint
    # when the final delay leaves fewer than 150 ms in the sampled trace.
    settled = (moving[-1]+2)*DT+.15 if len(moving) else .15
    outside_start = np.max(abs(trace[1:]-start), axis=1) > np.deg2rad(5)
    inside_leg = outside_start & (error > np.deg2rad(5))
    edges = np.flatnonzero(np.diff(np.r_[False, (speed < .03) & inside_leg, False]))
    holds = (edges[1::2]-edges[::2])*DT
    holds = holds[holds >= .15]
    mid = speed[(distance >= .35*distance[-1]) & (distance <= .65*distance[-1])]
    if len(mid) < 2 or np.mean(mid) < 1e-6:
        raise ValueError("Insufficient motion in the middle of the leg.")
    return settled, len(holds), float(holds.sum()), float(np.std(mid)/np.mean(mid))


def start_samples(pose, count, rng):
    from st_return.planner import collision_check

    # Stationary reference and measured position can differ at the encoder.
    # Reject unsafe *initial states* before offering the same scenario to a policy.
    clear = collision_check()
    if not clear(pose):
        raise ValueError("The nominal starting pose is outside the collision model.")
    samples = []
    rejected = 0
    while len(samples) < count:
        if rejected > 500*count:
            raise ValueError("Unable to sample a valid starting pose.")
        reference = pose + TICK*rng.integers(-1, 2, size=4)
        measured = reference + TICK*rng.integers(-3, 4, size=4)
        if clear(reference) and clear(measured):
            samples.append((reference, measured))
        else:
            rejected += 1
    return samples, rejected


def evaluate(source, dest, state, action, goal):
    from st_return.planner import predicted_paths
    from st_return.routine_path import plan_leg

    reference, measured = state
    try:
        path = plan_leg(source, dest, reference, measured, action, lambda: None)
        t, q, _, _ = path
        if (not np.allclose(q[0], reference, rtol=0, atol=1e-8)
                or not np.allclose(q[-1], goal, rtol=0, atol=1e-8)):
            raise ValueError("Command endpoints do not match the requested leg.")
        traces = [score_trace(trace, measured, goal)
                  for trace in predicted_paths(*path, measured)]
        settled, stops, stopped_s, cv = np.max(traces, axis=0)
        score = 100. - max(float(t[-1]), settled) - 4*stops - 2*stopped_s - 2*cv
        return dict(valid=True, reward=round(score, 6), command_s=round(float(t[-1]), 6),
                    settled_s=round(settled, 4), stops=int(stops),
                    stopped_s=round(stopped_s, 4), mid_speed_cv=round(cv, 6))
    except ValueError as exc:
        return dict(valid=False, reward=FAIL_REWARD, reason=str(exc))


def train_leg(job):
    runtime, source, dest, seed, test_seed, extra_episodes, test_count = job
    sys.path.insert(0, runtime)
    from st_return.routine_path import candidates, poses
    from st_return.planner import collision_check

    positions = poses()
    start, goal = positions[source], positions[dest]
    actions = candidates(source, dest)
    if not actions:
        raise ValueError(f"No actions for {source} → {dest}")
    # Keep exploration and held-out tests reproducible and independent.
    explore, train_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    test_rng = np.random.default_rng(test_seed)
    scenarios, rejected = start_samples(start, 1+extra_episodes, train_rng)
    # Compare every candidate at the same nominal and perturbed starts before
    # allocating the remaining exploration budget by observed reward.
    states = [(start, start)]*len(actions) + [scenarios[0]]*len(actions) + scenarios[1:]
    history = []
    values = np.zeros(len(actions))
    visits = np.zeros(len(actions), dtype=int)
    initial_order = np.concatenate([explore.permutation(len(actions)) for _ in range(2)])
    for episode, state in enumerate(states):
        if episode < len(initial_order):
            idx = initial_order[episode]
        else:
            # UCB chooses actions with the highest learned value plus exploration bonus.
            idx = np.argmax(values + np.sqrt(2*np.log(episode+1)/visits))
        sample = evaluate(source, dest, state, actions[idx], goal)
        visits[idx] += 1
        values[idx] += (sample["reward"]-values[idx])/visits[idx]
        history.append(dict(episode=episode+1, action=int(idx), **sample))
    # Challenge learned candidates at the encoder envelope's corners. Only a
    # geometrically valid initial condition constitutes a planning scenario.
    corners = []
    clear = collision_check()
    for signs in product((-1., 1.), repeat=4):
        step = TICK*np.asarray(signs)
        ref, measured = start+step, start+4*step
        if clear(ref) and clear(measured):
            corners.append((ref, measured))
    order = np.argsort(-values, kind="stable")
    stress = []
    selected = order[0]
    qualified = False
    for idx in order:
        if any(not row["valid"] for row in history if row["action"] == idx):
            continue
        trials = []
        for state in corners:
            trial = evaluate(source, dest, state, actions[idx], goal)
            trials.append(trial)
            if not trial["valid"] or trial["stops"]:
                break
        qualified = bool(trials) and all(s["valid"] and s["stops"] == 0 for s in trials)
        stress.append(dict(action=int(idx), qualified=qualified, trials=trials))
        if qualified:
            selected = idx
            break
    tested, test_rejected = start_samples(start, test_count, test_rng)
    # Validation is used only to accept or reject the selected action.
    results = [evaluate(source, dest, state, actions[selected], goal)
               for state in [(start, start), *tested]]
    accepted = qualified and all(r["valid"] and r["stops"] == 0 for r in results)
    return dict(leg=f"{source}_{dest}", accepted=accepted, action=actions[selected],
                index=int(selected), mean_reward=round(float(values[selected]), 6),
                candidates=actions, counts=visits.tolist(), values=values.round(6).tolist(),
                invalid_start_draws=dict(training=rejected, validation=test_rejected),
                history=history, stress=stress, safe_corners=len(corners), validation=results)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
        candidate = Path(temp.name)
    candidate.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="install-pa18-arm.sh --build-only output")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--validation-seed", type=int, default=2028)
    parser.add_argument("--episodes", type=int, default=12, help="additional UCB learning episodes per leg")
    parser.add_argument("--validation", type=int, default=8, help="held-out perturbed starts per leg")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"run/six_leg")
    args = parser.parse_args()
    if min(args.episodes, args.validation, args.workers) < 1 or min(args.seed, args.validation_seed) < 0:
        parser.error("positive episodes, validation and workers and a nonnegative seed are required")
    runtime = args.runtime.resolve()
    if not (runtime/"st_return/routine_path.py").is_file():
        parser.error(f"build the six-leg planner into {runtime} first")
    leg_seeds = np.random.SeedSequence(args.seed).generate_state(len(ROUTINE)-1)
    test_seeds = np.random.SeedSequence([args.validation_seed, 1]).generate_state(len(ROUTINE)-1)
    jobs = [(str(runtime), source, dest, int(seed), int(test_seed), args.episodes, args.validation)
            for (source, dest), seed, test_seed in zip(zip(ROUTINE, ROUTINE[1:]), leg_seeds, test_seeds)]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        legs = []
        for leg in pool.map(train_leg, jobs):
            legs.append(leg)
            print(f"{leg['leg']} accepted={leg['accepted']} reward={leg['mean_reward']:.3f}", flush=True)
    report = dict(seed=args.seed, validation_seed=args.validation_seed, episodes=args.episodes,
                  held_out=args.validation,
                  routine=list(ROUTINE), legs=legs, accepted=all(leg["accepted"] for leg in legs))
    write_json(args.out/"training.json", report)
    if not report["accepted"]:
        (args.out/"routine_policy.json").unlink(missing_ok=True)
        raise SystemExit("At least one leg failed validation. No policy published.")
    policy = dict(version=1, routine=list(ROUTINE), training={"method":"UCB1", "seed":args.seed,
                  "validation_seed":args.validation_seed,
                  "extra_episodes_per_leg":args.episodes, "held_out_per_leg":args.validation},
                  legs={leg["leg"]:dict(action=leg["action"], reward=leg["mean_reward"]) for leg in legs})
    write_json(args.out/"routine_policy.json", policy)
    print(args.out/"routine_policy.json", flush=True)


if __name__ == "__main__":
    main()
