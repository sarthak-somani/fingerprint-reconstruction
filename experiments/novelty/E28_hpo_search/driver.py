"""E28's stages on the GPUs of one SLURM job: one task per GPU at a time, everything resumable.

Usage (via job.sh):  python experiments/novelty/E28_hpo_search/driver.py [--max-stage N] [--dry-run]
Stage 1  the 25k screen: every trial of trials.json trained (v2) and scored on v3 val with the fixed sampler;
         in the same pool, stage 0: the sampler grid on the existing E02 / E07 checkpoints (base_E02, base_E07).
         -> stage1.csv, promoted.json (rules.promote)
Stage 2  the promoted trials at 100k steps, each with the full sampler grid -> finalists.csv, selected.json
Stage 3  the winner with the confirmation seeds and the runner-up with the first one, scored on val
Stage 4  v3 test, once: the winner's seeds; and base_E02 / base_E07 (3 training seeds each, E27's checkpoints)
         if the grid chose a sampler other than E09's / E22's. Then analysis.py.
A task is a list of commands run one after another on one GPU; it is skipped when its result exists.
Tasks are claimed with a file in checkpoints/_claims/, so a second job running this driver shares the work
instead of repeating it. promoted.json and selected.json are written once and then only read.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import pandas as pd

from experiments.novelty.E28_hpo_search import rules, space

PY = sys.executable
HERE = space.HERE
P = space.PARAMS
CLAIMS = HERE / "checkpoints" / "_claims"
JOB = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
SCREEN, FULL = P["budgets"]["screen_steps"], P["budgets"]["full_steps"]
BASES = ("base_E02", "base_E07")
PROMOTED_JSON, SELECTED_JSON = HERE / "promoted.json", HERE / "selected.json"
LOCK = threading.Lock()


def script(name: str, *args: str) -> list[str]:
    return [PY, str(HERE / name), *args]


def prune(run: str):
    """A step that deletes a run's intermediate step_*.pt files (keeps the final one and last.pt)."""
    def step() -> int:
        folder = space.checkpoint(run).parent
        for path in sorted(folder.glob("step_*.pt"))[:-1]:
            path.unlink()
        return 0
    return step


def train_steps(run: str) -> list:
    return [] if space.trained(run) else [("v2", script("train.py", "--run", run)), prune(run)]


# ---------------------------------------------------------------- tasks of each stage: (label, steps, done)
def stage1_tasks() -> list[tuple]:
    fixed = P["sampler"]["fixed"]
    screen = [(run, train_steps(run) + [("v3", script("score_val.py", "--run", run))],
               lambda run=run: space.score_file(run, fixed).exists())
              for run in (space.run_name(t, SCREEN) for t in space.all_trials())]
    bases = [(b, [("v3", script("score_val.py", "--run", b, "--samplers", "full"))],
              lambda b=b: space.selected_sampler_file(b).exists()) for b in BASES]
    n_ref = len([t for t in space.all_trials() if t.startswith("ref_")])
    return screen[:n_ref] + bases + screen[n_ref:]


def stage2_tasks(promoted: list[str]) -> list[tuple]:
    return [(run, train_steps(run) + [("v3", script("score_val.py", "--run", run, "--samplers", "full"))],
             lambda run=run: space.selected_sampler_file(run).exists())
            for run in (space.run_name(t, FULL) for t in promoted)]


def confirm_runs(selected: dict) -> dict[str, str]:
    """{run: the seed-0 run whose sampler it uses}: winner x confirmation seeds, runner-up x the first seed."""
    seeds = P["budgets"]["confirm_seeds"]
    winner, runner = selected["run"], selected.get("runner_up")
    out = {space.run_name(space.parse(winner)[0], FULL, s): winner for s in seeds}
    if runner and seeds:
        out[space.run_name(space.parse(runner)[0], FULL, seeds[0])] = runner
    return out


def stage3_tasks(selected: dict) -> list[tuple]:
    def done(run: str, of: str) -> bool:
        return space.score_file(run, json.loads(space.selected_sampler_file(of).read_text())).exists()
    return [(run, train_steps(run) + [("v3", script("score_val.py", "--run", run, "--sampler-of", of))],
             lambda run=run, of=of: done(run, of)) for run, of in confirm_runs(selected).items()]


def test_runs(selected: dict) -> dict[str, str]:
    """{run: sampler-of}: the winner and its confirmation seeds; a base model's 3 seeds if its sampler changed."""
    winner = selected["run"]
    out = {winner: winner, **{r: of for r, of in confirm_runs(selected).items() if of == winner}}
    for base in BASES:
        if not space.selected_sampler_file(base).exists():
            continue
        chosen = json.loads(space.selected_sampler_file(base).read_text())
        if chosen != P["sampler"]["fixed"]:
            out.update({r: base for r in (base, f"{base}_s1", f"{base}_s2") if space.trained(r)})
    return out


def stage4_tasks(selected: dict, eval_workers: int) -> list[tuple]:
    tasks = []
    for run, of in test_runs(selected).items():
        steps = [] if space.test_repaired(run) else [("v3", script("test_stage.py", "repair", "--run", run, "--sampler-of", of))]
        steps.append(("v3", script("test_stage.py", "evaluate", "--run", run, "--workers", str(eval_workers))))
        tasks.append((f"test_{run}", steps, lambda run=run: space.test_evaluated(run)))
    return tasks


# ---------------------------------------------------------------- decisions between stages
def val_row(run: str, cfg: dict) -> dict:
    row = json.loads(space.score_file(run, cfg).read_text())
    return {k: v for k, v in row.items() if k != "by_contaminant"}


def promote() -> list[str]:
    """stage1.csv (every screened trial) and promoted.json (written once)."""
    rows = []
    for trial, cfg in space.all_trials().items():
        run = space.run_name(trial, SCREEN)
        if space.score_file(run, P["sampler"]["fixed"]).exists():
            rows.append({"trial": trial, **{k: v for k, v in cfg.items() if k != "aux_losses"},
                         **{f"lam_{k}": cfg["aux_losses"].get(k, 0.0) for k in P["space"]["aux_losses"]},
                         **val_row(run, P["sampler"]["fixed"])})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "stage1.csv", index=False)
    if PROMOTED_JSON.exists():
        return json.loads(PROMOTED_JSON.read_text())["promoted"]
    promoted = rules.promote(table, "ref_e07", P["sampler"]["fmr_margin"], P["budgets"]["promote"])
    missing = [t for t in space.all_trials() if t not in set(table["trial"])]
    PROMOTED_JSON.write_text(json.dumps({"promoted": promoted, "screened": len(table), "not_scored": missing,
                                         "job": JOB, "time": time.strftime("%Y-%m-%d %H:%M")}, indent=1) + "\n")
    return promoted


def choose(promoted: list[str]) -> dict:
    """finalists.csv (100k finalists and the base models, each with its selected sampler) and selected.json."""
    rows = []
    for run in [space.run_name(t, FULL) for t in promoted] + list(BASES):
        if space.selected_sampler_file(run).exists():
            rows.append({"trial": run, **val_row(run, json.loads(space.selected_sampler_file(run).read_text()))})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "finalists.csv", index=False)
    if SELECTED_JSON.exists():
        return json.loads(SELECTED_JSON.read_text())
    tuned = table[~table["trial"].isin(BASES)]
    assert len(tuned), "no finalist was scored"
    limit = table.loc[table["trial"] == "base_E07", "fmr"].iloc[0] + P["sampler"]["fmr_margin"]
    order = list(rules.ranked(tuned, limit)["trial"])
    gate_note = "passed"
    if not order:                                        # every finalist above the FMR limit: rank them anyway, flagged
        order, gate_note = list(rules.ranked(tuned, float("inf"))["trial"]), "no finalist within the FMR limit"
    selected = {"run": order[0], "sampler": json.loads(space.selected_sampler_file(order[0]).read_text()),
                "runner_up": order[1] if len(order) > 1 else None, "order": order, "fmr_gate": gate_note,
                "job": JOB, "time": time.strftime("%Y-%m-%d %H:%M")}
    SELECTED_JSON.write_text(json.dumps(selected, indent=1) + "\n")
    return selected


# ---------------------------------------------------------------- the pool
def live_jobs() -> set[str]:
    try:
        out = subprocess.run(["squeue", "-h", "-o", "%A", "-u", os.environ.get("USER", "")], capture_output=True,
                             text=True, timeout=60, check=True).stdout
        return set(out.split())
    except (OSError, subprocess.SubprocessError):
        return set()


def clear_stale_claims(own: bool = True) -> None:
    """Remove the claims of jobs no longer in the queue (killed, timed out) and, at start-up (own), this job's
    old ones (a requeue)."""
    CLAIMS.mkdir(parents=True, exist_ok=True)
    live = live_jobs()                                   # empty if squeue failed: then nobody else's is removed
    for path in CLAIMS.iterdir():
        owner = path.read_text().strip()
        if (own and owner == JOB) or (live and owner != JOB and owner not in live):
            path.unlink(missing_ok=True)


def claim(label: str) -> bool:
    try:
        fd = os.open(CLAIMS / label, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, JOB.encode())
    os.close(fd)
    return True


def run_task(label: str, steps: list, gpu: str) -> int:
    """The task's steps in order on one GPU; stops at the first failure. Log: logs/<label>.out."""
    with open(HERE / "logs" / f"{label}.out", "a") as log:
        for step in steps:
            if callable(step):
                code = step()
            else:
                version, argv = step
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, FPR_DATA_VERSION=version, OMP_NUM_THREADS="4")
                log.write(f"== {time.strftime('%F %T')} [{version}, gpu {gpu}, job {JOB}] {' '.join(argv[1:])}\n")
                log.flush()
                code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=space.REPO).returncode
            if code:
                return code
    return 0


def run_stage(name: str, tasks: list[tuple], gpus: list[str]) -> None:
    """Run every task that is not done, one per GPU at a time; wait for tasks another job holds."""
    failed: set[str] = set()
    print(f"== {time.strftime('%F %T')}  {name}: {sum(not d() for _, _, d in tasks)} of {len(tasks)} tasks to run", flush=True)

    def worker(gpu: str) -> None:
        while True:
            mine, waiting = None, False
            with LOCK:
                for label, steps, done in tasks:
                    if label in failed or done():
                        continue
                    if claim(label):
                        mine = (label, steps, done)
                        break
                    waiting = True                       # held by another worker or job
            if mine is None:
                if not waiting:
                    return
                time.sleep(60)
                with LOCK:
                    clear_stale_claims(own=False)        # the job holding a task may have died
                continue
            label, steps, done = mine
            start = time.time()
            print(f"{time.strftime('%T')}  gpu {gpu}  start {label}", flush=True)
            code = run_task(label, steps, gpu)
            if code or not done():
                failed.add(label)
            (CLAIMS / label).unlink(missing_ok=True)
            print(f"{time.strftime('%T')}  gpu {gpu}  {label}: exit {code}, done {done()}, "
                  f"{(time.time() - start) / 60:.0f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        print(f"{name}: FAILED {sorted(failed)} (see logs/<label>.out); the stage went on without them", flush=True)


def gpu_list() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        return visible.split(",")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                             text=True, check=True).stdout
        return out.split()
    except (OSError, subprocess.CalledProcessError):
        return []


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return ""


def show(name: str, tasks: list[tuple]) -> None:
    print(f"{name}:")
    for label, steps, done in tasks:
        cmds = "; ".join("prune" if callable(s) else f"[{s[0]}] " + " ".join(Path(a).name if a.endswith(".py") else a
                                                                               for a in s[1][1:]) for s in steps)
        print(f"  {'done' if done() else 'todo'}  {label:<18} {cmds}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-stage", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="print the tasks of every stage that can be known now")
    args = parser.parse_args()
    (HERE / "logs").mkdir(exist_ok=True)
    space.write_trials()
    gpus = gpu_list()
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    eval_workers = max(2, cpus // max(1, len(gpus)))
    v3 = dict(os.environ, FPR_DATA_VERSION="v3")

    if args.dry_run:
        show("stage 1 (+ stage 0 base models)", stage1_tasks())
        if PROMOTED_JSON.exists():
            show("stage 2", stage2_tasks(json.loads(PROMOTED_JSON.read_text())["promoted"]))
        if SELECTED_JSON.exists():
            selected = json.loads(SELECTED_JSON.read_text())
            show("stage 3", stage3_tasks(selected))
            show("stage 4", stage4_tasks(selected, eval_workers))
        print("later stages are decided by promoted.json / selected.json, written after stages 1 / 2")
        return

    assert gpus, "no GPU visible: run inside the SLURM job (job.sh)"
    print(f"job {JOB} on {os.uname().nodename}: GPUs {gpus} ({gpu_name()}), {cpus} CPUs", flush=True)
    clear_stale_claims()
    from experiments.novelty.E28_hpo_search import score_val                       # only for the reference file's path
    if not score_val.REFERENCE_JSON.exists():
        subprocess.run(script("score_val.py", "--prepare", "--workers", str(max(4, cpus - 4))), env=v3, cwd=space.REPO, check=True)

    run_stage("stage 1", stage1_tasks(), gpus)
    promoted = promote()
    print(f"promoted to {FULL} steps: {promoted}", flush=True)
    if args.max_stage >= 2:
        run_stage("stage 2", stage2_tasks(promoted), gpus)
        selected = choose(promoted)
        print(f"selected: {json.dumps(selected)}", flush=True)
    if args.max_stage >= 3:
        run_stage("stage 3", stage3_tasks(selected), gpus)
    if args.max_stage >= 4:
        if "A40" in gpu_name() or "L40" in gpu_name():
            run_stage("stage 4", stage4_tasks(selected, eval_workers), gpus)
        else:
            print(f"stage 4 needs an A40 / L40 node (NFIQ 2), this is {gpu_name()}: resubmit job.sh on a40", flush=True)
    if (HERE / "analysis.py").exists():
        code = subprocess.run(script("analysis.py"), env=v3, cwd=space.REPO).returncode
        print(f"analysis.py exit {code}", flush=True)
    print(f"== {time.strftime('%F %T')}  done", flush=True)


if __name__ == "__main__":
    main()
