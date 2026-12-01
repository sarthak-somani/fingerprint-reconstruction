"""Run provenance for E29: what code, data and environment a run used, written next to its checkpoints.

Files (in the run folder): git.txt (commit, branch, remote, dirty code files; for debug runs also git.diff),
command.txt, config.json (resolved settings), data.json (path, sha256, size, mtime and rows of every manifest;
copies of manifests up to 10 MB go to data/), env.txt, gpu.txt, deps/ (requirements.txt and the venv's pip
freeze), launch/ (the launch script). check_data_unchanged() refuses to resume a run whose manifests changed.
Nothing here deletes anything. git is called read-only with -c safe.directory (the repo is owned by another
account, so plain git refuses it).
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
CODE_PATHSPEC = ["*.py", "*.sh", "params.json", "*/params.json"]     # what counts as "code" for the clean-tree gate
COPY_LIMIT = 10 * 1024 * 1024


def git(*args: str) -> str:
    """Output of a read-only git command in the repo, or 'unavailable: <reason>'."""
    try:
        done = subprocess.run(["git", "-c", f"safe.directory={REPO}", *args], cwd=REPO, capture_output=True,
                              text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"unavailable: {error}"
    return done.stdout.strip() if done.returncode == 0 else f"unavailable: {done.stderr.strip()}"


def dirty_code() -> list[str]:
    """Modified or untracked code files (git status --porcelain, restricted to CODE_PATHSPEC)."""
    status = git("status", "--porcelain", "--", *CODE_PATHSPEC)
    return [] if not status else status.splitlines()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_file(path: Path, split: str) -> dict:
    stat = path.stat()
    rows = sum(1 for _ in path.open("rb")) - 1 if path.suffix == ".csv" else None
    return {"split": split, "path": str(path), "resolved": str(path.resolve()), "sha256": sha256(path),
            "bytes": stat.st_size, "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
            "rows": rows}


def check_data_unchanged(out: Path) -> None:
    """On resume: every manifest in out/data.json must still have its recorded sha256."""
    record = out / "data.json"
    if not record.exists():
        return
    for entry in json.loads(record.read_text())["files"]:
        now = sha256(Path(entry["resolved"]))
        if now != entry["sha256"]:
            raise RuntimeError(f"{entry['path']} changed since this run started (sha256 {entry['sha256'][:12]} -> "
                               f"{now[:12]}); refusing to resume on different data")


def write_run_files(out: Path, *, argv: list[str], config: dict, data_files: dict[str, Path], debug: bool,
                    launch_script: Path | None = None, allow_dirty: bool = False) -> None:
    """Write the provenance files. A real run on dirty code stops here unless allow_dirty (recorded in git.txt)."""
    out.mkdir(parents=True, exist_ok=True)
    dirty = dirty_code()
    if dirty and not debug and not allow_dirty:
        raise SystemExit(f"{len(dirty)} code files are modified or untracked (first: {dirty[0]}); commit them "
                         "before a real run, or pass --allow-dirty to record the run as dirty")
    lines = [f"commit: {git('rev-parse', 'HEAD')}", f"branch: {git('rev-parse', '--abbrev-ref', 'HEAD')}",
             f"remote: {git('remote', '-v') or 'none'}", f"debug: {debug}", f"allow_dirty: {allow_dirty}",
             f"dirty code files: {len(dirty)}"] + [f"  {line}" for line in dirty]
    (out / "git.txt").write_text("\n".join(lines) + "\n")
    if debug:
        (out / "git.diff").write_text(git("diff", "--", *CODE_PATHSPEC) + "\n")
    (out / "command.txt").write_text(json.dumps({
        "argv": argv, "cwd": os.getcwd(),
        "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "FPR_DATA_VERSION", "SLURM_JOB_ID",
                                               "OMP_NUM_THREADS")}}, indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str) + "\n")
    files = [describe_file(path, split) for split, path in data_files.items()]
    (out / "data.json").write_text(json.dumps({"files": files}, indent=1) + "\n")
    for entry in files:
        if entry["bytes"] <= COPY_LIMIT:
            (out / "data").mkdir(exist_ok=True)
            shutil.copy2(entry["resolved"], out / "data" / f"{entry['split']}_{Path(entry['path']).name}")
    (out / "env.txt").write_text(f"python {sys.version}\ntorch {torch.__version__}\ncuda {torch.version.cuda}\n"
                                 f"cudnn {torch.backends.cudnn.version()}\n{platform.platform()}\n")
    gpu = [f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"]
    gpu += [f"{i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} GB"
            for i in range(torch.cuda.device_count())] or ["no GPU visible"]
    (out / "gpu.txt").write_text("\n".join(gpu) + "\n")
    (out / "deps").mkdir(exist_ok=True)
    if (REPO / "requirements.txt").exists():
        shutil.copy2(REPO / "requirements.txt", out / "deps" / "requirements.txt")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (out / "deps" / "pip_freeze.txt").write_text(freeze.stdout or freeze.stderr)
    if launch_script is not None and launch_script.exists():
        (out / "launch").mkdir(exist_ok=True)
        shutil.copy2(launch_script, out / "launch" / launch_script.name)
