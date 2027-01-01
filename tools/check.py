#!/usr/bin/env python3
"""Check a clone and say what is missing. No simulation.

    python tools/check.py            # files, tags, Python packages, libraries, imports, solver checks
    python tools/check.py --build    # the same, and a build of the Basilisk files in a temporary folder

Exit code 0: everything passed. 1: something in the clone is wrong. 2: the clone is sound, but
something from outside (a package, a library, Basilisk) is missing, so not everything could be checked.
"""
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
wrong, missing = [], []

WANTED = """README.md LICENSE pyproject.toml pins.lock sources.csv versions.csv
basilisk/first-stage.c basilisk/approach.c basilisk/hy.h basilisk/hyout.h basilisk/DataFiles/Bo0.0000.dat
basilisk/src-local/params.h basilisk/src-local/adapt_wavelet_limited.h basilisk/src-local/adapt_wavelet_band.h
examples/first-stage.params examples/legs.txt examples/second-stage.params examples/hybrid.params
fem/run_handover.py fem/run_bursting.py fem/nodeshift.py fem/cases/bursting_oh0p03.json fem/bursting_fem/__init__.py
runs/README.md runs/commands.csv runs/collapses.csv runs/legs.csv runs/SHA256SUMS
tools/compare_code.py tools/neck.py tools/rerun.py tools/state.py tools/collapse.py tests/test_merge.py""".split()


def say(state, text):
    print(f"{state:8s} {text}")
    if state == "WRONG":
        wrong.append(text)
    if state == "MISSING":
        missing.append(text)


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)


def files():
    lost = [f for f in WANTED if not (ROOT / f).is_file()]
    say("WRONG" if lost else "ok", f"files of the clone: {len(WANTED) - len(lost)} of {len(WANTED)} {' '.join(lost)}")
    sources = [p for d in ("fem", "tools", "tests") for p in sorted((ROOT / d).rglob("*.py"))]
    bad = []
    for p in sources:
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(ROOT)}: {e}")
    say("WRONG" if bad else "ok", f"Python syntax of {len(sources)} files {'; '.join(bad)}")


def tagged_versions():
    """Every file of every tag has the sha256 that sources.csv gives as published."""
    rows = list(csv.DictReader((ROOT / "sources.csv").open(encoding="utf-8")))
    tags = sorted({r["version"] for r in rows})
    have = set(git("tag").stdout.decode().split())
    if not set(tags) <= have:
        say("MISSING", f"tags: {len(set(tags) - have)} of {len(tags)} not in this clone (git fetch --tags)")
    n, bad = 0, []
    for r in rows:
        if r["version"] in have:
            n += 1
            blob = git("show", f"{r['version']}:{r['file']}").stdout
            if hashlib.sha256(blob).hexdigest() != r["published_sha256"]:
                bad.append(f"{r['version']}:{r['file']}")
    say("WRONG" if bad else "ok", f"sha256 of {n} files in {len(set(tags) & have)} tags against sources.csv {' '.join(bad)}")


def runs():
    """tools/rerun.py --check: every run, collapse, leg and file of runs/; the README has the table of versions.csv."""
    r = subprocess.run([sys.executable, str(ROOT / "tools/rerun.py"), "--check"], capture_output=True, text=True)
    lines = (r.stdout or r.stderr).strip().splitlines()
    if r.returncode and not git("tag").stdout:
        say("MISSING", "runs/: not checked without the tags")
    else:
        say("WRONG" if r.returncode else "ok", "runs/: " + "; ".join(lines[-6:]))
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    bad = [v["tag"] for v in csv.DictReader((ROOT / "versions.csv").open(encoding="utf-8")) if f"| `{v['tag']}` | {v['what']} | {v['figures']} |" not in text]
    say("WRONG" if bad else "ok", f"versions.csv against the table in README.md {' '.join(bad)}")


def packages():
    pins = tomllib.loads((ROOT / "pins.lock").read_text(encoding="utf-8"))
    here = ".".join(map(str, sys.version_info[:3]))
    say("ok" if here == pins["python"]["python"] else "MISSING", f"Python {here} (runs: {pins['python']['python']})")
    for name, want in [("pyoomph", pins["pyoomph"]["version"])] + [(k, v) for k, v in pins["python"].items() if k != "python"]:
        try:
            got = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            try:            # a folder on PYTHONPATH without its installation record
                got = str(__import__(name).__version__)
            except (ImportError, AttributeError):
                say("MISSING", f"Python package {name} {want}")
                continue
        say("ok" if got == want else "MISSING", f"{name} {got}" + ("" if got == want else f", but the runs used {want}"))
    try:
        record = json.loads(importlib.metadata.distribution("pyoomph").read_text("direct_url.json") or "{}")
        got = (record.get("vcs_info") or {}).get("commit_id")
        say("ok" if got == pins["pyoomph"]["commit"] else "MISSING", f"pyoomph commit {got} (pinned {pins['pyoomph']['commit'][:12]})")
    except importlib.metadata.PackageNotFoundError:
        pass
    return pins


def libraries(pins):
    sys.path.insert(0, str(ROOT / "fem"))
    import bursting_fem
    found = True
    for name, src, package, variable in (
            ("singular-jets-gravity", bursting_fem.GRAVITY_SRC, "gravity_collapse", "GRAVITY_COLLAPSE_SRC"),):
        want = pins[name]["commit"]
        if not (src / package / "__init__.py").is_file():
            say("MISSING", f"library {name} at {want[:12]}: set {variable} to its src folder, or check it out in libs/{name}")
            found = False
            continue
        run = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True)
        got = run.stdout.strip() if run.returncode == 0 else ""
        if not got:
            say("ok", f"library {name} found; its commit cannot be read (wanted {want[:12]})")
        else:
            say("ok" if got == want else "MISSING", f"library {name} at {got[:12]}" + ("" if got == want else f", wanted {want[:12]}"))
    return found


def solvers():
    def run(what, *args):
        r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
        last = (r.stderr.strip().splitlines() or [""])[-1]
        say("ok" if r.returncode == 0 else "WRONG", what + ("" if r.returncode == 0 else f": {last}"))
    with tempfile.TemporaryDirectory() as d:
        run("import of every finite-element module", "-c", "import sys; sys.path.insert(0, 'fem'); import run_handover, run_bursting")
        run("run_bursting.py --check", "fem/run_bursting.py", "fem/cases/bursting_oh0p03.json", "--out", Path(d) / "x", "--check")
        run("run_handover.py --help", "fem/run_handover.py", "--help")
        run("tests/test_merge.py", "tests/test_merge.py")


def build():
    qcc = shutil.which("qcc") or (os.environ.get("BASILISK") and shutil.which("qcc", path=os.environ["BASILISK"]))
    if not qcc or not shutil.which("mpicc"):
        say("MISSING", "Basilisk build: qcc (on the PATH or in $BASILISK) and mpicc are both needed")
        return
    mpi = ["-D_DEFAULT_SOURCE=1", "-D_MPI=1", "-O2", "-disable-dimensions", "-Isrc-local"]
    with tempfile.TemporaryDirectory() as d:
        jobs = [("approach.c with MPI", "approach", mpi, "mpicc -std=gnu99"),
                ("first-stage.c with MPI", "first-stage", mpi, "mpicc -std=gnu99"),
                ("first-stage.c serial, for the state at t = 0", "first-stage", [o for o in mpi if "MPI" not in o], None)]
        running = []
        for n, (what, name, options, cc) in enumerate(jobs):      # side by side, each in its own copy
            shutil.copytree(ROOT / "basilisk", Path(d) / str(n))
            env = {**os.environ, **({"CC99": cc} if cc else {})}
            running.append((what, subprocess.Popen([qcc, *options, f"{name}.c", "-o", "program", "-lm"], cwd=Path(d) / str(n),
                                                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
        for what, r in running:
            err = r.communicate()[1]
            say("ok" if r.returncode == 0 else "WRONG", f"build of {what}" + ("" if r.returncode == 0 else ": " + err[-400:]))


def main():
    files()
    tagged_versions()
    runs()
    pins = packages()
    if any("package" in m for m in missing):
        libraries(pins)
        say("skipped", "imports and solver checks: a package is missing")
    elif libraries(pins):
        solvers()
    else:
        say("skipped", "imports and solver checks: a library is missing")
    if "--build" in sys.argv[1:]:
        build()
    print(f"\n{len(wrong)} wrong, {len(missing)} missing")
    return 1 if wrong else 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
