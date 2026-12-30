"""Break the source in one place at a time, on a copy, and see that the chosen tests notice.

mutants.py FILE.json: [{"file": "...", "old": "...", "new": "...", "tests": "tests/...", "name": "..."}]
"new": null removes the file.
"""
import json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path.cwd()
START = """
import sys
sys.meta_path[:] = [f for f in sys.meta_path if "ScikitBuild" not in type(f).__name__]
sys.path.insert(0, sys.argv[1])
import quantlab
assert quantlab.__file__.startswith(sys.argv[1]), quantlab.__file__
import pytest
sys.exit(pytest.main(["-q", "-x", "--no-header", "-p", "no:cacheprovider", "-o", f"pythonpath={sys.argv[1]} scripts", *sys.argv[2:]]))
"""

def one(mutant):
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder, "src")
        shutil.copytree(W / "src", copy, ignore=shutil.ignore_patterns("__pycache__"))
        file = copy / mutant["file"]
        if mutant["new"] is None:
            file.unlink()
        else:
            text = file.read_text()
            if text.count(mutant["old"]) < 1:
                print("NOT APPLIED ", mutant["name"], flush=True)
                return 1
            file.write_text(text.replace(mutant["old"], mutant["new"], 1))
        clock = time.time()
        done = subprocess.run([sys.executable, "-c", START, str(copy), *mutant["tests"].split()], cwd=W, capture_output=True, text=True)
        last = [line for line in done.stdout.splitlines() if line.strip()][-1:] or [done.stderr[-300:]]
        seen = "seen    " if done.returncode == 1 else "SURVIVES" if done.returncode == 0 else f"ERROR {done.returncode}"
        why = next((line for line in done.stdout.splitlines() if line.startswith("FAILED")), "")
        print(seen, mutant["name"], "|", why[:170] or last[0][:170], f"| {time.time() - clock:.0f} s", flush=True)
        return int(done.returncode != 1)

def whole(tests):
    """A test that already fails would see anything."""
    done = subprocess.run([sys.executable, "-c", START, str(W / "src"), *tests.split()], cwd=W, capture_output=True, text=True)
    if done.returncode:
        print("FAILS UNBROKEN", tests, done.stdout[-1500:], flush=True)
    return int(done.returncode != 0)

every = [m for name in sys.argv[1:] for m in json.loads(Path(name).read_text())]
with ThreadPoolExecutor(int(os.environ.get("AT_ONCE", 4))) as pool:
    bad = sum(pool.map(whole, sorted({m["tests"] for m in every}))) + sum(pool.map(one, every))
print("all seen" if not bad else f"{bad} to look at")
