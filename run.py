"""Run an original experiment or figure script with project imports on the path."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
paths = [ROOT / "evidence/code", ROOT / "evidence/italy-factorial",
         ROOT / "evidence/italy-spectral", ROOT / "evidence/reviewer-transfer"]
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print("Usage: python run.py SCRIPT.py [script arguments]")
    print("Scripts are in evidence/. Run from the repository root.")
    raise SystemExit(0)
name = sys.argv[1]
matches = [p / name for p in paths if (p / name).is_file()]
if not matches:
    candidate = Path(name)
    if candidate.is_file():
        matches = [candidate.resolve()]
if len(matches) != 1:
    raise SystemExit("Script not found or ambiguous: " + name)
sys.path[:0] = [str(p) for p in paths]
os.chdir(ROOT)
sys.argv = [str(matches[0]), *sys.argv[2:]]
runpy.run_path(str(matches[0]), run_name="__main__")
