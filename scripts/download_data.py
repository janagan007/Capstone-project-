"""Download the RCAEval benchmark from Zenodo, verify it, and extract it.

Usage (from the project root, with the venv activated):

    python scripts/download_data.py                       # RE1-OB, RE1-SS, RE1-TT (~390 MB)
    python scripts/download_data.py --datasets RE2-OB RE2-TT   # traces for the service graph
    python scripts/download_data.py --verify-only         # re-check files already downloaded
    python scripts/download_data.py --offline             # zips already in data/downloads (downloaded
                                                          # manually in a browser): checksum + extract only

What it does
1. Asks the Zenodo API for the official MD5 checksum of each zip.
2. Downloads the zip (resumable is not needed: files are < 2 GB each) and checks the MD5.
3. Records a SHA-256 of every zip in data/checksums.json (commit this file, so
   anyone can confirm they used the identical data - reproducibility checklist).
4. Extracts safely into data/raw/<suite>/ (blocks "zip-slip" path traversal).

Security notes: only the fixed Zenodo record below is contacted (no user-supplied
URLs, so no SSRF), HTTPS with certificate verification, timeouts on every request,
and a size cap per file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ZENODO_RECORD = "14590730"                      # RCAEval, DOI 10.5281/zenodo.14590730
API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
FILE_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{{name}}?download=1"
ALLOWED = {f"RE{s}-{sys}" for s in (1, 2, 3) for sys in ("OB", "SS", "TT")}
MAX_BYTES = 6 * 1024**3                         # 6 GB safety cap per zip
TIMEOUT = (15, 120)                             # (connect, read) seconds

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOWNLOADS = DATA / "downloads"
RAW = DATA / "raw"
MANIFEST = DATA / "checksums.json"


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def official_md5s() -> dict[str, str]:
    """{'RE1-OB.zip': '<md5>', ...} from the Zenodo API."""
    r = requests.get(API_URL, timeout=TIMEOUT)
    r.raise_for_status()
    out = {}
    for f in r.json().get("files", []):
        algo, _, value = f.get("checksum", "").partition(":")
        if algo == "md5":
            out[f["key"]] = value
    return out


def download(name: str, dest: Path) -> None:
    url = FILE_URL.format(name=name)
    with requests.get(url, stream=True, timeout=TIMEOUT) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        if total > MAX_BYTES:
            raise RuntimeError(f"{name} is larger than the {MAX_BYTES} byte cap")
        tmp = dest.with_suffix(".part")
        written = 0
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                written += len(chunk)
                if written > MAX_BYTES:
                    raise RuntimeError(f"{name} exceeded the size cap while downloading")
                f.write(chunk)
                bar.update(len(chunk))
        tmp.replace(dest)


def hashes(path: Path) -> tuple[str, str]:
    """MD5 and SHA-256 in one pass over the file."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


# Files this project needs. RE2 zips expand to ~34 GB, mostly logs and traces we do not use.
NEEDED = {"inject_time.txt", "data.csv", "simple_data.csv", "simple_metrics.csv"}


def minimal_members(zf: zipfile.ZipFile, trace_cases: int) -> list[zipfile.ZipInfo]:
    """Metrics + inject_time for every case; traces.csv for the first ``trace_cases`` cases.

    RE1-SS/RE1-TT ship both data.csv and simple_data.csv; simple_data.csv is the
    benchmark input (RCAEval), so data.csv is skipped where simple_data.csv exists.
    """
    infos = [i for i in zf.infolist() if not i.is_dir()]
    by_dir: dict[str, dict[str, zipfile.ZipInfo]] = {}
    for i in infos:
        d, _, name = i.filename.rpartition("/")
        by_dir.setdefault(d, {})[name] = i
    out = []
    for n, (d, files) in enumerate(sorted(by_dir.items())):
        for name, info in files.items():
            if name == "data.csv" and "simple_data.csv" in files:
                continue
            if name in NEEDED or (name == "traces.csv" and n < trace_cases):
                out.append(info)
    return out


def safe_extract(zip_path: Path, target: Path, minimal: bool = False, trace_cases: int = 3) -> int:
    """Extract (resumable), refusing any member that would land outside ``target``.

    Returns the number of files written. Files already present with the right
    size are skipped, so an interrupted extraction can simply be re-run.
    """
    target = target.resolve()
    written = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = minimal_members(zf, trace_cases) if minimal else [i for i in zf.infolist() if not i.is_dir()]
        for member in zf.infolist():
            dest = (target / member.filename).resolve()
            if not dest.is_relative_to(target):
                raise RuntimeError(f"Unsafe path in {zip_path.name}: {member.filename}")
        for member in members:
            dest = target / member.filename
            if dest.exists() and dest.stat().st_size == member.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            with zf.open(member) as src, open(tmp, "wb") as out:
                for block in iter(lambda: src.read(1 << 20), b""):
                    out.write(block)
            tmp.replace(dest)
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["RE1-OB", "RE1-SS", "RE1-TT"])
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--full", action="store_true",
                    help="extract every file (default: only the metrics, inject times and a few traces)")
    ap.add_argument("--trace-cases", type=int, default=3,
                    help="number of RE2 cases per system whose traces.csv is extracted for the service graph")
    ap.add_argument("--no-hash", action="store_true", help="skip checksums (e.g. re-running extraction)")
    ap.add_argument("--offline", action="store_true",
                    help="do not contact Zenodo; use zips already placed in data/downloads")
    args = ap.parse_args(argv)

    bad = [d for d in args.datasets if d.upper() not in ALLOWED]
    if bad:
        ap.error(f"Unknown dataset(s) {bad}. Choose from {sorted(ALLOWED)}")

    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

    md5s = {} if (args.verify_only or args.offline) else official_md5s()
    ok = True
    for ds in (d.upper() for d in args.datasets):
        name = f"{ds}.zip"
        zpath = DOWNLOADS / name
        if args.verify_only:
            if not zpath.exists():
                print(f"[missing] {name}")
                ok = False
                continue
            sha = file_hash(zpath, "sha256")
            expected = manifest.get(name, {}).get("sha256")
            status = "ok" if sha == expected else "MISMATCH"
            ok &= status == "ok"
            print(f"[{status}] {name} sha256={sha}")
            continue

        if not zpath.exists():
            if args.offline:
                print(f"[missing] {name}: put it in {DOWNLOADS.relative_to(ROOT)} or run without --offline")
                ok = False
                continue
            download(name, zpath)
        if args.no_hash:
            md5, sha = manifest.get(name, {}).get("md5"), manifest.get(name, {}).get("sha256")
        else:
            md5, sha = hashes(zpath)
        if name in md5s and md5 != md5s[name]:
            zpath.unlink()
            print(f"[error] {name}: MD5 does not match Zenodo ({md5} != {md5s[name]}); deleted, re-run.")
            ok = False
            continue
        if args.offline:
            print(f"[offline] {name}: MD5 {md5} - compare with the checksum shown on the Zenodo page")
        manifest[name] = {"md5": md5, "sha256": sha, "bytes": zpath.stat().st_size,
                          "source": FILE_URL.format(name=name)}
        print(f"[verified] {name}")
        if not args.no_extract:
            target = RAW / ds.split("-")[0]
            n = safe_extract(zpath, target, minimal=not args.full, trace_cases=args.trace_cases)
            print(f"[extracted] {name} -> {target.relative_to(ROOT)} ({n} new files)")

    if not args.verify_only:
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        print(f"Checksums written to {MANIFEST.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
