"""Fetch the image banks and check every file.

    python -m dwt_hdpcpp fetch                 # T91, Set5, Set14, B100 and U100 (185 MB)
    python -m dwt_hdpcpp fetch Set5 Set14      # some of them
    python -m dwt_hdpcpp fetch --check         # compare the files on disk with the registry, download nothing

The images are not redistributed here.  They are read from fixed commits of two public repositories,
tegg89/SRCNN-Tensorflow (T91) and jbhuang0604/SelfExSR (Set5, Set14, BSD100 and Urban100; high-resolution
images only), so a later change of those repositories changes nothing.  ``image_banks.csv`` lists the source, the
commit, the size and the SHA-256 of all 310 files; a file with another content is refused.  Files that are already
there and correct are not fetched again.
"""

from __future__ import annotations

import csv
import hashlib
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .paths import EXTERNAL

REGISTRY = Path(__file__).with_name("image_banks.csv")
BANKS = ("T91", "Set5", "Set14", "B100", "U100")
SOURCES = {"T91": "tegg89/SRCNN-Tensorflow", "SelfExSR": "jbhuang0604/SelfExSR"}


def registry(banks=None) -> list[dict]:
    """The rows of ``image_banks.csv``: bank, file, repository, commit, path, bytes, sha256."""
    with open(REGISTRY, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unknown = set(banks or ()) - set(BANKS)
    if unknown:
        raise ValueError(f"unknown image bank {sorted(unknown)}; the banks are {', '.join(BANKS)}")
    return [r for r in rows if not banks or r["bank"] in banks]


def is_correct(row: dict, root: Path = EXTERNAL) -> bool:
    p = Path(root) / row["file"]
    return p.is_file() and p.stat().st_size == int(row["bytes"]) and \
        hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]


def check(banks=None, root: Path = EXTERNAL) -> dict:
    """{bank: (files that are correct, files of the bank)}."""
    out = {}
    for r in registry(banks):
        good, n = out.get(r["bank"], (0, 0))
        out[r["bank"]] = (good + is_correct(r, root), n + 1)
    return out


def available(bank: str, root: Path = EXTERNAL) -> bool:
    """True when every file of the bank is there (sizes only, so that it is quick)."""
    return all((Path(root) / r["file"]).is_file() and (Path(root) / r["file"]).stat().st_size == int(r["bytes"])
               for r in registry([bank]))


def _read(row: dict, copies: dict) -> bytes:
    folder = copies.get(row["repository"])
    if folder is not None:                                       # an existing checkout of the source repository
        return (Path(folder) / row["path"]).read_bytes()
    url = f"https://raw.githubusercontent.com/{row['repository']}/{row['commit']}/{row['path']}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404) or attempt == 3:
                raise OSError(f"{url}: {e}") from e
            time.sleep(2.0 ** attempt)
    raise AssertionError


def _fetch_one(row: dict, root: Path, copies: dict) -> int:
    if is_correct(row, root):
        return 0
    data = _read(row, copies)
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise OSError(f"{row['file']}: the content differs from the registry (SHA-256); the file was not saved")
    p = Path(root) / row["file"]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.part")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return 1


def fetch(banks=None, root: Path = EXTERNAL, copies: dict | None = None, jobs: int = 8, verbose: bool = True) -> int:
    """Fetch the missing files of the banks (default: all); returns how many were fetched.

    ``copies``: {repository name: folder} of checkouts to read from instead of the network.
    """
    n = 0
    for bank in banks or BANKS:
        rows = registry([bank])
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            new = sum(ex.map(lambda r: _fetch_one(r, Path(root), copies or {}), rows))
        n += new
        if verbose:
            print(f"{bank}: {len(rows)} images, {new} fetched, SHA-256 correct -> {Path(root) / rows[0]['file'].rsplit('/', 1)[0]}",
                  flush=True)
    return n


def main(banks, root: Path = EXTERNAL, check_only: bool = False, copies: dict | None = None) -> int:
    """The command ``fetch``: exit status 0 when every file is there and correct."""
    if not check_only:
        try:
            fetch(banks, root, copies)
        except OSError as e:
            print(f"error: {e}")
            return 1
        return 0
    state = check(banks, root)
    for bank, (good, total) in state.items():
        print(f"{bank}: {good} of {total} files correct")
    return 0 if all(g == t for g, t in state.values()) else 1
