"""Prepare x4 benchmark pairs from the pinned SelfExSR revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from PIL import Image

REVISION = "8f6dd8c1d20cb7e8792a7177b4f6fd677633f598"
REPO = "jbhuang0604/SelfExSR"
DATASET_SIZES = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100}


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "CV-project-dataset-preparation"}), timeout=45) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def check(raw, entry):
    header = f"blob {len(raw)}\0".encode()
    if len(raw) != entry["size"] or hashlib.sha1(header+raw).hexdigest() != entry["sha"]:
        raise ValueError(f"Invalid Git blob for {entry['path']}")


def prepare(root, entry):
    relative = Path(entry["path"]).relative_to("data")
    path = root/relative
    if path.exists():
        raw = path.read_bytes()
        check(raw, entry)
    else:
        raw = fetch(f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{entry['path']}")
        check(raw, entry)
        path.parent.mkdir(parents=True, exist_ok=True)
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(raw)
        tmp.replace(path)
    with Image.open(path) as im:
        im.load()
        if im.format != "PNG":
            raise ValueError(f"Expected PNG: {path}")
        return {"path": relative.as_posix(), "size": len(raw), "git_blob": entry["sha"],
                "sha256": hashlib.sha256(raw).hexdigest(), "dimensions": list(im.size)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_SIZES, default=["BSD100", "Urban100"])
    args = parser.parse_args()
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1"))
    if tree["truncated"] or tree["sha"] != REVISION:
        raise ValueError("Invalid upstream tree")
    lookup = {r["path"]: r for r in tree["tree"] if r["type"] == "blob"}
    entries = [lookup[f"data/{group}/image_SRF_4/img_{i:03}_SRF_4_{kind}.png"]
               for group in dict.fromkeys(args.datasets) for i in range(1, DATASET_SIZES[group] + 1)
               for kind in ("LR", "HR")]
    with ThreadPoolExecutor(max_workers=6) as workers:
        files = list(workers.map(lambda e: prepare(args.data, e), entries))
    for lr, hr in zip(files[::2], files[1::2]):
        if [4*v for v in lr["dimensions"]] != hr["dimensions"]:
            raise ValueError(f"Pair is not exactly x4: {lr['path']}")
    manifest = {"repository": REPO, "revision": REVISION, "files": files}
    if args.manifest.exists():
        if json.loads(args.manifest.read_text()) != manifest:
            raise ValueError("Local manifest differs from the verified upstream inputs")
    else:
        with args.manifest.open("x") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
    print(f"Verified {len(files)//2} x4 pairs across {', '.join(dict.fromkeys(args.datasets))}")


if __name__ == "__main__":
    main()
