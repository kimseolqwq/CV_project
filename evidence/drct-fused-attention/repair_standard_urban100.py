"""Check Urban100 inputs and optionally fetch only missing or corrupt PNGs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.request import Request, urlopen


REPOSITORY = "jbhuang0604/SelfExSR"
REVISION = "8f6dd8c1d20cb7e8792a7177b4f6fd677633f598"
DIRECTORY = "Urban100/image_SRF_4"
MANIFEST_SHA256 = "4f321a425b7987e6df4361d617c702985084800f80ed1ec63eb78b604e45310d"


def get_entries(manifest):
    record = json.loads(manifest.read_text())
    if (record["repository"], record["revision"]) != (REPOSITORY, REVISION):
        raise ValueError("Unexpected benchmark repository or revision")
    selected = [entry for entry in record["files"] if entry["path"].startswith(DIRECTORY + "/")]
    entries = {entry["path"]: entry for entry in selected}
    expected = {f"{DIRECTORY}/img_{number:03d}_SRF_4_{kind}.png"
                for number in range(1, 101) for kind in ("LR", "HR")}
    if len(selected) != len(expected) or set(entries) != expected:
        raise ValueError("Unexpected Urban100 file list")
    checksums = "".join(f"{entries[path]['sha256']}  {path}\n" for path in sorted(expected))
    if hashlib.sha256(checksums.encode()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected Urban100 file list or checksums")
    return entries


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]


def repair(path, entry):
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/data/{entry['path']}"
    request = Request(url, headers={"User-Agent": "CV-project-Urban100-repair"})
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        if valid(path, entry):
            return
        try:
            with urlopen(request, timeout=20) as response:
                raw = response.read(entry["size"] + 1)
            if len(raw) != entry["size"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("Download checksum mismatch")
            temporary = None
            try:
                with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(raw)
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            print(f"Saved {entry['path']}", flush=True)
            return
        except (OSError, ValueError) as error:
            if attempt == 2:
                print(f"Unresolved {entry['path']} ({type(error).__name__})", flush=True)
            else:
                time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    entries = get_entries(args.manifest)
    gaps = [name for name, entry in sorted(entries.items()) if not valid(args.data / name, entry)]
    print(f"Verified {len(entries) - len(gaps)} of {len(entries)} files", flush=True)
    if args.fetch and gaps:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda name: repair(args.data / name, entries[name]), gaps))
        gaps = [name for name in gaps if not valid(args.data / name, entries[name])]
    if gaps:
        for name in gaps:
            print(f"NEEDED {name}")
        return 1
    print("URBAN100_INPUT_COMPLETE", MANIFEST_SHA256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
