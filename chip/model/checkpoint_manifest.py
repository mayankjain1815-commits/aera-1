#!/usr/bin/env python3
"""
Checkpoint provenance manifest for AERA-1.

Every number in chip/RESULTS.md is measured from `chip/model/neurorx.pt`.
This script pins that file: SHA-256, size, architecture, parameter count, the
training config, and the library versions used to load it. `--check` fails if
the checkpoint or its config has drifted, so a silent overwrite cannot change
published results.

    python3 checkpoint_manifest.py            # write neurorx.manifest.json
    python3 checkpoint_manifest.py --check    # verify, exit 1 on drift
"""
import argparse
import hashlib
import json
import os
import platform
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "neurorx.pt")
MANIFEST = os.path.join(HERE, "neurorx.manifest.json")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def describe():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    state = ck["state"]
    n_params = int(sum(v.numel() for v in state.values()))
    return dict(
        checkpoint=os.path.basename(CKPT),
        sha256=sha256(CKPT),
        bytes=os.path.getsize(CKPT),
        width=int(ck["width"]),
        depth=int(ck["depth"]),
        params=n_params,
        cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in ck["cfg"].items()},
        torch=torch.__version__,
        python=platform.python_version(),
        created_utc=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    cur = describe()
    if a.check:
        if not os.path.exists(MANIFEST):
            print(f"FAIL: {MANIFEST} missing — run checkpoint_manifest.py first")
            return 1
        with open(MANIFEST) as f:
            ref = json.load(f)
        bad = [k for k in ("sha256", "bytes", "width", "depth", "params", "cfg")
               if ref.get(k) != cur[k]]
        if bad:
            print(f"FAIL: checkpoint drifted in {', '.join(bad)}")
            for k in bad:
                print(f"  {k}: manifest={ref.get(k)!r}  now={cur[k]!r}")
            return 1
        print(f"OK: {cur['checkpoint']} sha256={cur['sha256'][:16]}… "
              f"params={cur['params']} width={cur['width']} depth={cur['depth']}")
        return 0

    with open(MANIFEST, "w") as f:
        json.dump(cur, f, indent=2)
        f.write("\n")
    print(f"wrote {MANIFEST}")
    print(f"  sha256 {cur['sha256']}")
    print(f"  {cur['bytes']} bytes, {cur['params']} params, "
          f"{cur['width']}ch × {cur['depth']} blocks")
    print(f"  cfg {cur['cfg']}")


if __name__ == "__main__":
    sys.exit(main())
