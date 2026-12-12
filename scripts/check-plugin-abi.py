#!/usr/bin/env python3
"""Checks that the plugin ABI version declared in plugin-variants.json is the
one of the jobworkerp-plugin-abi crate Cargo.lock pins.

The declared version goes into the plugin manifest of every release, where
jobworkerp and the plugin registry read it before loading the library; a
stale value would only surface as a load failure on the user's machine.

Usage: python3 -I scripts/check-plugin-abi.py [--variants FILE]

Runs `cargo metadata --locked`, so call it after the build has fetched the
dependencies. Uses only the standard library (Python 3.9 or later).
"""

import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ABI_PACKAGE = "jobworkerp-plugin-abi"
# Relative to the crate's manifest directory.
ABI_SOURCE = pathlib.Path("src") / "vtable.rs"
ABI_CONSTANTS = {"major": "PLUGIN_V2_ABI_MAJOR", "minor": "PLUGIN_V2_ABI_MINOR"}


class AbiCheckError(Exception):
    pass


def locked_abi_source():
    """vtable.rs of the jobworkerp-plugin-abi package in the locked graph."""
    result = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE,
    )
    packages = [p for p in json.loads(result.stdout)["packages"] if p["name"] == ABI_PACKAGE]
    # Two versions in one graph would leave it open which one the plugin
    # exports its entry points with.
    if len(packages) != 1:
        raise AbiCheckError(f"expected one {ABI_PACKAGE} package in the locked graph, found {len(packages)}")
    return pathlib.Path(packages[0]["manifest_path"]).parent / ABI_SOURCE


def read_abi(source):
    text = source.read_text(encoding="utf-8")
    abi = {}
    for key, constant in ABI_CONSTANTS.items():
        values = re.findall(rf"^pub const {constant}: u16 = (\d+);", text, re.MULTILINE)
        if len(values) != 1:
            raise AbiCheckError(f"{source}: expected one `pub const {constant}: u16 = N;`, found {len(values)}")
        abi[key] = int(values[0])
    return abi


def declared_abi(variants_path):
    with variants_path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise AbiCheckError(f"{variants_path}: not a JSON object")
    abi = data.get("abi")
    if not isinstance(abi, dict) or set(abi) != set(ABI_CONSTANTS) \
            or not all(type(v) is int and v >= 0 for v in abi.values()):
        raise AbiCheckError(f"{variants_path}: abi must be {{\"major\": N, \"minor\": N}}, got {abi!r}")
    return abi


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", type=pathlib.Path, default=ROOT / "plugin-variants.json")
    args = parser.parse_args(argv)
    try:
        declared = declared_abi(args.variants)
        source = locked_abi_source()
        built = read_abi(source)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, AbiCheckError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if declared != built:
        print(f"error: {args.variants.name} declares abi {declared}, "
              f"but the locked {ABI_PACKAGE} ({source}) is {built}", file=sys.stderr)
        return 1
    print(f"plugin ABI {built['major']}.{built['minor']} matches {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
