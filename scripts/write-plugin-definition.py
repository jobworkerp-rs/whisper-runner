#!/usr/bin/env python3
"""Writes the input of the plugin-manifest action for a release: the variants
of plugin-variants.json with the release version and the path of each
uncompressed library.

The version comes from the release tag and the paths from where the publish
job puts the build artifacts, so neither is kept in plugin-variants.json.

Usage: python3 -I scripts/write-plugin-definition.py --tag vX.Y.Z
           --output FILE [--variants FILE] [--dist DIR]

Uses only the standard library (Python 3.9 or later).
"""

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The registry accepts only MAJOR.MINOR.PATCH versions, released under a tag
# that adds a leading `v`.
RELEASE_TAG = re.compile(r"v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))")
RELEASE_TIME_KEYS = ("version", "path")
COMPRESSED_SUFFIX = ".xz"


class DefinitionError(Exception):
    pass


def release_version(tag):
    match = RELEASE_TAG.fullmatch(tag)
    if not match:
        raise DefinitionError(f"release tag {tag!r} is not vMAJOR.MINOR.PATCH")
    return match.group(1)


def build_definition(variants, version, dist):
    raw_variants = variants.get("variants")
    if not isinstance(raw_variants, list) or not raw_variants:
        raise DefinitionError("variants must be a non-empty list")
    # A value already written in plugin-variants.json would be silently
    # replaced here, so it is refused instead.
    present = [key for key in RELEASE_TIME_KEYS if key in variants]
    present += [f"variants[{i}].{key}" for i, v in enumerate(raw_variants)
                for key in RELEASE_TIME_KEYS if isinstance(v, dict) and key in v]
    if present:
        raise DefinitionError(f"filled in at release time, remove from plugin-variants.json: {present}")
    definition = {**variants, "version": version, "variants": []}
    for i, variant in enumerate(raw_variants):
        if not isinstance(variant, dict):
            raise DefinitionError(f"variants[{i}] must be an object, got {variant!r}")
        asset = variant.get("asset")
        if not isinstance(asset, str) or not asset.endswith(COMPRESSED_SUFFIX) or asset == COMPRESSED_SUFFIX:
            raise DefinitionError(f"variants[{i}].asset must end with {COMPRESSED_SUFFIX}, got {asset!r}")
        library = f"{dist}/{asset[:-len(COMPRESSED_SUFFIX)]}"
        definition["variants"].append({**variant, "path": library})
    return definition


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True, help="release tag, vMAJOR.MINOR.PATCH")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--variants", type=pathlib.Path, default=ROOT / "plugin-variants.json")
    parser.add_argument("--dist", default="dist", help="directory of the uncompressed libraries")
    args = parser.parse_args(argv)
    try:
        with args.variants.open(encoding="utf-8") as f:
            variants = json.load(f)
        if not isinstance(variants, dict):
            raise DefinitionError(f"{args.variants}: not a JSON object")
        definition = build_definition(variants, release_version(args.tag), args.dist.rstrip("/"))
        args.output.write_text(json.dumps(definition, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, DefinitionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(args.output.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
