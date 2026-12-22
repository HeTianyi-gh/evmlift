#!/usr/bin/env python3
"""Download the pinned forge and solc binaries into corpus/tools, checking sha256 (corpus/toolchain.json)."""
import hashlib, io, os, tarfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from common import FORGE, PINS, TOOLS, solc


def get(url, sha256):
    # binaries.soliditylang.org refuses urllib's default User-Agent
    req = urllib.request.Request(url, headers={"User-Agent": "corpus-fetch/1.0"})
    data = urllib.request.urlopen(req, timeout=300).read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256: raise SystemExit(f"{url}: sha256 {got}, expected {sha256}")
    return data


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f: f.write(data)
    os.chmod(tmp, 0o755); os.replace(tmp, path)


def install_solc(item):
    version, pin = item
    if not os.path.exists(solc(version)): put(solc(version), get(pin["url"], pin["sha256"]))


def main():
    os.makedirs(TOOLS, exist_ok=True)
    if not os.path.exists(FORGE):
        tar = tarfile.open(fileobj=io.BytesIO(get(PINS["forge"]["url"], PINS["forge"]["sha256"])))
        put(FORGE, tar.extractfile("forge").read())
    with ThreadPoolExecutor(8) as ex: list(ex.map(install_solc, PINS["solc"].items()))
    print(f"toolchain ready: forge {PINS['forge']['version']}, {len(PINS['solc'])} solc versions")


if __name__ == "__main__":
    main()
