#!/usr/bin/env python3
"""Download and unpack MNIST (IDX format) for examples/mnist.cpp.

Usage: python3 tools/download_mnist.py [output_dir]   (default: data/mnist)
"""
import gzip
import hashlib
import os
import sys
import urllib.request

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train-images-idx3-ubyte": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte": "ec29112dd5afa0611ce80d1b7f02629c",
}


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "mnist")
    os.makedirs(out, exist_ok=True)
    for name, md5 in FILES.items():
        path = os.path.join(out, name)
        if os.path.exists(path):
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading")
        with urllib.request.urlopen(MIRROR + name + ".gz") as r:
            gz = r.read()
        if hashlib.md5(gz).hexdigest() != md5:
            sys.exit(f"{name}.gz: checksum mismatch")
        with open(path, "wb") as f:
            f.write(gzip.decompress(gz))
    print(f"MNIST is in {out}")


if __name__ == "__main__":
    main()
