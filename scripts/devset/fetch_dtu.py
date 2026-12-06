"""Fetch the dev-set DTU scans from DTU's 130 GB Rectified.zip without downloading it: HTTP range requests read the zip's
central directory and then only the wanted members (lighting 3, the 49 positions, as DA3-BENCH's DTU-49 and DTU-64).

    .venv/bin/python scripts/devset/fetch_dtu.py <out dir> [scan ...]   # default: DTU_DEV_SCENES of scripts/devset/scenes.py

Writes <out>/<scan>/image/000000.png ... 000048.png (the DTU-64 layout; position i = rect_{i+1:03d}). Checked 2026-12-05:
DTU-64's image i (i < 49) is byte-identical in pixels to Rectified rect_{i+1:03d}_3_r5000.png, and DTU-64's camera files
0-48 equal DTU-49's.
"""

import io
import os
import sys
import zipfile

import requests

URL = "http://roboimagedata2.compute.dtu.dk/data/MVS/Rectified.zip"
sys.path.insert(0, os.path.dirname(__file__))


class HTTPFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos, self.s = url, 0, requests.Session()
        self.size = int(self.s.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=300)
                d = r.content
                if r.status_code == 206 and len(d) == n:
                    break
            except requests.RequestException:
                pass
        else:
            raise IOError(f"range read failed at {self.pos}")
        b[:n] = d
        self.pos += n
        return n


def main():
    out = sys.argv[1]
    from scenes import DTU_DEV_SCENES

    scans = sys.argv[2:] or DTU_DEV_SCENES
    z = zipfile.ZipFile(io.BufferedReader(HTTPFile(URL), buffer_size=1 << 20))
    for scan in scans:
        d = os.path.join(out, scan, "image")
        os.makedirs(d, exist_ok=True)
        for i in range(49):
            dst = os.path.join(d, f"{i:06d}.png")
            if os.path.exists(dst):
                continue
            data = z.read(f"Rectified/{scan}/rect_{i + 1:03d}_3_r5000.png")
            with open(dst + ".part", "wb") as f:
                f.write(data)
            os.replace(dst + ".part", dst)
        print(f"[dtu] {scan}: 49 images", flush=True)


if __name__ == "__main__":
    main()
