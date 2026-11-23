"""Fetch a bounded BEHAVE subset using the official archive byte ranges."""

import argparse
import io
import re
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
SOURCE = "https://datasets.d2.mpi-inf.mpg.de/cvpr22behave/"
TRUMANS_DEMO = "https://drive.usercontent.google.com/download?id=1sjfaUTg2pv7VEjQYwk313vZSbG_kXPv0&export=download&confirm=t"
MAX_RANGE = 32 * 1024**2
MAX_DOWNLOAD = 64 * 1024**2


class RangeReader(io.RawIOBase):
    def __init__(self, url, archive_name):
        self.url = url
        self.archive_name = archive_name
        self.position = self.downloaded = 0
        with urlopen(Request(url, method="HEAD"), timeout=45) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag", "").replace('"', "")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == io.SEEK_CUR:
            offset += self.position
        if whence == io.SEEK_END:
            offset += self.size
        if offset < 0:
            raise ValueError("Negative remote archive position")
        self.position = offset
        return self.position

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        size = available if size < 0 else min(size, available)
        if not size:
            return b""
        if size > MAX_RANGE or size + self.downloaded > MAX_DOWNLOAD:
            raise ValueError(f"Remote archive budget exceeded, requested {size} bytes")
        start, end = self.position, self.position + size - 1
        cache = ROOT / "archive_indexes" / f"{self.archive_name}_{self.etag}_directory.bin"
        cache_header = f"{start},{size}\n".encode("ascii")
        if self.etag and size > 1024**2 and cache.is_file():
            cached = cache.read_bytes()
            if cached.startswith(cache_header) and len(cached) == len(cache_header) + size:
                self.position += size
                return cached[len(cache_header):]
        req = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(req, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise ValueError("Unexpected official archive range response")
            block = response.read(size + 1)
        if len(block) != size:
            raise ValueError("Truncated official archive range response")
        self.position += size
        self.downloaded += size
        if self.etag and size > 1024**2:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(cache_header + block)
        return block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=("calibs", "objects", "Date01", "Date03", "trumans_demo"))
    parser.add_argument("pattern", help="Regular expression matching official archive member names")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    url = TRUMANS_DEMO if args.archive == "trumans_demo" else SOURCE + args.archive + ".zip"
    reader = RangeReader(url, args.archive)
    out = ROOT / "trumans_demo" if args.archive == "trumans_demo" else ROOT / "behave_raw" / args.archive
    pattern = re.compile(args.pattern)
    with ZipFile(reader) as archive:
        matches = [item for item in archive.infolist() if not item.is_dir() and pattern.search(item.filename)]
        for item in matches:
            print(item.filename, item.file_size, flush=True)
        size = sum(entry.file_size for entry in matches)
        print(f"Matched {len(matches)} members totaling {size} bytes", flush=True)
        if args.save:
            if not matches or size > MAX_DOWNLOAD:
                raise ValueError("Select a nonempty subset of at most 64 MiB")
            for item in matches:
                dest = (out / item.filename).resolve()
                if not dest.is_relative_to(out.resolve()):
                    raise ValueError("Archive member escapes the verified destination")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(item))
    print(f"Transferred {reader.downloaded} bytes from {reader.size} bytes", flush=True)


if __name__ == "__main__":
    main()
