"""Resumable, retrying downloader and safe ZIP extractor for authorized dataset URLs."""
from __future__ import annotations
import argparse
import hashlib
import time
import zipfile
from pathlib import Path
import requests

CHUNK = 1024 * 1024
USER_AGENT = "GeoSense-Fusion dataset downloader/0.2"

def _stream_to_file(response, path: Path, mode: str, initial_bytes: int = 0) -> int:
    total = response.headers.get("Content-Length")
    total = int(total) + initial_bytes if total and total.isdigit() else None
    downloaded = initial_bytes
    last_print = 0.0
    with path.open(mode) as f:
        for chunk in response.iter_content(chunk_size=CHUNK):
            if not chunk:
                continue
            f.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now - last_print >= 1.0:
                if total:
                    pct = 100 * downloaded / total
                    print(f"\rDownloaded {downloaded:,}/{total:,} bytes ({pct:.1f}%)", end="", flush=True)
                else:
                    print(f"\rDownloaded {downloaded:,} bytes", end="", flush=True)
                last_print = now
    print()
    return downloaded

def download(url: str, output: Path, connect_timeout: int = 20, read_timeout: int = 120,
             retries: int = 5) -> None:
    if not url.startswith(("https://", "http://")):
        raise ValueError("URL must begin with http:// or https://")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    last_error = None

    for attempt in range(1, retries + 1):
        existing = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with session.get(url, headers=headers, stream=True,
                             timeout=(connect_timeout, read_timeout),
                             allow_redirects=True) as response:
                if existing and response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {existing}-"):
                        raise RuntimeError(
                            f"Server returned an unexpected Content-Range ({content_range!r}); "
                            "refusing to append potentially corrupted bytes."
                        )
                    mode = "ab"
                    initial = existing
                elif existing:
                    # Server ignored Range (often a portal/CDN behavior); restart cleanly.
                    response.raise_for_status()
                    mode = "wb"
                    initial = 0
                else:
                    response.raise_for_status()
                    mode = "wb"
                    initial = 0

                _stream_to_file(response, partial, mode, initial)
                if partial.stat().st_size == 0:
                    raise RuntimeError("Downloaded file is empty.")
                with partial.open("rb") as f:
                    head = f.read(512).lstrip().lower()
                if head.startswith((b"<!doctype html", b"<html", b"<?xml")):
                    raise RuntimeError(
                        "The URL returned a webpage/XML response rather than the dataset. "
                        "Sign in on the official portal and use an authorized direct file URL, "
                        "or download the archive in your browser."
                    )
                # If server supplied a complete-object size, validate when possible.
                expected = response.headers.get("Content-Length")
                if expected and expected.isdigit() and response.status_code != 206:
                    if partial.stat().st_size != int(expected):
                        raise RuntimeError(
                            f"Size mismatch: expected {int(expected):,} bytes, "
                            f"received {partial.stat().st_size:,} bytes."
                        )
                partial.replace(output)
                digest = hashlib.sha256()
                with output.open("rb") as f:
                    for chunk in iter(lambda: f.read(CHUNK), b""):
                        digest.update(chunk)
                print(f"Download complete: {output}")
                print(f"Size: {output.stat().st_size:,} bytes")
                print(f"SHA-256: {digest.hexdigest()}")
                return
        except Exception as exc:
            last_error = exc
            print(f"\nAttempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                wait = min(2 ** (attempt - 1), 30)
                print(f"Retrying in {wait}s; partial data will be retained when safe.")
                time.sleep(wait)

    raise RuntimeError(
        f"Download failed after {retries} attempts. Partial file, if present, remains at "
        f"{partial}. Last error: {last_error}"
    )

def safe_extract(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"Corrupt ZIP member: {bad}")
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe ZIP path detected: {member.filename}")
        zf.extractall(destination)
    print(f"Extracted {zip_path} -> {destination}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", help="Authorized direct download URL")
    p.add_argument("--output", type=Path, help="Output file path")
    p.add_argument("--extract", type=Path, help="Existing ZIP file to extract")
    p.add_argument("--to", type=Path, default=Path("data/raw"), help="Extraction directory")
    p.add_argument("--retries", type=int, default=5, help="Download retry attempts (default: 5)")
    args = p.parse_args()
    if args.url:
        if not args.output:
            p.error("--url requires --output")
        download(args.url, args.output, retries=args.retries)
    elif args.extract:
        if not args.extract.exists():
            p.error(f"ZIP does not exist: {args.extract}")
        safe_extract(args.extract, args.to)
    else:
        p.error("Choose --url URL --output FILE, or --extract ZIP --to DIR")

if __name__ == "__main__":
    main()
