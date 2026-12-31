"""Download helper: save a source's raw file to data/raw/ exactly as received."""

from pathlib import Path

import requests

from slschools import config


def download(name: str, force: bool = False, suffix: str = ".txt") -> Path:
    """Fetch SOURCES[name]['url'] to path_for(name). Skips if already present."""
    url = config.SOURCES[name]["url"]
    if not url:
        raise ValueError(f"No URL recorded for source '{name}' in config.SOURCES")
    dest = config.path_for(name, suffix)
    if dest.exists() and not force:
        print(f"[download] {dest.name} already present, skipping")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    return fetch(url, dest)


def fetch(url: str, dest: Path) -> Path:
    """Stream `url` to `dest` (files can be >100 MB). Writes to a temp name first."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, timeout=300, stream=True) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    print(f"[download] saved {dest} ({dest.stat().st_size:,} bytes)")
    return dest
