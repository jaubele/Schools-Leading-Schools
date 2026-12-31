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
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"[download] saved {dest} ({len(resp.content):,} bytes)")
    return dest
