"""Only downloads public inputs for the supplemental run. Run from the repository root."""

import hashlib, tarfile, zipfile, concurrent.futures, urllib.request
from pathlib import Path


def get(url, path, sha=None):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    data = r.read()
                if path.suffix == ".png":
                    assert data.startswith(b"\x89PNG")
                if sha:
                    assert hashlib.sha256(data).hexdigest() == sha
                path.write_bytes(data)
                break
            except Exception:
                if attempt == 2:
                    raise
    if sha:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    return path


def series(base, pattern, folder, count):
    def item(i):
        get(base + pattern.format(i), Path(folder) / f"{i:03}.png")

    with concurrent.futures.ThreadPoolExecutor(6) as t:
        list(t.map(item, range(1, count + 1)))


get(
    "https://huggingface.co/kadirnar/RRDB_ESRGAN_x4/resolve/main/RRDB_ESRGAN_x4.pth",
    "rr.pth",
    "65fece06e1ccb48853242aa972bdf00ad07a7dd8938d2dcbdf4221b59f6372ce",
)
series(
    "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/8f6dd8c1d20cb7e8792a7177b4f6fd677633f598/data/BSD100/image_SRF_4/",
    "img_{:03}_SRF_4_HR.png",
    "B100",
    100,
)
