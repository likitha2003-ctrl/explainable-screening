"""Download the six NHANES files from the CDC. Nothing here is committed to git."""

from pathlib import Path

import httpx

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles"
FILES = ["DPQ_L", "DEMO_L", "SLQ_L", "PAQ_L", "SMQ_L", "ALQ_L"]
RAW = Path("data/raw")
XPORT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER"


def download(raw: Path = RAW) -> None:
    """Fetch any file that is missing, and refuse anything that is not a SAS transport file."""
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = raw / f"{name}.xpt"
        if path.exists():
            continue
        response = httpx.get(f"{BASE}/{name}.xpt", follow_redirects=True, timeout=120)
        response.raise_for_status()
        if not response.content.startswith(XPORT_MAGIC):
            raise ValueError(f"{name}: the CDC returned something that is not an .xpt file")
        path.write_bytes(response.content)


if __name__ == "__main__":
    download()
