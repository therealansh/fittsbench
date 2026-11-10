"""Fetch and verify the official optional TouchML archive."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from fittsbench.touchml import ARCHIVE_SHA256, DB, audit

URL = "https://www.medien.ifi.lmu.de/touchml/data/TouchML.zip"
DEST = DB.parent
MEMBERS = {
    "TouchML/Dataset/touchesDB.sqlite": "touchesDB.sqlite",
    "TouchML/Dataset/README.txt": "README.txt",
    "TouchML/Dataset/TouchML_Database_Structure.txt": "TouchML_Database_Structure.txt",
}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with urllib.request.urlopen(URL, timeout=120) as response:
            shutil.copyfileobj(response, tmp)
        tmp.flush()
        digest = hashlib.sha256(Path(tmp.name).read_bytes()).hexdigest()
        if digest != ARCHIVE_SHA256:
            raise RuntimeError(f"TouchML archive hash changed: {digest}")
        with zipfile.ZipFile(tmp.name) as archive:
            for member, name in MEMBERS.items():
                with archive.open(member) as source, (DEST / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
    result = audit()
    print(f"TouchML verified: {result['n_taps']} taps from {result['n_participants']} participants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
