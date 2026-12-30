"""Recreate the input ZIP checked by the Colab notebooks."""

import csv
import hashlib
import io
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0132ff46a9b0e162cdf5cf17fa4e108ff0d034e4"
SHA256 = "12711f4a435cedbb9e71316d9119e7105596f15003d6698b827e6869ddd49af9"


def build():
    # ZIP timestamps and permissions affect the checksum even on a fresh clone.
    buffer = io.BytesIO()
    with (ROOT / "colab/input_files.csv").open(newline="") as manifest, \
            zipfile.ZipFile(buffer, "w") as archive:
        for row in csv.DictReader(manifest):
            name = row["file"]
            stamp = datetime.fromisoformat(row["timestamp"])
            info = zipfile.ZipInfo(name, stamp.timetuple()[:6])
            info.create_system = 3
            if name == "SOURCE_COMMIT.txt":
                data = (COMMIT + "\n").encode()
                info.external_attr = 0o600 << 16
            else:
                data = (ROOT / name).read_bytes()
                info.external_attr = 0o100644 << 16
            archive.writestr(info, data, zipfile.ZIP_DEFLATED, compresslevel=6)
    data = buffer.getvalue()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("ZIP checksum mismatch. Check the input files, line endings and zlib version.")
    return data


if __name__ == "__main__":
    output = ROOT / "data" / f"depth-bench-{COMMIT[:7]}.zip"
    output.parent.mkdir(exist_ok=True)
    output.write_bytes(build())
    print(output)
