"""Download SegMiF authors' FMB training pairs and native masks, resuming partial transfers."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import time

TRAIN_URL = "https://drive.usercontent.google.com/download?id=1nk2R2yZ05SDe2lDpsk2D5RAngMBPUPsB&export=download&confirm=t"
TEST_URL = "https://drive.usercontent.google.com/download?id=1AamLVgMG5JCkhUOZi-xKTymZXCNklnaq&export=download&confirm=t"
TEST_HASH = "40776f5fe666bc5f43858f69d2781a498ab99f16c6e62f1d51c4989733ce1712"
TRAIN_HASH = "2b17d9ef076c78ad9b418d73714e0a6fdef0b7444d4fb3d4e5fa25f91f1be9b0"


def download(folder, split, url, size, count):
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{split}.zip"
    temp = destination.with_suffix(".zip.part")
    if not destination.exists():
        with temp.open("ab") as stream:
            while stream.tell() < size:
                start = stream.tell()
                end = min(start + 8 * 1024**2, size) - 1
                request = Request(url, headers={"Range": f"bytes={start}-{end}"})
                for attempt in range(4):
                    try:
                        with urlopen(request, timeout=90) as response:
                            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                                raise ValueError("Expected a byte range from the official FMB archive")
                            chunk = response.read(end - start + 1)
                            if len(chunk) != end - start + 1:
                                raise OSError("Incomplete FMB chunk")
                        break
                    except OSError:
                        if attempt == 3:
                            raise
                        time.sleep(2 ** attempt)
                stream.write(chunk)
                stream.flush()
                print(f"{stream.tell() / size:.1%}", flush=True)
    archive = destination if destination.exists() else temp
    checksum = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024**2), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != (TRAIN_HASH if split == "train" else TEST_HASH):
        raise ValueError(f"Unexpected FMB checksum for {archive}")
    with ZipFile(archive) as data:
        if data.testzip() is not None:
            raise ValueError("FMB archive CRC verification failed")
        for name in ("Infrared", "Visible", "Label"):
            if sum(path.startswith(f"{split}/{name}/") and path.endswith(".png") for path in data.namelist()) != count:
                raise ValueError(f"Incomplete FMB {name} files")
    if archive == temp:
        temp.rename(destination)
    print(f"Verified {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/FMB"))
    parser.add_argument("--with-test", action="store_true")
    args = parser.parse_args()
    download(args.output_dir, "train", TRAIN_URL, 913506312, 1220)
    if args.with_test:
        download(args.output_dir, "test", TEST_URL, 215770349, 280)
