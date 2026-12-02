import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import DATA_ROOT  # noqa: E402

RECORD = "https://zenodo.org/records/7064308/files"
FILES = {  # name: md5 published on Zenodo
    "train_val.tar.gz": "9bf0ebd9662667cc1ed78fd3eb5cad4e",   # historical, hist-GHG, hist-aer, ssp126, ssp370, ssp585, ...
    "test.tar.gz":      "a09a3ddc8c24e1d6d4b1ee4be5936510",   # ssp245 (the test scenario)
}


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest):
    def progress(blocks, block_size, total):
        if total > 0:
            pct = min(100, blocks * block_size * 100 // total)
            print(f"\r  {dest.name}: {pct:3d}%", end="", flush=True)
    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print()


def main():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    archive_dir = DATA_ROOT / "_archives"
    archive_dir.mkdir(exist_ok=True)

    for name, expected in FILES.items():
        archive = archive_dir / name
        if archive.exists() and md5(archive) == expected:
            print(f"already downloaded: {name}")
        else:
            print(f"downloading {name} ...")
            download(f"{RECORD}/{name}?download=1", archive)
            if md5(archive) != expected:
                sys.exit(f"checksum mismatch for {name}: delete {archive} and try again")

        print(f"extracting {name} -> {DATA_ROOT}")
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(DATA_ROOT, filter="data")      # safe extraction (Python >= 3.11.4)
            except TypeError:
                tar.extractall(DATA_ROOT)

    found = sorted(p.name for p in DATA_ROOT.rglob("*.nc"))
    print(f"\n{len(found)} .nc files under {DATA_ROOT}:")
    for n in found:
        print("  ", n)
    needed = [f"{kind}_{s}.nc" for s in ["historical", "hist-GHG", "hist-aer", "ssp126", "ssp245", "ssp370", "ssp585"]
              for kind in ["inputs", "outputs"]]
    missing = [n for n in needed if n not in found]
    print("\nall files the notebooks need are present" if not missing else f"\nMISSING: {missing}")
    print(f"(you can delete {archive_dir} to save space)")


if __name__ == "__main__":
    main()