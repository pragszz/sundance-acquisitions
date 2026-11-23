"""Download the IMDb non-commercial datasets used in this project.

Source: https://datasets.imdbws.com/ (documented at https://developer.imdb.com/non-commercial-datasets/)
Files are kept gzipped; pandas reads them directly with read_csv(..., sep="\\t").

Usage:
    python scripts/download_imdb.py            # skip files already present
    python scripts/download_imdb.py --force    # re-download everything
"""
import argparse
import datetime as dt
import pathlib
import urllib.request

BASE_URL = "https://datasets.imdbws.com/"
FILES = [
    "title.basics.tsv.gz",      # type, title, year, runtime, genres
    "title.crew.tsv.gz",        # directors per title
    "title.principals.tsv.gz",  # billed cast per title (ordering)
    "title.ratings.tsv.gz",     # averageRating, numVotes (outcomes)
    "name.basics.tsv.gz",       # person names, to check director when matching by title
]
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "imdb"


def download(name: str, force: bool) -> None:
    dest = OUT_DIR / name
    if dest.exists() and not force:
        print(f"skip   {name} (exists, {dest.stat().st_size / 1e6:.0f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"fetch  {name} ...", flush=True)
    urllib.request.urlretrieve(BASE_URL + name, tmp)
    tmp.rename(dest)
    print(f"done   {name} ({dest.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, args.force)
    # Record each file's snapshot date: IMDb updates these files daily, so outcomes depend on it.
    lines = [f"{name}\t{dt.date.fromtimestamp((OUT_DIR / name).stat().st_mtime).isoformat()}"
             for name in FILES]
    (OUT_DIR / "SNAPSHOT_DATE.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
