"""
raw_store.py
Reads and writes the raw per-tender JSON files under data/raw/.

New files are written gzip-compressed (`<tender_id>.json.gz`, compact JSON);
older plain `<tender_id>.json` files are still read, so the on-disk archive
can be compressed gradually (see compress_existing) without a flag day.
If both forms exist for one tender, the .gz one wins — it is always the
more recent write.
"""

import gzip
import json
import logging
from pathlib import Path

logger = logging.getLogger("prozorro_raw")

_GZ = ".json.gz"
_PLAIN = ".json"


def raw_path(raw_dir: Path | str, tender_id: str) -> Path | None:
    """Existing file for this tender (.gz preferred), or None."""
    raw_dir = Path(raw_dir)
    for suffix in (_GZ, _PLAIN):
        p = raw_dir / f"{tender_id}{suffix}"
        if p.exists():
            return p
    return None


def source_name(path: Path) -> str:
    """Stable `source_file` value for DuckDB rows: always `<id>.json`,
    whether the file on disk is compressed or not."""
    return path.name.removesuffix(".gz")


def read_raw(path: Path) -> dict:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def write_raw(raw_dir: Path | str, tender_id: str, payload: dict, remove_plain: bool = True) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"{tender_id}{_GZ}"
    tmp = out.with_suffix(out.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(out)
    if remove_plain:
        plain = raw_dir / f"{tender_id}{_PLAIN}"
        if plain.exists():
            plain.unlink()
    return out


def list_raw_files(raw_dir: Path | str) -> list[Path]:
    """One path per tender (the .gz when both exist), sorted by name."""
    raw_dir = Path(raw_dir)
    chosen: dict[str, Path] = {}
    for p in raw_dir.glob(f"*{_PLAIN}"):
        chosen[p.name.removesuffix(_PLAIN)] = p
    for p in raw_dir.glob(f"*{_GZ}"):
        chosen[p.name.removesuffix(_GZ)] = p
    return [chosen[k] for k in sorted(chosen)]


def compress_existing(raw_dir: Path | str) -> tuple[int, int]:
    """Compress every plain .json in place. Returns (files, bytes_saved).
    Each file is verified by reading the .gz back before the original is
    removed, and a failure leaves the original untouched."""
    raw_dir = Path(raw_dir)
    converted = saved = 0
    for plain in sorted(raw_dir.glob(f"*{_PLAIN}")):
        tender_id = plain.name.removesuffix(_PLAIN)
        before = plain.stat().st_size
        try:
            payload = json.loads(plain.read_text(encoding="utf-8"))
            out = write_raw(raw_dir, tender_id, payload, remove_plain=False)
            if read_raw(out) != payload:
                out.unlink()
                raise ValueError("round-trip mismatch")
            plain.unlink()
        except Exception as e:
            logger.error("Could not compress %s: %s — left as is", plain.name, e)
            continue
        converted += 1
        saved += before - out.stat().st_size
    return converted, saved


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Compress existing plain raw JSON files in place.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    n, saved = compress_existing(args.raw_dir)
    logger.info("Compressed %d files, saved %.1f MB", n, saved / 1e6)
