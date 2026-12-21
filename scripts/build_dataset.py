# scripts/build_dataset.py

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from config import DATA_RAW, MERGED_FILE

LABEL_CANDIDATES = {"label", "attack", "class", "target", "y"}


def _find_label_column(df: pd.DataFrame) -> str | None:
    candidates = [
        name for name in df.columns if name.strip().casefold() in LABEL_CANDIDATES
    ]
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous label columns: {candidates}")
    return candidates[0] if candidates else None


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", low_memory=False)


def build_merged_dataset(
    raw_dir: Path | None = None,
    out_file: Path | None = None,
    force: bool = False,
) -> Path:
    """
    Build a merged dataset CSV from any CSV files in data/raw/.

    Rules:
    - If out_file exists and force=False -> keep it (do nothing).
    - Read all *.csv in raw_dir.
    - If a CSV has a label-like column -> use it as 'label'.
    - Otherwise -> create 'label' from filename stem.
    - Save merged to out_file and return its path.
    """
    raw_dir = raw_dir or DATA_RAW
    out_file = out_file or MERGED_FILE

    if out_file.exists() and not force:
        print(f"[INFO] Using existing merged dataset: {out_file}")
        return out_file

    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(
        path for path in raw_dir.glob("*.csv") if path.resolve() != out_file.resolve()
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}.\n"
            f"Put your dataset CSV(s) into {raw_dir} and try again."
        )

    dfs: list[pd.DataFrame] = []
    for fp in csv_files:
        print(f"[INFO] Loading: {fp.name}")
        df = _read_csv(fp)
        df.columns = df.columns.str.strip()
        if not df.columns.is_unique:
            raise ValueError(
                f"Duplicate columns after trimming whitespace in {fp.name}"
            )
        if df.empty:
            raise ValueError(f"No data rows in {fp.name}")

        label_col = _find_label_column(df)
        if label_col is not None:
            if (
                df[label_col].isna().any()
                or df[label_col].astype(str).str.strip().eq("").any()
            ):
                raise ValueError(f"Missing labels in {fp.name}")
            if label_col != "label":
                df = df.rename(columns={label_col: "label"})
        else:
            # no label column -> infer from filename
            df["label"] = fp.stem.lower()

        df["source_file"] = fp.name
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] Merged shape: {merged.shape}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    # Keep an earlier successful merge intact if serialization is interrupted.
    with NamedTemporaryFile(dir=out_file.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        merged.to_csv(temporary, index=False)
        temporary.replace(out_file)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"[OK] Saved merged dataset to: {out_file}")

    return out_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the labeled CSV from data/raw.")
    parser.add_argument(
        "--force", action="store_true", help="Refresh an existing merge"
    )
    build_merged_dataset(force=parser.parse_args().force)
