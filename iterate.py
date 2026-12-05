"""TODO:  NONE"""

from pathlib import Path
import numpy as np
import pandas as pd
from data_extract import extract_harmonics
from tqdm import tqdm
import re

SAMPLES_DIR = Path("/Users/ab-macbook/research/samples")
OUTPUT_CSV = Path("/Users/ab-macbook/research/dataset.csv")
AUDIO_EXTENSIONS = {".aif", ".aiff"}
NUM_HARMONICS = 10

def parse_technique(audio_path: Path) -> str:
    # Take everything before '#' (or trailing digits/spaces), e.g., "hammer #01" -> "hammer"
    base = audio_path.stem.split("#", 1)[0].strip()
    base = re.sub(r"\s+\d+$", "", base).strip()
    return base.lower() if base else audio_path.parent.name

def collect_harmonics(samples_dir: Path, num_harmonics: int = 10) -> pd.DataFrame:
    rows = []

    audio_files = [
        p for p in sorted(samples_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]

    # Folder directly containing the audio file represents the playing technique
    for audio_path in tqdm(audio_files, desc="Extracting harmonics", unit="file"):
        technique = parse_technique(audio_path)

        try:
            f0, rel_amplitudes = extract_harmonics(str(audio_path), verbose=False)
            amps = np.asarray(rel_amplitudes, dtype=float).ravel()

            # Pad with NaN if a file returns fewer than 10 harmonics, or slice to 10
            padded = np.full(num_harmonics, np.nan, dtype=float)
            count = min(len(amps), num_harmonics)
            padded[:count] = amps[:count]

            row = {
                "technique": technique,
                "folder": audio_path.parent.name,
                "file_name": audio_path.name,
                "file_path": str(audio_path),
                "f0": float(f0) if f0 is not None else np.nan,
            }
            for i in range(num_harmonics):
                row[f"h{i + 1}"] = padded[i]

            rows.append(row)

        except Exception as exc:
            tqdm.write(f"Skipping {audio_path}: {exc}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    if OUTPUT_CSV.exists():
        answer = input(f"{OUTPUT_CSV.name} already exists. overwrite? (y/n): ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Skipped saving. Existing file kept.")
            raise SystemExit(0)

    df = collect_harmonics(SAMPLES_DIR, NUM_HARMONICS)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_CSV}")