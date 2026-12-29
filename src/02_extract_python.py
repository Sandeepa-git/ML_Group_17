
import sys
import shutil
from pathlib import Path

import pandas as pd


def main():
    if len(sys.argv) < 3:
        print(
            "Usage: python src/02_extract_python.py "
            "<Project_CodeNet_path> <output_path>"
        )
        sys.exit(1)

    source_root = Path(sys.argv[1])
    output_root = Path(sys.argv[2])

    metadata_file = output_root / "python_submissions.csv.gz"
    code_output = output_root / "python_code"

    if not source_root.exists():
        print(f"Source directory not found: {source_root}")
        sys.exit(1)

    if not metadata_file.exists():
        print(f"Metadata file not found: {metadata_file}")
        sys.exit(1)

    print("Loading Python submission metadata...")

    df = pd.read_csv(
        metadata_file,
        dtype={
            "submission_id": str,
            "problem_id": str
        }
    )

    total = len(df)
    copied = 0
    skipped = 0
    missing = 0
    processed = 0

    print(f"Total submissions: {total:,}")
    print("Starting Python extraction...")
    print("Existing files will be skipped.")

    try:
        for row in df.itertuples(index=False):

            pid = row.problem_id
            sid = row.submission_id

            source_file = (
                source_root
                / "data"
                / pid
                / "Python"
                / f"{sid}.py"
            )

            destination_dir = code_output / pid
            destination_file = destination_dir / f"{sid}.py"

            if not source_file.is_file():
                missing += 1

            elif (
                destination_file.is_file()
                and destination_file.stat().st_size
                == source_file.stat().st_size
            ):
                skipped += 1

            else:
                destination_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.copy2(
                    source_file,
                    destination_file
                )

                copied += 1

            processed += 1

            if processed % 100000 == 0:
                print(
                    f"Processed: {processed:,}/{total:,} | "
                    f"Newly copied: {copied:,} | "
                    f"Already present: {skipped:,} | "
                    f"Missing: {missing:,}"
                )

    except KeyboardInterrupt:
        print("\nExtraction interrupted by user.")

    print("\nExtraction summary:")
    print(f"Total submissions: {total:,}")
    print(f"Processed: {processed:,}")
    print(f"Newly copied: {copied:,}")
    print(f"Already present: {skipped:,}")
    print(f"Missing: {missing:,}")
    print(f"Output directory: {code_output}")


if __name__ == "__main__":
    main()
