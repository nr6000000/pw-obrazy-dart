import argparse
from pathlib import Path
import shutil


def replace_labels(dataset_labels_dir: Path, new_labels_dir: Path, splits: list[str]):
    if not new_labels_dir.exists():
        print(f"Error: new_labels directory not found: {new_labels_dir}")
        return

    # Map filenames to their full path inside new_labels
    new_files = {f.name: f for f in new_labels_dir.glob("*.txt") if f.is_file()}

    replaced_count = 0

    for split in splits:
        split_dir = dataset_labels_dir / split
        if not split_dir.exists():
            print(f"Skipping missing directory: {split_dir}")
            continue

        for target_file in split_dir.glob("*.txt"):
            if target_file.name in new_files:
                source_file = new_files[target_file.name]
                shutil.copy2(source_file, target_file)
                print(f"Replaced: {target_file} <- {source_file}")
                replaced_count += 1

    print(f"\nDone! Replaced {replaced_count} files.")


def main():
    parser = argparse.ArgumentParser(
        description="Replace label .txt files in dataset split directories with matching files from a new directory."
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        help="Path to the dataset labels directory (e.g., dataset/labels)",
    )
    parser.add_argument(
        "--in-path",
        type=Path,
        help="Path to the directory containing the new label files (e.g., new_labels)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test", "val"],
        help="Subdirectories to check (default: train test val)",
    )

    args = parser.parse_args()
    replace_labels(args.out_path, args.in_path, args.splits)


if __name__ == "__main__":
    main()