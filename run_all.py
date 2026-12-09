
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [

    (" import dataset",          "prepare_data/import_dataset.py", "--import"),
    (" prepare data / split.csv", "prepare_data/prepare_data.py",   "--prepare"),
    (" validate data",           "prepare_data/validate_data.py",  None),
    (" data loader check",       "data_loader.py",                 None),
    (" tests",                   "test_data_loader.py",            None),
    (" augmentation figure",     "visualize_augmentations.py",     None),
    (" dataset mean/std",        "compute_stats.py",               None),
    ("  train",                   "train.py",                       None),
    (" evaluate",                "evaluate.py",                    None),
]


def main():
    flags = set(sys.argv[1:])
    results = []
    for title, script, flag in STEPS:
        path = ROOT / script
        if flag and flag not in flags:
            results.append((title, "SKIPPED (needs " + flag + ")"))
            continue
        if not path.is_file():
            results.append((title, "SKIPPED (file not found yet)"))
            continue
        print("\n" + "=" * 70 + f"\n{title}  ->  {script}\n" + "=" * 70, flush=True)
        code = subprocess.call([sys.executable, str(path)], cwd=ROOT)
        results.append((title, "OK" if code == 0 else f"FAILED (exit {code})"))

    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    for title, status in results:
        print(f"{status:<34} {title}")


if __name__ == "__main__":
    main()
