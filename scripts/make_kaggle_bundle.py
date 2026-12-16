"""Pack data/v1, data/ecombd and scripts into kaggle_bundle.zip, to upload as a new version of the project's Kaggle dataset.

    python scripts/make_kaggle_bundle.py              # writes kaggle_bundle.zip at the repo root
    python scripts/make_kaggle_bundle.py --out FILE   # writes it somewhere else

The zip keeps the repo's layout (data/v1/..., data/ecombd/..., scripts/...); the raw spreadsheets in
data/raw are not packed. It holds the files git tracks in those folders plus new files git does not
ignore, so nothing listed in .gitignore (API keys, caches) is ever packed. It also holds
kaggle_bundle.json: the git commit it was made from, any uncommitted changes in those folders, and
when it was made. The notebooks find the dataset by that file and print it, so every run shows which
data and code it used.

On Kaggle: open the dataset, upload kaggle_bundle.zip as a new version in place of the files it
had (Kaggle unzips it), then make sure each notebook's input uses that new version.
kaggle_bundle.zip itself is git-ignored.
"""
import argparse
import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ["data/v1", "data/ecombd", "scripts"]
MANIFEST = "kaggle_bundle.json"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "kaggle_bundle.zip", help="default: kaggle_bundle.zip at the repo root")
    args = ap.parse_args()

    try:
        listed = git("ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *FOLDERS).split("\0")
        commit = git("rev-parse", "HEAD").strip()
        commit_date = git("log", "-1", "--format=%cI").strip()
        changed = [line[3:] for line in git("status", "--porcelain", "--", *FOLDERS).splitlines()]
    except (OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"this script needs git and a clone of the repo: {err}")

    files = sorted(f for f in listed if f and (ROOT / f).is_file())  # a tracked file deleted on disk is skipped
    manifest = dict(commit=commit, commit_date=commit_date, uncommitted_changes=changed,
                    created=datetime.now().astimezone().isoformat(timespec="seconds"),
                    folders=FOLDERS, n_files=len(files))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f)
        z.writestr(MANIFEST, json.dumps(manifest, indent=2) + "\n")

    counts = ", ".join(f"{folder} {sum(f.startswith(folder + '/') for f in files)}" for folder in FOLDERS)
    print(f"wrote {args.out}: {len(files)} files ({counts}) + {MANIFEST}, "
          f"{args.out.stat().st_size / 1e6:.1f} MB, commit {commit[:7]}")
    if changed:
        print(f"WARNING: {len(changed)} file(s) in {', '.join(FOLDERS)} differ from commit {commit[:7]}, "
              "so the commit alone does not describe this bundle. Commit them and run this again:")
        for line in changed:
            print("   ", line)
    print("Next: upload it as a new version of the project's Kaggle dataset, in place of the old files.")


if __name__ == "__main__":
    main()
