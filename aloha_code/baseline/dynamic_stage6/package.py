"""Build a portable archive for in-group reproduction."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from evaluate import ROOT, source_fingerprints, verify_lock


EXTRAS = (
    "dynamic_stage6/README.md", "dynamic_stage6/audit.py", "dynamic_stage6/figures.py",
    "dynamic_stage6/source_lock.json", "dynamic_stage6/requirements.txt", "dynamic_stage6/requirements-plots.txt",
    "dynamic_stage5/README.md", "stage2_design/action_contract.csv",
    "transfer_project/README-Transfer.md", "transfer_project/ALOHA/LICENSE",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    verify_lock()
    members = sorted(set(source_fingerprints()) | set(EXTRAS))
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in members:
            archive.write(ROOT / entry, entry)
        archive.writestr("README.md", (ROOT / "dynamic_stage6/README.md").read_bytes())
    with ZipFile(output) as archive:
        if corrupted := archive.testzip():
            raise RuntimeError(f"Corrupt archive member: {corrupted}")
    print(f"{len(members) + 1} files: {output}")


if __name__ == "__main__":
    main()
