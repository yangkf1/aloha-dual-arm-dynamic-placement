"""Offline first setup and launch on CPython 3.13 x64 for Windows."""
from hashlib import sha256
from pathlib import Path
import os
import platform
import sys
import subprocess
import venv

ROOT=Path(__file__).resolve().parent


def verify():
    sums=ROOT/"SHA256SUMS.txt"
    if not sums.exists():
        return
    files=0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line:continue
        digest,filename=line.split("  ",1)
        path=(ROOT/filename).resolve()
        if (not path.is_relative_to(ROOT) or not path.is_file() or
                sha256(path.read_bytes()).hexdigest()!=digest):
            raise SystemExit(f"Archive integrity error for {filename}. Extract the complete archive first.")
        files+=1
    print(f"Verified {files} files.",flush=True)


def main():
    verify()
    if sys.argv[1:]==["--verify-only"]:
        return
    if sys.version_info[:2]!=(3,13) or sys.platform!="win32" or sys.maxsize<=2**32 or platform.machine().lower() not in ("amd64","x86_64"):
        raise SystemExit("The bundled lock targets Windows x64 with CPython 3.13. See README.md for manual setup.")
    dest=ROOT/".bench-env"
    path=dest/"Scripts"/"python.exe"
    if not dest.exists():
        venv.EnvBuilder(with_pip=True).create(str(dest))
    if not path.is_file():
        raise SystemExit(f"An incomplete virtual environment exists in {dest}. Extract to a fresh folder.")
    env={**os.environ,"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONUTF8":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    env.pop("PYTHONHOME",None)
    env.pop("PYTHONPATH",None)
    lock=ROOT/"locked.txt"
    marker=dest/"bench-lock.sha256"
    h=sha256(lock.read_bytes()).hexdigest()
    wheels=ROOT/"wheels"
    offline=["--no-index","--find-links",str(wheels)] if wheels.is_dir() else []
    def launch(*args):
        subprocess.run([str(path),"-B",*args],check=True,cwd=ROOT,env=env)
    if not marker.exists() or marker.read_text().strip()!=h:
        launch("-m","pip","install","--disable-pip-version-check","--require-hashes",
               "--only-binary=:all:","--no-compile",*offline,"-r",str(lock))
        launch("-m","pip","check","--disable-pip-version-check")
        marker.write_text(h+"\n")
    if sys.argv[1:]!=["--setup-only"]:
        launch("run_demo.py",*sys.argv[1:])


if __name__=="__main__":
    main()

