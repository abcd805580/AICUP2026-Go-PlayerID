"""產生競賽一要交給使用者的兩個檔案，檔名都帶版本（版本只寫在 src/task1_version.py）：

    dist/AICUP2026_Go_task1_code_v<版本>.zip       上傳到 Google Drive 的「比賽」資料夾
    dist/AICUP2026_Go_Task1_Colab_v<版本>.ipynb   在 Colab「檔案 → 上傳筆記本」打開

    python -m src.task1_release

zip 只放競賽一的檔案，路徑相對於 code/（notebook 第 0 節直接解壓到 code/），
不放共用程式（那些由競賽二的 AICUP2026_Go_code_v<版本>.zip 安裝）。
檔名以 task1_ 開頭，所以競賽二的 make_release.py 不會把它打包進共用 zip。
"""

from __future__ import annotations

import runpy
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.task1_version import TASK1_VERSION  # noqa: E402


def task1_files() -> list[Path]:
    files = sorted((ROOT / "src").glob("task1_*.py"))
    files += [ROOT / "tests" / "test_task1.py", ROOT / "notebooks" / "build_task1_notebook.py"]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"缺檔：{missing}")
    return files


def main():
    ver = TASK1_VERSION
    runpy.run_path(str(ROOT / "notebooks" / "build_task1_notebook.py"))   # notebook 先跟著版本重建
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zpath = dist / f"AICUP2026_Go_task1_code_v{ver}.zip"
    files = task1_files()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
    nb = dist / f"AICUP2026_Go_Task1_Colab_v{ver}.ipynb"
    shutil.copyfile(ROOT / "notebooks" / "AICUP2026_Go_Task1_Colab.ipynb", nb)
    print(f"v{ver}")
    print(f"  {zpath.name}（{len(files)} 個檔案，{zpath.stat().st_size / 1024:.0f} KB）")
    print(f"  {nb.name}")


if __name__ == "__main__":
    main()
