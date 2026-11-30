"""競賽一程式的版本。每次發佈新版就更新日期（同一天第二版加 b、c…，例如 2026-10-21b）。

notebook 第 0 節會比對這個版本和 notebook 自己的版本，不一樣就停下來說要換哪個檔。
發佈：python -m src.task1_release（檔名的版本也從這裡來）
"""

TASK1_VERSION = "2026-11-23b"
NEED_SHARED = "2026-11-12b"  # 需要的共用程式（競賽二維護，src/__init__.py 的 CODE_VERSION）最低版本
