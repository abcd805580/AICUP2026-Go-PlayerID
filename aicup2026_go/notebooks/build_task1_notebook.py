"""產生 notebooks/AICUP2026_Go_Task1_Colab.ipynb（競賽一：玩家辨識）。

改流程時改這個檔，比直接編輯 ipynb 安全。發佈給使用者時用

    python -m src.task1_release

它會重建 notebook，並在 dist/ 產生帶版本號的 zip 與 notebook（版本只寫在 src/task1_version.py）。

每一格的「你應該看到」數字，都是 2026-10-02 / 10-06 在官方訓練集 v1.0 上實測的結果
（同一份 packed/train、同樣的 seed，重跑會得到完全相同的數字）。
"""

import json
import re
from pathlib import Path

_VER = (Path(__file__).resolve().parents[1] / "src" / "task1_version.py").read_text(encoding="utf-8")
VERSION = re.search(r'TASK1_VERSION\s*=\s*"([^"]+)"', _VER).group(1)
NEED_SHARED = re.search(r'NEED_SHARED\s*=\s*"([^"]+)"', _VER).group(1)
ZIP_NAME = f"AICUP2026_Go_task1_code_v{VERSION}.zip"
NB_NAME = f"AICUP2026_Go_Task1_Colab_v{VERSION}.ipynb"
SHARED_NAME = f"AICUP2026_Go_code_v{NEED_SHARED}.zip"

BASE = "/content/drive/MyDrive/比賽"          # 使用者在 Drive 建的資料夾
PROJ = f"{BASE}/AICUP2026_Go"                # 這個競賽的所有東西都放這裡

CELLS = [
    ("md", f"""# AI CUP 2026 圍棋 · 競賽一（玩家辨識）— Colab 完整流程（v{VERSION}）

給一位玩家的 5～20 盤棋，從 400 位候選人（每人 100 盤）裡排出最可能的 5 人。
這份 notebook 從頭帶你跑一次：準備資料 → 看懂資料 → 建模擬考場 → 評估 → 壓力測試 →
官方格式彩排 → 11/04 交卷。

* **不需要 GPU。** 執行階段選 **CPU** 就好（執行階段 → 變更執行階段類型 → CPU），A100 額度留給競賽二。
* 第一次從頭跑完約 **30～40 分鐘**；之後重跑大多走快取，幾分鐘就好。
* **每一格都附「你應該看到」的數字。** 這些數字是在同一份資料、同樣的 seed 下實測的，
  重跑會完全一樣。對不上就停下來，把輸出貼回對話。
* 每一格都可以原封不動重跑：做過的會跳過或讀快取。

本地模擬分數 vs 官方 baseline（public 排行榜）：

| 方法 | 分數 |
|---|---|
| 官方 baseline（CNN + triplet loss） | 0.2845 |
| 本 notebook 的開局指紋（只用 CPU） | 模擬 0.98 |

---

## 開始前（約 3 分鐘）

**Drive 只放程式 zip 和資料；這份 notebook 直接上傳到 Colab，不用放 Drive。**

1. 到 [drive.google.com](https://drive.google.com)，進入你建好的 **`我的雲端硬碟/比賽/`**，把 zip 拖進去，**不要解壓縮**：

   | 檔案 | 在你電腦的哪裡 |
   |---|---|
   | **`{ZIP_NAME}`**（競賽一程式） | 你電腦上放競賽一檔案的資料夾 |
   | **`{SHARED_NAME}`** 或更新的版本（共用程式，競賽二維護） | 你電腦上放共用程式的資料夾；照競賽二的指示傳過就不用再傳 |

2. 打開 [colab.research.google.com](https://colab.research.google.com)，選單 **檔案 → 上傳筆記本**，
   選你電腦裡的 **`{NB_NAME}`**。
   （Colab 會自動在 Drive 的「Colab Notebooks」資料夾留一份副本，這是 Colab 的預設做法，和「比賽」資料夾無關。）
3. 選單 **執行階段 → 變更執行階段類型**，選 **CPU**，按儲存。

**版本規則**：檔名裡的 `_v日期` 就是版本。這份 notebook 是 **v{VERSION}**，必須搭配同版本的競賽一程式 zip；
第 0 節會檢查，對不上就停下來告訴你該換哪個檔。
「比賽」裡同時有好幾版 zip 沒關係，第 0 節會自動挑版本最新的那個；Drive 自動改名成「… (1).zip」也認得。

整份跑完之後，`比賽/` 底下會長成這樣（全部由 notebook 自動建立，Drive 約需 1GB 空間）：

```
比賽/
├── AICUP2026_Go_code_v{NEED_SHARED}.zip         ← 共用程式（競賽二維護）
├── AICUP2026_Go_task1_code_v{VERSION}.zip   ← 競賽一程式
└── AICUP2026_Go/
    ├── code/                    ← 兩個 zip 解壓後的程式（第 0 節自動安裝）
    ├── raw_official/            ← 官方訓練資料 tar（214MB，第 2 節下載）
    │   └── tests/               ← 11/04 公布的測試資料放這裡
    ├── packed/train/            ← 打包好的訓練集（約 450MB，第 2 節）
    ├── packed/task1_sim_s0, s1/ ← 模擬考場（第 4 節）
    ├── checkpoints_task1/       ← 實驗紀錄（experiments.json）與快取
    └── predictions/             ← 11/04 之後的 submission
```"""),

    ("md", "## 0. 掛載 Drive、放好程式碼"),
    ("code", "from google.colab import drive\n"
             "drive.mount('/content/drive')\n"
             "\n"
             "import os\n"
             f"BASE = '{BASE}'\n"
             "assert os.path.isdir(BASE), f'找不到 {BASE}：請確認 Drive 上有一個叫「比賽」的資料夾，而且在「我的雲端硬碟」第一層'\n"
             "PROJ = f'{BASE}/AICUP2026_Go'\n"
             "CODE = f'{PROJ}/code'\n"
             "T1 = f'{PROJ}/checkpoints_task1'          # 競賽一的實驗紀錄，不要寫到 checkpoints/\n"
             "CACHE = f'{T1}/cache'\n"
             "P = f'{PROJ}/packed'                    # 打包好的資料（訓練集、模擬考場、測試題）\n"
             "for d in ['packed', 'predictions', 'checkpoints_task1/cache', 'raw_official/tests']:\n"
             "    os.makedirs(f'{PROJ}/{d}', exist_ok=True)\n"
             "print('Drive 已掛載:', PROJ)"),
    ("code", "# 安裝程式碼。「比賽」裡可能同時有好幾版 zip，各挑版本最新的那個；zip 換了才重裝。\n"
             "# 只覆蓋同名檔案、不刪除其他檔案，所以兩個競賽的程式可以並存在 code/。\n"
             "# 共用程式的挑法與標記檔和競賽二的 notebook 完全相同，兩份 notebook 誰先跑都可以。\n"
             "import glob, re\n"
             f"NB_VERSION = '{VERSION}'      # 這份 notebook 的版本：競賽一程式必須是同一版\n"
             f"NEED_SHARED = '{NEED_SHARED}'     # 需要的共用程式最低版本\n"
             "\n"
             "def _zip_key(p):   # 依檔名的 _v日期 排序；沒寫版本的舊檔排最前面；Drive 自動加的「 (1)」不影響\n"
             "    m = re.search(r'_v(\\d{4}-\\d{2}-\\d{2}[a-z]?)', os.path.basename(p))\n"
             "    return (m.group(1) if m else '', os.path.getmtime(p))\n"
             "\n"
             "def install(pattern, marker_name, inner, clean=''):\n"
             "    zips = sorted(glob.glob(f'{BASE}/{pattern}'), key=_zip_key)\n"
             "    if not zips:\n"
             "        print(f'「比賽」裡沒有 {pattern}'); return\n"
             "    z = zips[-1]\n"
             "    st = os.stat(z)\n"
             "    sig = f'{st.st_size}-{int(st.st_mtime)}'\n"
             "    marker = f'{CODE}/{marker_name}'\n"
             "    if os.path.exists(marker) and open(marker).read() == sig:\n"
             "        print(f'{os.path.basename(z)}：已是最新版，不用重裝')\n"
             "    else:\n"
             "        !rm -rf /content/_unzip && mkdir -p /content/_unzip && unzip -q -o \"{z}\" -d /content/_unzip\n"
             "        if clean:   # 只清掉自己的舊檔，裝進來的就和 zip 完全一致\n"
             "            !rm -f {clean}\n"
             "        !mkdir -p \"{CODE}\" && cp -r /content/_unzip/{inner}. \"{CODE}/\"\n"
             "        open(marker, 'w').write(sig)\n"
             "        print(f'{os.path.basename(z)}：已安裝')\n"
             "    if len(zips) > 1:\n"
             "        print('  （「比賽」裡還有其他版本，可以留著：', '、'.join(os.path.basename(x) for x in zips[:-1]), '）')\n"
             "\n"
             "def _version(path, key):\n"
             "    if os.path.exists(path):\n"
             "        for line in open(path, encoding='utf-8'):\n"
             "            if line.startswith(key):\n"
             "                return line.split('=')[1].split('#')[0].strip().strip('\\'\"')\n"
             "    return '0'\n"
             "\n"
             "install('AICUP2026_Go_code*.zip', '.installed_from_zip', 'aicup2026_go/')\n"
             "install('AICUP2026_Go_task1_code*.zip', '.installed_task1_from_zip', '',\n"
             "        clean=f'\"{CODE}\"/src/task1_*.py \"{CODE}\"/tests/test_task1.py')\n"
             "\n"
             "# 版本檢查：notebook 和程式對不上，後面會出現看不懂的錯誤，所以在這裡就擋下來\n"
             "shared_ver = _version(f'{CODE}/src/__init__.py', 'CODE_VERSION')\n"
             "task1_ver = _version(f'{CODE}/src/task1_version.py', 'TASK1_VERSION')\n"
             "if shared_ver < NEED_SHARED:\n"
             "    raise SystemExit(f'共用程式版本 {shared_ver} 太舊，需要 {NEED_SHARED} 以上：'\n"
             "                     f'請把 AICUP2026_Go_code_v{NEED_SHARED}.zip（或更新的版本）上傳到「比賽」，再重跑這格')\n"
             "if task1_ver < NB_VERSION:\n"
             "    raise SystemExit(f'競賽一程式是 v{task1_ver}，比這份 notebook（v{NB_VERSION}）舊：'\n"
             "                     f'請把 AICUP2026_Go_task1_code_v{NB_VERSION}.zip 上傳到「比賽」，再重跑這格')\n"
             "if task1_ver > NB_VERSION:\n"
             "    raise SystemExit(f'競賽一程式是 v{task1_ver}，比這份 notebook（v{NB_VERSION}）新：'\n"
             "                     f'請改用 AICUP2026_Go_Task1_Colab_v{task1_ver}.ipynb（在 Colab「檔案 → 上傳筆記本」）')\n"
             "print(f'版本一致：notebook v{NB_VERSION}｜競賽一程式 v{task1_ver}｜共用程式 v{shared_ver}')\n"
             "# 你應該看到：兩個 zip 各一行「已安裝」（或「已是最新版」），最後一行「版本一致」"),
    ("code", "# 這格不做事，只回報現況。每次開新 session 先按這格，就知道該從哪一節接下去。\n"
             "import json\n"
             "def look(path, what, need='.stamp.json'):\n"
             "    ok = os.path.exists(os.path.join(path, need))\n"
             "    print(f\"[{'v' if ok else ' '}] {what}\")\n"
             "look(f'{PROJ}/packed/train', '第 2 節：訓練集已打包（Drive）', 'meta.json')\n"
             "look('/content/data/train', '第 2 節：已複製到本機（每個 session 都要做）', 'meta.json')\n"
             "look(f'{PROJ}/packed/task1_sim_s0', '第 4 節：模擬考場 s0', 'pool.npz')\n"
             "look(f'{PROJ}/packed/task1_sim_s1', '第 4 節：模擬考場 s1', 'pool.npz')\n"
             "look(T1, '第 5 節以後：有實驗紀錄', 'experiments.json')"),

    ("md", """## 1. 安裝與測試（約 1 分鐘）

先確認程式在這台機器上是對的，再碰真資料。兩套測試都不需要真資料：

* `test_go_core`：競賽二留下的核心檢查（提子、特徵、計分、棋譜解析）。
* `test_task1`：競賽一的檢查（模擬考場不洩漏、計分等於官方公式、對稱正規化、提交檢查會擋下無效檔）。

**你應該看到**：`47 passed, 0 failed` 和 `62 passed, 0 failed`。有任何 FAIL 就先停。"""),
    ("code", "!pip install -q numba\n"
             "os.environ['NUMBA_CACHE_DIR'] = f'{PROJ}/.numba_cache'\n"
             "%cd {CODE}\n"
             "!python -m tests.test_go_core | tail -1\n"
             "!python -m tests.test_task1 | tail -1"),

    ("md", """## 2. 訓練資料（第一次約 5～8 分鐘，之後約 30 秒）

訓練集和競賽二共用：100 萬盤、8,007 位玩家。第一次會做四件事：

1. 從官方 GitHub 下載 `aicup2026_go_training.tar.xz`（214MB）存到 Drive 的 `raw_official/`。
2. 用 SHA-256 確認檔案完整。**你應該看到** `aicup2026_go_training.tar.xz: OK`。
3. 解壓到這台機器的本機硬碟（1.3GB，不佔 Drive）。
4. 打包成 `packed/train`（約 450MB），存回 Drive。之後的 session 都直接用它，不用再下載。

**為什麼要複製到本機**：Colab 掛載的 Drive 走網路，直接讀會慢很多。
`/content/data` 是這台機器自己的硬碟，**每次開新 session 都要重新複製一次**，就是這一節的第二格（約 30 秒）。"""),
    ("code", "# 只有 Drive 上還沒有 packed/train 時才會真的做事\n"
             "if not os.path.exists(f'{PROJ}/packed/train/meta.json'):\n"
             "    URL = 'https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/latest/download/aicup2026_go_training.tar.xz'\n"
             "    SHA = '959ebc602b9638d665cb063a6269e0d5aef73956b77913e725763eb335ced94b'\n"
             "    os.makedirs(f'{PROJ}/raw_official', exist_ok=True)\n"
             "    !cd {PROJ}/raw_official && [ -f aicup2026_go_training.tar.xz ] || wget -q {URL}\n"
             "    !cd {PROJ}/raw_official && echo '{SHA}  aicup2026_go_training.tar.xz' | sha256sum -c -\n"
             "    # 解壓到本機（快、不佔 Drive）。會有一堆 LIBARCHIVE.xattr 警告，是 Mac 打包留下的，無害，所以藏起來\n"
             "    !mkdir -p /content/raw && tar xf {PROJ}/raw_official/aicup2026_go_training.tar.xz -C /content/raw 2>/dev/null\n"
             "    !python -m src.sgf_to_packed --input /content/raw/training --out /content/data/train | tail -1\n"
             "    !mkdir -p {PROJ}/packed/train && cp -r /content/data/train/. {PROJ}/packed/train/\n"
             "    print('打包完成，已存回 Drive')\n"
             "else:\n"
             "    print('Drive 上已有 packed/train，跳過下載與打包')"),
    ("code", "import json      # 這格可以單獨跑（不依賴前一格「回報現況」的 import）\n"
             "!mkdir -p /content/data/train && cp -ru {PROJ}/packed/train/. /content/data/train/\n"
             "m = json.load(open('/content/data/train/meta.json'))\n"
             "print('盤數', m['num_games'], '| 玩家', m['num_sets'], '| 平均手數', m['mean_game_length'])\n"
             "print('各等級盤數', set(m['label_counts'].values()), '| 無標籤', m['unlabeled'],\n"
             "      '| 黑白不交替的棋譜', m['games_with_non_alternating_colors'])\n"
             "# 你應該看到：盤數 1000000 | 玩家 8007 | 平均手數 221.9\n"
             "#            各等級盤數 {100000} | 無標籤 0 | 黑白不交替的棋譜 0"),

    ("md", """## 3. 先用眼睛看資料：為什麼這題能做到很高分

在寫任何模型之前，先問一個問題：**同一個人下棋，有什麼東西是固定的？**

圍棋的開局選擇很大程度是習慣。下面這格看兩件事：

1. 全體玩家執黑時，第一手最常下在哪。
2. 每位玩家「自己最常下的第一手」，佔他所有棋局的比例。

**你應該看到**（約 15 秒）：

* 全體：(3,15) 佔 0.552、(3,16) 佔 0.198。超過一半的人第一手都下同一點，所以「第一手下 (3,15)」幾乎不能分辨是誰。
* 每位玩家執黑時，「最常下的第一手」佔比的中位數是 0.95：一般玩家 95% 的棋局第一手都一樣。執白時是 0.75，因為要回應對手。

**這兩個數字就是整個方法的出發點。** 一個人的習慣很固定，但大家的習慣有重疊。
所以要比的是「這位候選人的習慣，在全體裡有多罕見」，而不是單純「像不像」。"""),
    ("code", "!python -m src.task1_sim habits --data /content/data/train"),

    ("md", """## 4. 建模擬考場（約 1 分鐘）

**11/04 之前沒有測試題，也沒有候選庫。** 所以要在訓練集上照官方題型自己出考卷，
這樣算出來的分數才能和排行榜對照：

1. 從 ≥120 盤的玩家中，每個等級抽 40 位，共 400 位。這些人的**所有**棋譜都不能拿來估任何統計量（開放集，最保守）。
2. 每位隨機取 100 盤當候選庫，再從剩下的棋譜抽 5～20 盤當題目，每人一題，共 400 題。
3. 用官方公式計分：正解排第 1～5 名分別得 1 / 0.368 / 0.135 / 0.050 / 0.018 分，不在前 5 名得 0。

建兩個考場：**s0 用來調參數，s1 只用來確認**。兩個考場的玩家完全不重疊。
如果一個方法只在 s0 好、在 s1 掉很多，就是對 s0 過擬合了。

`selftest` 用三種假答案確認計分寫對了：作弊（直接給正解）應得 1.0，正解固定在第 3 名應得 e⁻² = 0.1353，
亂猜應約 0.004，題目和候選棋譜的重疊盤數應為 0。

**你應該看到**：`players_per_level` 每級都是 40；s1 那兩行是 `"n_avoid": 400` 和 `"n_players": 400`（和 s0 完全不重疊）；兩個 selftest 都印 `PASS`。"""),
    ("code", "P = f'{PROJ}/packed'\n"
             "!python -m src.task1_sim build --data /content/data/train --out {P}/task1_sim_s0 --seed 0 | tail -14\n"
             "!python -m src.task1_sim build --data /content/data/train --out {P}/task1_sim_s1 --seed 1 --avoid {P}/task1_sim_s0 \\\n"
             "    | grep -E 'n_avoid|n_players|跳過'\n"
             "!python -m src.task1_sim selftest --pool {P}/task1_sim_s0\n"
             "!python -m src.task1_sim selftest --pool {P}/task1_sim_s1"),

    ("md", """## 5. 第一層：開局指紋（每個考場約 5 分鐘）

每一盤棋只看**目標玩家自己的手**，抽出幾種「習慣」，每一手記成一個 token：

| 代號 | 記什麼 | 抓到的習慣 |
|---|---|---|
| `o1` | （第幾手, 下在哪） | 慣用的起手點 |
| `o2` | （第幾手, 對手上一手, 我這一手） | 怎麼回應對手 |
| `o3` | （到上一手為止的整串開局, 我這一手） | 熟悉的開局套路 |
| `abs` | （階段, 下在哪） | 全盤常下的位置 |
| `rel` | （階段, 相對對手上一手的位移） | 跟著下或脫先 |
| `style` | 競賽二的 37 維風格特徵 + LDA | 落點離邊線的分布、與對手前一手的距離 |

`o1`～`o3` 只看前 10 手（看到前 20、30 手實測反而變差，後面的手太分散）。

**怎麼比**：每位候選人用他 100 盤的 token 次數建一個機率模型，
再以全體玩家的分布當「先驗」平滑（`lm_*`）。一題的分數是「這些棋由這位候選人下出來的機率，
比一般人下出來的機率高多少」的對數總和。罕見的個人習慣給很多證據，大家都會的選擇幾乎不給證據，
而且證據隨題目盤數自然累加。另外也算 TF-IDF cosine（`tfidf_*`）。
最後每種訊號在 400 位候選人間標準化，加權相加，取前 5 名。

**三個對照視窗**：`all` 是整盤；`first30` 只看前 30 手；`skip30` 去掉前 30 手。
沒有這三個數字，就不知道模型到底學到了什麼。

**你應該看到（s0）**：`all` 0.9856、`first30` 0.9541、`skip30` 0.2257。
「單一訊號」那行是每個訊號單獨用時的分數，最強的是 `lm_o2`（約 0.94）。"""),
    ("code", "!python -m src.task1_fingerprint eval --data /content/data/train --pool {P}/task1_sim_s0 \\\n"
             "    --cache {CACHE} --ckpt-root {T1} --name fp_v2_s0"),
    ("md", """**怎麼讀這個結果**

* `all` 和 `first30` 只差 0.03，`skip30` 只剩 0.23：**分數幾乎全來自開局**。
  這和西洋棋的文獻一致（只看開局就有 P@1 92.9%）。
* `按盤數` 是依題目盤數分組的分數。5～8 盤的題目比 15～20 盤的低一些，這很合理：證據比較少。
* 官方 baseline 只有 0.2845，是因為它只看「最近 8 手的盤面」，不知道現在是第幾手，又對全盤平均，開局的訊號被稀釋掉了。

**接著在 s1 確認。** 權重是在 s0 上調的，s1 完全沒參與。
**你應該看到（s1）**：`all` 0.9793、`first30` 0.9523、`skip30` 0.2047。
和 s0 只差 0.006，代表權重沒有過擬合到 s0。"""),
    ("code", "!python -m src.task1_fingerprint eval --data /content/data/train --pool {P}/task1_sim_s1 \\\n"
             "    --cache {CACHE} --ckpt-root {T1} --name fp_v2_s1"),

    ("md", """## 6. 壓力測試：如果官方測試題和模擬不一樣（約 4 分鐘）

模擬分數再高，也只代表「官方題目是用同樣方式出的」這個前提成立。有三個可能不成立的地方：

| 情況 | 會怎樣 | 怎麼處理 |
|---|---|---|
| 測試棋譜被隨機旋轉/翻轉 | 「絕對座標」的習慣對不上 | 改用 `--canon` |
| 棋譜不是從第 1 手開始（截斷） | 開局訊號變成雜訊，只剩約 0.02 | 改用備案模式 `--fallback` |
| 題目和候選庫只有單一執色，而且兩邊相反 | 執黑和執白的開局完全不同，約剩 0.2 | 改用備案模式 `--fallback` |

11/04 當天不用自己判斷：第 9 節的 `firstmove` 檢查會直接印出該用哪個模式。

`--stress-sym 7`：把候選和題目的每一盤都隨機做一種對稱變換，模擬主辦方做過資料增強。
`--canon`：每一盤先轉到同一個標準方向再抽 token（對稱正規化）。
這樣同一套開局不管被怎麼轉，都會變成同一串；代價是失去「偏好哪個角」的資訊。

**你應該看到（s0）**：
* 對稱正規化版：0.9732。只比原版少 0.012。
* 原版遇上被旋轉/翻轉的題目：0.8696。罕見的點換了方向還是罕見，所以沒有全崩，但掉了 0.12。"""),
    ("code", "!python -m src.task1_fingerprint eval --data /content/data/train --pool {P}/task1_sim_s0 --windows all \\\n"
             "    --canon --cache {CACHE} --ckpt-root {T1} --name fp_v2_canon_s0\n"
             "!python -m src.task1_fingerprint eval --data /content/data/train --pool {P}/task1_sim_s0 --windows all \\\n"
             "    --stress-sym 7 --cache {CACHE} --ckpt-root {T1} --name fp_v2_abs_stress_s0"),

    ("md", """### 備案模式 `--fallback`（選用，約 15 分鐘）

截斷和執色相反這兩種情況，開局指紋都會失效。備案模式改用**不依賴開局、不分黑白**的特徵：

* **局部棋形**：每一手落子點周圍 3x3、5x5 的形狀（我方子 / 對方子 / 空點 / 盤外，3x3 還記相鄰棋串剩幾口氣）。
  記的是「我方 / 對方」而不是黑白，所以同一個人執黑、執白愛下的形狀可以互相對照；
  也對 8 種旋轉翻轉做正規化。
* **風格統計**：第 5 節那 37 維，權重加重。

這一格建一個「執色相反」的考場（候選庫全是一種執色、題目全是另一種），
再分別用預設模式和備案模式評估「執色相反」與「截斷 30 手」（`trunc30`：真的砍掉前 30 手，從空棋盤重播）兩種情況。
備案特徵每一手都要重播盤面，所以比較慢。

**你應該看到**（本地模擬；權重在 s0 / cs0 上調、在 s1 / cs1 上確認過）：

| 情況 | 預設模式 | 備案模式 |
|---|---|---|
| 執色相反（cs0） | 0.1575 | **0.7244** |
| 截斷 30 手（s0） | 0.0299 | **0.4191** |

正常情況下**不要**用備案模式：s1 上預設 0.9793、備案只有 0.8481。"""),
    ("code", "!python -m src.task1_sim build --data /content/data/train --out {P}/task1_sim_cs0 --seed 0 --color-split \\\n"
             "    | grep -E 'n_players|跳過'\n"
             "for mode, tag in [('', 'fp_v2'), ('--fallback', 'fb')]:\n"
             "    !python -m src.task1_fingerprint eval --data /content/data/train --pool {P}/task1_sim_cs0 --windows all \\\n"
             "        {mode} --cache {CACHE} --ckpt-root {T1} --name {tag}_colorsplit_cs0 | grep score\n"
             "    !python -m src.task1_fingerprint eval --data /content/data/train --pool {P}/task1_sim_s0 --windows trunc30 \\\n"
             "        {mode} --cache {CACHE} --ckpt-root {T1} --name {tag}_trunc30_s0 | grep score"),

    ("md", """## 7. 官方格式彩排（約 5 分鐘）

11/04 只有 3 週、每天 5 次上傳，不能把第一次上傳當除錯。所以先把模擬考場**匯出成和官方一模一樣的 CSV**，
用正式的提交工具完整跑一次：

1. `export-sim`：s0 當 public、s1 當 private，寫出官方檔名的題目與候選庫 CSV，另附答案檔。
2. `predict`：讀 CSV → 打包 → 算分 → 寫出 800 列的 `submission_player.csv`，並做上傳前檢查
   （800 列、每題 5 人不重複、`pub_` 題只填 `pub_p_` 玩家、沒有缺題）。
3. `score`：用答案檔計分。
4. `firstmove`：11/04 當天要對官方資料跑的格式檢查，這裡先看「正常資料」長什麼樣子。

`--exclude-pool` 只有彩排時要加：模擬考場的玩家本來就在訓練集裡，背景統計必須排除他們，否則等於偷看答案。
**正式推論不要加。**

彩排檔案放在 `/content/rehearsal`（本機，不佔 Drive 空間；session 結束就消失，沒關係）。

**你應該看到**：`提交前檢查：全部通過`、`public: 0.9790`、`private: 0.9762`，
`firstmove` 四行都是「和訓練集一致」（角上 3～4 線約 0.98、平均約 222 手、對稱比約 0.83、單色比例 0.01～0.04）。"""),
    ("code", "R = '/content/rehearsal'\n"
             "!python -m src.task1_submit export-sim --data /content/data/train \\\n"
             "    --pub {P}/task1_sim_s0 --priv {P}/task1_sim_s1 --out {R}/tests\n"
             "!python -m src.task1_submit predict --train /content/data/train --tests {R}/tests --work {R}/work \\\n"
             "    --out {R}/submission_player.csv --cache {CACHE} \\\n"
             "    --exclude-pool {P}/task1_sim_s0 {P}/task1_sim_s1 2>&1 | tail -3\n"
             "!python -m src.task1_submit score --tests {R}/tests --submission {R}/submission_player.csv\n"
             "!python -m src.task1_submit firstmove --train /content/data/train --work {R}/work"),

    ("md", "## 8. 實驗紀錄\n\n"
           "每次 `eval` 都會登記在 `checkpoints_task1/experiments.json`。兩週後回頭看，這張表就是「哪組設定有效」的唯一依據。"),
    ("code", "!python -m src.run_registry --dir {T1} --sort updated"),

    ("md", """## 9. 11/04 當天：交第一份 submission

**提醒**：報名截止是 **11/03（二）23:59:59**，11/04 前務必確認已在 AI CUP 平台完成報名。
上傳期間是 11/04（三）11:00 ～ 11/24（二）23:59:59。要官方正式回覆的問題，請用競賽頁面公告的表單（官方簡報的說法）。

**11/11 官方更新測試集**（v2026-11-12 起）：除了原本的 public / private（各 400 題，只有黑棋，候選 400 人 × 100 盤），
多了 **public2 / private2**（`player_identification_test2_*.csv`、`player_identification_candidates2_*.csv`，
各 400 題、每題 1/2/3/5 盤、黑白混合，候選 600 人 × 10 盤）。**四份都要預測，提交檔 1,600 列**；
只交 800 列的舊格式會被判無效。Public 分數 = 原 public 與新 public 兩組的平均。

1. 從 AIdea 競賽頁下載更新版測試資料，把 `tests/` 裡玩家辨識的 **8 個 CSV**（原本 4 個 + `test2` / `candidates2` 4 個）放進
   Drive 的 `比賽/AICUP2026_Go/raw_official/tests/`。
   官方 README 和官方簡報寫的檔名不一樣（例如 `player_identification_test_public.csv` 與 `player_test`），
   所以**不用改檔名**：下面第一格會依表頭、檔名關鍵字與 ID 前綴（`pub_`／`priv_`／`pub2_`／`priv2_`）自動找出這 8 個檔，
   並印出它認的是哪幾個，請看一眼對不對。缺 `test2`／`candidates2` 時會停下來提醒。
2. 依序跑第 0、1 節，以及第 2 節的「複製到本機」那格。
3. 跑下面第一格（格式檢查）。最後一行會印出 **`建議：MODE = '…'`**：
   * `MODE = ''`：測試資料和訓練集一致，用預設模式（v2026-11-05 起是 fp_v3：開局指紋＋棋形）。
     官方測試集候選與題目**都只有黑棋**，執色一致，也是這個建議。
   * `MODE = '--canon'`：測試棋譜被旋轉/翻轉過。
   * `MODE = '--fallback'`：測試棋譜被截斷，或題目與候選庫都只有單一執色而且顏色相反。
   * `MODE = '--v2'`：舊版預設 fp_v2（11/05 第一次上傳的設定），只在要重現那一份時用。
   * 預設模式下，Drive 的 `AICUP2026_Go/task1_level/` 有等級機率時，第二格會自動加上 `--level-dir`（v2026-11-05b 起）：
     原測試集的 5 盤題多參考「題目和候選的等級是否一致」（借用競賽二的棋力模型 r06）。等級機率要 GPU 算，
     已經算好的會自動跳過；新增測試集（public2 / private2）第一次要算，跑第二格前面那格「等級機率」（需要 GPU，幾分鐘）。
     v2026-11-12b 起新增測試集也加等級訊號，而且權重大很多（新結構裡指紋弱、等級訊號相對有用；模擬誠實估計新增測試集 +0.056，
     見 README 的 v2026-11-12b 一節）。要回到只加原測試集，在 `MODE` 加 `--no-level-v2`。
   * v2026-11-12c 起新增測試集再加**風格訊號**（借用競賽二 r09 的每盤 186 維特徵＋兩層模型，`src/task1_style.py`）：
     模擬上新增測試集 0.47 → 0.61，比等級訊號（→ 0.52）好很多；有風格特徵的那幾份就不再加等級訊號。
     特徵要 GPU 算（14,200 盤，A100 約 40 分鐘），跑第二格前面那格「風格特徵」；算過會自動跳過。
     另外需要競賽二已經算好的參考玩家特徵檔 `meta/r09_…_ho80/feats_holdout__r09_…_ho80.npz`（r09 沒看過的 794 位玩家）。
   * v2026-11-12d 起新增測試集再加**向量訊號**（同一人判定模型 emb_t2_r02：Transformer 看前 128 手、黑白都用，`src/task1_embed.py`）：
     三個訊號一起（指紋 1、風格 10、向量 3）模擬 0.61 → 0.71。向量已算好放在 Drive `task1_embed/t2r02/`，有就自動用；
     要重算跑「向量」那格（要有 `checkpoints_task1/emb_t2_r02/last.pt`；幾秒）。模型的訓練指令（A100 約 55 分鐘、L4 約 3.6 小時）：
     `python -m src.task1_embed train --data /content/data/train --out {PROJ}/checkpoints_task1/emb_t2_r02 --exclude-players {PROJ}/task1_embed/r09_holdout_players.npy --colors both --steps 24000 --max-hours 8`
   * v2026-11-13b 起新增測試集再加**盤面認人訊號**（`src/task1_cnnid.py`：從競賽二的 r09 接著練、改成認人，看得到盤面）：
     四個訊號一起（指紋 1、風格 8、向量 3、盤面 2）模擬 0.707 → 0.722。向量已算好放在 Drive `task1_embed/cnnid_r02/`，有就自動用；
     要重算跑「盤面認人」那格（要有 `checkpoints_task1/cnnid_r02/last.pt` 和 r09；A100 幾分鐘）。
     訓練是 Drive 的 `task1_embed/cnnid_run.py`（30,000 步）接 `cnnid_run_r02.py`（接著到 90,000 步），A100 共約 3.2 小時。
   * v2026-11-15 起新增測試集的**風格特徵再接上競賽二的 KataGo 棋力模型 k02**（`kata_b18_ft_ho80`，KataGo 人類棋風網路 b18c384 微調）：
     r09 的 186 維＋k02 的 186 維一起進兩層模型，權重改成指紋 1、風格 14、向量 3、盤面 3；模擬誠實估計比 v2026-11-13b +0.018 ± 0.005。
     特徵要 GPU 算，跑「KataGo 特徵」那格（14,200 盤、雙方、4 向對稱；L4 約 7 小時、A100 約 2 小時，每包算完就存，斷了再按會接著算）。
     先抽 200 盤保留玩家重算、和競賽二的參考檔比對（設定不一樣就停）。風格目錄裡有 KataGo 特徵就自動用；`MODE` 加 `--no-kata` 可關掉。
     外部資源：KataGo（MIT 授權）、b18c384nbt-humanv0（KataGo Neural Network License），競賽二的 `src/kata_setup.py` 會準備。
   * v2026-11-16 起新增測試集再加**整組比對訊號**（`src/task1_set.py`）：把每盤已算好的風格（r09＋k02）、兩種向量、手數等
     用小網路一起學成 128 維，題目那幾盤和候選那 10 盤各取平均後比餘弦；用 794 位保留玩家做對比學習，5 個種子平均。
     權重改成指紋 1、風格 10、向量 2、盤面 2、整組 2；模擬誠實估計比 v2026-11-15 +0.007 ± 0.003（換算 Public 約 +0.0035）。
     不用 GPU：第二格第一次會多花幾分鐘在 CPU 上練（練好存在 `checkpoints_task1/cache/set_models_*.pt`，之後直接讀）。
     需要 Drive `task1_embed/t2r02/emb_r09ho.npy`、`task1_embed/cnnid_r02/emb_r09ho.npy`、`task1_embed/r09_holdout_games.npy`（都已有）；
     少任何一個就照 v2026-11-15。`MODE` 加 `--no-set` 可關掉。
   * v2026-11-16b 起再加**候選之間的判別訊號**（`src/task1_disc.py`）：每一份測試集直接拿候選名單（約 600 人 × 10 盤，身分是題目給的）
     訓練多類別邏輯迴歸（輸入：風格 LDA 12 維＋兩種向量），學「這群人彼此怎麼區分」；題目各盤的 log 機率相加當分數。
     只用候選身分、不用題目與答案，public2／private2 各自訓練。權重：指紋 1、風格 10、向量 1、盤面 1、整組 2、判別 2。
     模擬：挑權重的 4 池誠實估計 +0.014 ± 0.004；另外 4 個全新的池（沒拿來挑任何東西）固定配方 +0.013 ± 0.004（4 池都進步）。
     CPU 幾十秒，不用 GPU。`MODE` 加 `--no-disc` 可關掉（回到 v2026-11-16）。
   * v2026-11-19 起兩項改進（新增測試集；12 個模擬池，全新 8 池合計 0.7592 → 0.7885，+0.029 ± 0.003）：
     **盤面認人模型換成 cnnid_r04**（訓練時每盤看 32 手；向量在 Drive `task1_embed/cnnid_r04/`，盤面／整組／判別三個訊號都改用它，權重不變），
     以及**個人化落子訊號**（`src/task1_kpers.py`）：在每個局面比「候選的習慣」能不能把實際那一手預測得比一般人更好，
     每位候選用自己 10 盤擬一個 34 維偏好（只用候選身分），題目每一手的 log 機率比加總，權重 3。
     分數在 Drive `task1_kpers/kpers_r01/`（GPU 那格會自動補算）。`MODE` 加 `--no-disc` 會同時關掉判別與個人化落子。
   * v2026-11-19b：個人化落子的選項特徵改成在訓練玩家身上學（`checkpoints_task1/kpers2_r01/`，r09 凍結，A100 約 50 分鐘），
     候選留 2 盤驗證的每手增益 +0.03 → +0.11、單獨 0.15 → 0.29；權重 3 → 4。模擬（對 v2026-11-19）全新 8 池 +0.0104 ± 0.0025。
     分數在 Drive `task1_kpers/kpers2_r01/`；`--kpers-dir` 指到舊的 `kpers_r01/` 會自動用權重 3。
   * v2026-11-19c：**盤面認人模型換成 cnnid_r05**（r04 接著練，訓練時每盤看 64 手，A100 約 2 小時；向量在 Drive `task1_embed/cnnid_r05/`），
     盤面／整組／判別三個訊號都改用它，權重不變。模擬（對 v2026-11-19b）全新 8 池 +0.0086 ± 0.0018、12 池 +0.0086 ± 0.0015，12 池每一池都進步。
   * v2026-11-20：**個人化落子的選項特徵也看盤面認人主幹**（kpers3_r01：[r09 那一格, cnnid_r05 主幹那一格, 10 等級] → MLP，A100 約 1.6 小時），
     權重 4·PM2 → 8·PM3。模擬（對 v2026-11-19c）全新 8 池 +0.0061 ± 0.0028、12 池 +0.0072 ± 0.0024；分數在 Drive `task1_kpers/kpers3_r01/`。
     cnnid_r06（每盤 96 手）單獨變好但融合沒有進步（全新 8 池 −0.0003 ± 0.0015），不採用。
   * v2026-11-23：**盤面認人向量改成推論時 8 向對稱平均**（cnnid_r05 不重練，`--tta 8`；向量在 Drive `task1_embed/cnnid_r05_tta/`，L4 約 1.3 小時），
     整組比對模型 5 → 10 個種子（predict 時 CPU 約 6～7 分鐘）；權重不變。模擬（對 v2026-11-20）全新 8 池 +0.0057 ± 0.0019、12 池 +0.0046 ± 0.0015。
   * v2026-11-23b：**個人化落子也改成推論時 8 向對稱平均**（kpers3_r01 不重練，`--tta 8`；分數在 Drive `task1_kpers/kpers3_r01_tta/`，L4 約 1 小時），
     權重 8·PM3 → 6·PM3t（只用原本 4 池挑）。模擬（對 v2026-11-23）全新 8 池 +0.0062 ± 0.0025、12 池 +0.0061 ± 0.0021。
   * v2026-11-12e 起**原測試集的 5 盤題**也加風格＋向量（指紋 1、風格 4、向量 0.5，不再加等級；10/15/20 盤題完全不變）：
     模擬（r09 保留玩家，候選 100 盤黑棋）5 盤題 0.950 → 0.964。為了省 GPU，候選每人只抽 20 盤、題目只算 5 盤題
     （各 8,500 盤，A100 約 9 分鐘），抽了哪幾盤存在 `task1_style/sel_*.npy`；向量則全部 4 份都算（幾十秒）。
   * 新增測試集（public2 / private2）自動改用 **fp_t2 權重**：訊號和 fp_v3 一樣，只換融合權重
     （照新增測試集的結構做模擬池學出來的，見 README 的 v2026-11-12 一節）。
4. 把第二格的 `MODE = ''` 改成建議的值（建議是空的就不用改），再跑第二格，產生並下載 submission。
   建議不是空的時候，順便把格式檢查的輸出貼回對話，我們一起確認。
5. 結果和決定寫進計畫書的「交換紀錄」。

**上傳格式**（官方「上傳格式說明」）：一份 `submission_player.csv`，UTF-8、含表頭、逗號分隔，
欄位 `question_id, top_1, top_2, top_3, top_4, top_5`，public、private、public2、private2 合計 **1,600 題**。
以下任何一項不符，該次提交就不計分。`check` 會逐條檢查，全部通過才會印「可以上傳」：

| 規則 | `check` 擋下時的訊息 |
|---|---|
| 1,600 題都要有，不可缺題、重複或出現未知的 question_id | 「缺 N 題」「重複出現」「未知 question_id」「找不到 public2 …」 |
| 每題 5 位不重複的人選，依信心由高到低 | 「未滿 5 人」「有重複」 |
| 人選必須在該題所屬測試集的候選檔裡 | 「不在 …candidates_public.csv 的玩家」 |
| player_id 的 `pub_` / `priv_` / `pub2_` / `priv2_` 前綴要和 question_id 一致 | 「前綴和題目不一致」 |
| 表頭正確、UTF-8、不帶 BOM | 「表頭應為 …」「開頭有 BOM」 |
| question_id 順序與測試檔一致（pub → priv → pub2 → priv2，和官方 sample_submission_player_v2.csv 一樣） | 「順序和測試檔不一致」 |

**不要用 Excel 打開再另存**：Excel 可能會加上 BOM 或改掉 ID 的格式。直接上傳 `predict` 產生的檔案。"""),
    ("code", "# 找測試檔 → 打包 → 格式檢查。檔名不必和 README 一樣（官方簡報的寫法也認得）\n"
             "import subprocess\n"
             "TESTS = f'{PROJ}/raw_official/tests'\n"
             "r = subprocess.run(['python', '-m', 'src.task1_submit', 'locate', '--tests', TESTS],\n"
             "                   cwd=CODE, capture_output=True, text=True)\n"
             "print(r.stdout + r.stderr)\n"
             "HAVE_TESTS = r.returncode == 0\n"
             "if not HAVE_TESTS:\n"
             "    print('還沒有完整的官方測試資料（11/04 公布），這一節先跳過')\n"
             "else:\n"
             "    !python -m src.task1_submit prepare --tests {TESTS} --work {P} 2>&1 | grep -E '已寫入|跳過|BOM|Error'\n"
             "    !python -m src.task1_submit firstmove --train /content/data/train --work {P}"),
    ("code", "# 等級機率（選用，需要 GPU）：Drive 的 task1_level/ 已有、而且和測試題對得上就自動跳過\n"
             "LEVEL = f'{PROJ}/task1_level'\n"
             "R06 = f'{PROJ}/checkpoints/r06_policy_ch192_b10_k8_sym8_180k/last.pt'   # 競賽二的棋力模型\n"
             "import torch\n"
             "if HAVE_TESTS and torch.cuda.is_available() and os.path.exists(R06):\n"
             "    !python -m src.task1_level infer --proj {PROJ} --ckpt {R06}\n"
             "else:\n"
             "    print('沒有 GPU 或找不到 r06：沿用 Drive 上已算好的等級機率（沒有就不加等級訊號）')"),
    ("code", "# 風格特徵（選用，需要 GPU）：競賽二的 r09 算每盤 186 維特徵（新增測試集全部、原測試集只抽 5 盤題與候選每人 20 盤）；已有就自動跳過\n"
             "R09 = 'r09_policy_ch192_b10_k8_sym8_180k_ho80'\n"
             "STYLE = f'{PROJ}/task1_style'\n"
             "STYLE_REF = f'{PROJ}/meta/{R09}/feats_holdout__{R09}.npz'   # r09 沒看過的 794 位玩家（競賽二算好的）\n"
             "import torch\n"
             "if HAVE_TESTS and torch.cuda.is_available() and os.path.exists(f'{PROJ}/checkpoints/{R09}/last.pt'):\n"
             "    !python -m src.task1_style infer --proj {PROJ}\n"
             "else:\n"
             "    print('沒有 GPU 或找不到 r09：沿用 Drive 上已算好的風格特徵（沒有就不加風格訊號）')"),
    ("code", "# 同一人判定模型的每盤向量（選用）：4 份測試集的 8 個打包目錄；Drive 的 task1_embed/t2r02/ 已有就自動跳過\n"
             "EMB = f'{PROJ}/task1_embed/t2r02'\n"
             "if HAVE_TESTS and os.path.exists(f'{PROJ}/checkpoints_task1/emb_t2_r02/last.pt'):\n"
             "    !python -m src.task1_embed embed-tests --proj {PROJ}\n"
             "else:\n"
             "    print('找不到 emb_t2_r02：沿用 Drive 上已算好的向量（沒有就不加向量訊號）')"),
    ("code", "# 盤面認人模型的每盤向量（選用，需要 GPU；L4 約 1.3 小時、A100 約 20 分鐘）：新增測試集 4 包＋保留玩家；Drive 的 task1_embed/cnnid_r05_tta/ 已有就自動跳過\n"
             "# v2026-11-23 起推論時 8 向對稱平均（--tta 8，向量在 task1_embed/cnnid_r05_tta/）；v2026-11-19c～20 是不轉的 task1_embed/cnnid_r05/\n"
             "CNN = f'{PROJ}/task1_embed/cnnid_r05_tta'\n"
             "CNN_CK = f'{PROJ}/checkpoints_task1/cnnid_r05/last.pt'\n"
             "import torch\n"
             "if HAVE_TESTS and torch.cuda.is_available() and os.path.exists(CNN_CK):\n"
             "    !python -m src.task1_cnnid embed-tests --proj {PROJ} --ckpt {CNN_CK} --out-dir {CNN} --tta 8\n"
             "    if not os.path.exists(f'{CNN}/emb_r09ho.npy'):\n"
             "        !python -m src.task1_cnnid embed --ckpt {CNN_CK} --data /content/data/train \\\n"
             "            --games {PROJ}/task1_embed/r09_holdout_games.npy --out {CNN}/emb_r09ho.npy --tta 8\n"
             "else:\n"
             "    print('沒有 GPU 或找不到 cnnid_r05：沿用 Drive 上已算好的向量（沒有就不加盤面認人訊號）')"),
    ("code", "# 個人化落子模型的分數（選用，需要 GPU；A100 約 25 分鐘、L4 約 1 小時）：新增測試集 public2／private2；Drive 的 task1_kpers/kpers3_r01_tta/ 已有就自動跳過\n"
             "# v2026-11-20 起選項特徵用學出來的、而且也看盤面認人主幹（checkpoints_task1/kpers3_r01/last.pt＋cnnid_r05）；\n"
             "# v2026-11-23b 起推論時 8 向對稱平均（--tta 8，分數在 task1_kpers/kpers3_r01_tta/）；v2026-11-20～23 是不轉的 task1_kpers/kpers3_r01/\n"
             "# v2026-11-19b 的在 task1_kpers/kpers2_r01/、v2026-11-19 的 PCA 版在 task1_kpers/kpers_r01/\n"
             "KP = f'{PROJ}/task1_kpers/kpers3_r01_tta'\n"
             "R09_CKPT = f'{PROJ}/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt'\n"
             "KP_HEAD = f'{PROJ}/checkpoints_task1/kpers3_r01/last.pt'\n"
             "KP_ID = f'{PROJ}/checkpoints_task1/cnnid_r05/last.pt'\n"
             "import torch\n"
             "if HAVE_TESTS and torch.cuda.is_available() and all(os.path.exists(f) for f in (R09_CKPT, KP_HEAD, KP_ID)):\n"
             "    !python -m src.task1_kpers tests --proj {PROJ} --r09 {R09_CKPT} --data /content/data/train \\\n"
             "        --games {PROJ}/task1_embed/r09_holdout_games.npy --head {KP_HEAD} --id-ckpt {KP_ID} --out-dir {KP} --tta 8\n"
             "else:\n"
             "    print('沒有 GPU 或找不到 r09：沿用 Drive 上已算好的分數（沒有就不加個人化落子訊號）')"),
    ("code", "# KataGo 特徵（選用，需要 GPU；L4 約 7 小時、A100 約 2 小時）：競賽二的 k02 算新增測試集 4 包的每盤 186 維；已有就自動跳過\n"
             "KATA = 'k02_kata_b18_ft_ho80'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "import torch\n"
             "if HAVE_TESTS and torch.cuda.is_available() and os.path.exists(f'{PROJ}/checkpoints/{KATA}/last.pt'):\n"
             "    !python -m src.task1_style infer-kata --proj {PROJ}\n"
             "else:\n"
             "    print('沒有 GPU 或找不到 k02：沿用 Drive 上已算好的 KataGo 特徵（沒有就只用 r09 的風格特徵）')"),
    ("code", "from datetime import datetime\n"
             "MODE = ''             # 改成上一格最後一行「建議：MODE = …」的值\n"
             "LEVEL = f'{PROJ}/task1_level'\n"
             "if HAVE_TESTS:\n"
             "    M = MODE.split()     # 可能的值：--canon、--fallback、--v2、--no-level-v2（新增測試集不加等級訊號）\n"
             "    LV = ''\n"
             "    if not ({'--fallback', '--v2'} & set(M)) and os.path.exists(f'{LEVEL}/probs_query_private_opp.npy'):\n"
             "        LV = f'--level-dir {LEVEL}'\n"
             "    ST = ''\n"
             "    if LV and os.path.exists(f'{STYLE}/feats_query_private2__{R09}.npz') and os.path.exists(STYLE_REF):\n"
             "        ST = f'--style-dir {STYLE} --style-ref {STYLE_REF}'\n"
             "    EM = f'--emb-dir {EMB}' if LV and os.path.exists(f'{EMB}/emb_query_private2.npy') else ''\n"
             "    CN = f'--cnnid-dir {CNN}' if LV and os.path.exists(f'{CNN}/emb_query_private2.npy') else ''\n"
             "    KPD = f'--kpers-dir {KP}' if CN and '--no-disc' not in M and os.path.exists(f'{KP}/pm_private2.npy') else ''\n"
             "    tag = ('fp_v2' if '--v2' in M else 'fp_fallback' if '--fallback' in M else 'fp_v3_t2') \\\n"
             "        + ('_lvl' if LV else '') + ('_sty' if ST else '') + ('_kata' if ST and '--no-kata' not in M and os.path.exists(f'{STYLE}/feats_query_private2__k02_kata_b18_ft_ho80.npz') else '') \\\n"
             "        + ('_emb' if EM else '') + (('_cnntta' if CNN.endswith('_tta') else '_cnn') if CN else '') \\\n"
             "        + ('_set' + ('' if '--no-disc' in M else '_disc') if ST and EM and CN and '--no-set' not in M and '--no-kata' not in M and os.path.exists(f'{EMB}/emb_r09ho.npy') and os.path.exists(f'{CNN}/emb_r09ho.npy') else '') \\\n"
             "        + (('_pmtta' if KP.endswith('_tta') else '_pm') if KPD else '') \\\n"
             "        + ('_v1only' if '--no-level-v2' in M else '') \\\n"
             "        + ('_canon' if '--canon' in M else '')\n"
             "    OUT = f\"{PROJ}/predictions/submission_player__{tag}__{datetime.now():%Y%m%d_%H%M}.csv\"\n"
             "    !python -m src.task1_submit predict --train /content/data/train --tests {TESTS} --work {P} \\\n"
             "        --out {OUT} --cache {CACHE} {MODE} {LV} {ST} {EM} {CN} {KPD} 2>&1 | grep -E '模式|等級|風格|向量|盤面|整組|判別|個人化|注意|submission|檢查|Error'\n"
             "    if not os.path.exists(OUT):\n"
             "        raise SystemExit('submission 沒有產生：請看上面 predict 的錯誤訊息，貼回對話')\n"
             "    !python -m src.task1_submit check --tests {TESTS} --submission {OUT}\n"
             "    from google.colab import files\n"
             "    files.download(OUT)   # 下載到電腦，再到 AIdea 上傳\n"
             "else:\n"
             "    print('還沒有官方測試資料，跳過')"),

    ("md", f"""## 10. 備註

* **拿到新版時**：
  1. 把新的 `AICUP2026_Go_task1_code_v<新日期>.zip` 上傳到 Drive 的「比賽」（舊版可以留著，第 0 節會挑最新的）。
  2. 在 Colab「檔案 → 上傳筆記本」打開新的 `AICUP2026_Go_Task1_Colab_v<新日期>.ipynb`，舊的 notebook 不要再用。
  3. 從第 0 節開始跑。
* **隔天再來 / session 被砍**：在 Colab 首頁的「最近使用」或 Drive 的「Colab Notebooks」裡打開同一份 notebook（不用重新上傳），
  跑第 0、1 節與第 2 節的「複製到本機」，之後任何一格都可以直接跑。
  評估和推論的訊號矩陣都有快取（`checkpoints_task1/cache/`），同樣設定第二次只要幾秒。
* **想試別的權重**：`eval` 加 `--weights '{{"lm_o1":2,"lm_o2":1,"style":1}}'`，記得換 `--name`。
  權重只能在 s0 上調，s1 只用來確認。
* **不要改這些檔案**（競賽二的）：`train_rank.py`、`predict_rank.py`、`rank_*.py`、`feature_baseline_rank.py`。
  共用模組（`go_board`、`sgf_to_packed`、`packed_dataset`、`step_cache`、`run_registry`）只能做向後相容的修改。
* **記憶體與時間**：一次 fp_v2 評估約 2GB；fp_v3（預設）要重播盤面算棋形，約 5GB、public + private 約 6～8 分鐘。
  不要在同一個 session 同時開兩個評估。"""),
]


def cell(kind: str, src: str) -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": lines}


nb = {
    "cells": [cell(k, s) for k, s in CELLS],
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = Path(__file__).with_name("AICUP2026_Go_Task1_Colab.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"寫入 {out}（{len(CELLS)} cells）")
