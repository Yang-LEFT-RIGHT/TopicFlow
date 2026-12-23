# 环境部署

> **这台机器的实际情况**（2026-12 实测）
>
> | 事实 | 说明 |
> |---|---|
> | conda 在 `D:\anaconda` | 26.3.2，base 是 Python 3.13；不在 PATH 上，要写全路径 |
> | **必须设 `PYTHONUTF8=1`** | 否则 `conda env list` 直接崩：`UnicodeDecodeError: 'gbk' codec can't decode` |
> | `huggingface.co` **不通** | `hf-mirror.com` 通；本地缓存里已有 `BAAI/bge-base-en-v1.5` |
> | 工作区有中文路径 | conda `-p` 建在中文路径下可用（已实测） |

---

## 方案 A：conda（本机已建好，推荐）

环境在工作区：`topicflow\.conda-env`（Python 3.12.16 + numpy 2.5.4，约 400 MB）

```powershell
cd "D:\PKU\课程作业\大三上\文本挖掘技术\team work\topicflow"

# 直接用解释器（不需要 activate，最省事）
.\.conda-env\python.exe scripts\run_all.py --k 30 --no-shuffle
.\.conda-env\python.exe tests\run_tests.py

# 或者 activate
$env:PYTHONUTF8 = "1"
conda activate .\.conda-env
```

从零重建：

```powershell
$env:PYTHONUTF8 = "1"
D:\anaconda\Scripts\conda.exe create -y -p .\.conda-env python=3.12 numpy
```

> `PYTHONUTF8=1` 不是可选项。不设的话 conda 读 `~/.conda/environments.txt`
> 会用 GBK 解码，遇到非 GBK 字节直接抛异常。这个变量只影响当前 shell。

想在里面跑真实 embedding（可选，约 1 GB）：

```powershell
.\.conda-env\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.conda-env\python.exe -m pip install sentence-transformers
```

## 方案 B：venv（已建好，含 torch）

`topicflow\.venv`（Python 3.12.14 + numpy 2.5.5 + torch 2.15.0+cpu + sentence-transformers 6.3.0，约 1 GB）

```powershell
.\.venv\Scripts\python.exe scripts\run_all.py --k 30 --shuffle
```

**只做 embedding 消融实验时才需要它**；主表用 hashing，conda 环境就够。

从零重建：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m ensurepip --upgrade
.\.venv\Scripts\python.exe -m pip install numpy
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install sentence-transformers
```

---

## 启用真实 embedding

改 `topicflow/config.py`：

```python
EMBEDDER = "st"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"   # 本地缓存已有；换 "BAAI/bge-m3" 需联网 2.3 GB
HF_OFFLINE = True                        # 只读本地缓存，不发网络请求
```

网络不通时用镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

> **实测结论：bge 对这个任务反而更差**（同一批 300 篇：shifting ARI 0.269 vs bge 0.147）。
> 见 README「关于 embedding 选型」。主表请用 hashing。

---

## 踩过的坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `conda` 命令找不到 | 用 `conda init` 注入的是 PowerShell 函数，不是 exe | 用全路径 `D:\anaconda\Scripts\conda.exe` |
| `conda env list` 抛 `UnicodeDecodeError` | GBK 解码 `environments.txt` | `$env:PYTHONUTF8="1"` |
| `pip install` 报 `Permission denied` + 临时目录读不了 | 沙箱限制 pip 的临时目录 ACL | 在完全权限/普通终端下跑 |
| micromamba 下载完包但环境为空 | 链接阶段死在中文路径 | 改用真 conda（`-p` 中文路径可用） |
| 加载模型卡住重试 5 次 | `huggingface.co` 不通（WinError 10060） | `HF_OFFLINE=1` 用本地缓存，或 `HF_ENDPOINT=hf-mirror.com` |
| bge 向量聚类成一坨（ARI 0.018） | 各向异性，两两余弦普遍 0.5 | 编码后**去均值**再归一化（已在 `embed.py` 实现） |
