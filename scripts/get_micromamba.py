"""下载 micromamba（单文件 conda 兼容包管理器）并解出 exe

在沙箱里 PowerShell 的 HTTPS 不通，但 Python 的 urllib 可以，所以用它下。
"""

import io
import os
import sys
import tarfile
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # topicflow/
URL = "https://micro.mamba.pm/api/micromamba/win-64/latest"


def main():
    print(f"下载 {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "topicflow-setup"})
    with urllib.request.urlopen(req, timeout=120) as r:
        blob = r.read()
    print(f"  收到 {len(blob)/1024/1024:.1f} MB")

    tf = tarfile.open(fileobj=io.BytesIO(blob), mode="r:bz2")
    target = None
    for m in tf.getmembers():
        if m.name.endswith("micromamba.exe"):
            target = m
            break
    if target is None:
        print("压缩包里没找到 micromamba.exe：")
        print([m.name for m in tf.getmembers()][:20])
        return 1

    out = os.path.join(BASE, "micromamba.exe")
    with open(out, "wb") as f:
        f.write(tf.extractfile(target).read())
    print(f"  解出 -> {out}  ({os.path.getsize(out)/1024/1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
