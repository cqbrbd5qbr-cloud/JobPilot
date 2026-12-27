# -*- coding: utf-8 -*-
"""用统一模板重建全部岗位向量（text-embedding-v3, 1024 维）。

原因：原 job_vecs.npy 的生成模板无法复现（用 8 种候选模板复算 J0001，
最高余弦仅 0.815）。若只给新增 40 条单独编码，会与旧向量不在同一语义空间，
因此整体重建。旧向量已备份为 job_vecs_before_fj_2026-12-15.npy。
"""
import json
import math
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\python\PythonProject1")
JOBS_PATH = ROOT / "jobs.json"
VECS_PATH = ROOT / "job_vecs.npy"
BACKUP = ROOT / "job_vecs_before_fj_2026-12-15.npy"

API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
MODEL = "text-embedding-v3"
DIM = 1024
BATCH = 10


def load_key() -> str:
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("TONGYI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(".env 中未找到 TONGYI_API_KEY")


def doc_text(j: dict) -> str:
    """全库统一模板：岗位/公司/方向/技能/职责/要求。"""
    parts = [
        f"岗位:{j.get('title','')}（{j.get('city','')}）",
        f"公司:{j.get('company','')}",
        f"方向:{'、'.join(j.get('tags') or [])}",
        f"技能:{'、'.join(j.get('skills') or [])}",
        f"职责:{'；'.join(j.get('responsibilities') or [])}",
        f"要求:{'；'.join(j.get('requirements') or [])}",
    ]
    return "\n".join(p for p in parts if p and not p.endswith(":"))


def embed_batch(texts: list[str], key: str) -> list[list[float]]:
    payload = json.dumps(
        {"model": MODEL, "input": texts, "dimensions": DIM, "encoding_format": "float"},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            data = sorted(body["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"embedding 失败: {last}")


def main() -> None:
    data = json.loads(JOBS_PATH.read_text(encoding="utf-8"))
    jobs = data["jobs"]
    texts = [doc_text(j) for j in jobs]
    print(f"待编码 {len(texts)} 条，模板示例:\n{texts[0][:160]}\n---")

    key = load_key()
    vecs: list[list[float]] = []
    t0 = time.time()
    for i in range(0, len(texts), BATCH):
        vecs.extend(embed_batch(texts[i : i + BATCH], key))
        print(f"  {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)

    mat = np.asarray(vecs, dtype=np.float64)
    assert mat.shape == (len(jobs), DIM), mat.shape
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), (norms.min(), norms.max())

    if not BACKUP.exists():
        np.save(BACKUP, np.load(VECS_PATH))
        print(f"旧向量已备份 -> {BACKUP.name}")

    np.save(VECS_PATH, mat)
    print(f"完成: {mat.shape} 用时 {time.time()-t0:.1f}s，行范数 {norms.min():.4f}-{norms.max():.4f}")


if __name__ == "__main__":
    main()
