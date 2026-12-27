"""改完 interview_graph.py 之后，跑这个验证「真的连上数据库了」。

用法（在 D:\\python\\PythonProject1 目录下）：
    python verify_pg.py

它会做三件事：
  1. 检查 DSN 和连接
  2. 跑一场假数据面试，查库确认写进去了
  3. 换一个全新的 saver，只凭 thread_id 读回来 —— 这就是「重启后还能恢复」
"""
import sys
import uuid

from dotenv import load_dotenv

load_dotenv(verbose=False)

import psycopg
from psycopg.rows import dict_row

DSN = __import__("os").getenv("CHECKPOINT_DSN") or ""
print("DSN:", DSN.replace("mypassword", "***") or "（空！检查 .env）")

# ---------- 1. 连接 ----------
try:
    with psycopg.connect(DSN, connect_timeout=5) as c:
        with c.cursor(row_factory=dict_row) as cur:
            cur.execute("select current_database() db")
            print("1. 连接成功，库:", cur.fetchone()["db"])
except Exception as e:
    print("1. ❌ 连不上:", type(e).__name__, str(e)[:150])
    sys.exit(1)

# ---------- 2. 跑一场面试 ----------
import interview_graph as IG

TID = "verify-" + uuid.uuid4().hex[:8]
cfg = {"configurable": {"thread_id": TID}}

FAKE = {
    "resume_id": TID,
    "profile": {"name": "测试", "school": "福州理工学院", "degree": "本科",
                "grad_year": "2028", "target_role": "AI应用开发",
                "skill": ["Python", "LangChain"],
                "project": ["用 LangGraph 做了个求职助手"]},
    "verified": [
        {"kind": "fact", "supported": True, "claim": "延迟",
         "quote": "检索延迟从 800ms 降到 120ms"},
    ],
    "result": [{"title": "AI应用开发", "missing": ["Docker", "K8s", "微服务"]}],
}

out = IG.graph.invoke({**FAKE, "mode": "fixed", "max_rounds": 1}, cfg)
intr = out.get("__interrupt__")
print("2. 跑了一轮，拿到题目:", bool(intr))

with psycopg.connect(DSN, autocommit=True, row_factory=dict_row) as c:
    with c.cursor() as cur:
        cur.execute("select count(*) n from checkpoints where thread_id=%s", (TID,))
        n = cur.fetchone()["n"]
        print("   库里这个 thread 有", n, "条 checkpoint", "✅" if n else "❌ 没写进去！")

# ---------- 3. 全新 saver 读回 ----------
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

pool = ConnectionPool(
    conninfo=DSN, min_size=1, max_size=2,
    kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    open=True,
)
try:
    saver = PostgresSaver(pool)
    t = saver.get_tuple(cfg)
    if t:
        v = t.checkpoint.get("channel_values", {})
        print("3. ✅ 新 saver 读到了：idx=", v.get("idx"),
              "| 题目:", str(v.get("current_q"))[:30])
        print("   → 这就是重启后能恢复的证据")
    else:
        print("3. ❌ 读不到，检查是不是还在用 InMemorySaver")

    # 清理
    with psycopg.connect(DSN, autocommit=True) as c:
        with c.cursor() as cur:
            for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                cur.execute(f"delete from {tbl} where thread_id=%s", (TID,))
    print("   测试数据已清理")
finally:
    pool.close()
