"""JobPilot 的数据层：简历分析缓存 + 面试/问答会话记录。

三张表：
    jp_resumes        简历分析结果（重启不丢，换浏览器也在）
    jp_sessions       面试 / 问答会话的列表信息
    jp_chat_messages  自由问答的每一条消息

设计原则：
1. 数据库不可用时**不能**让服务起不来 —— 自动退回内存字典，
   只是重启后数据丢了，功能照常。
2. 表在启动时自动建（create table if not exists），不用手写 SQL。
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any

# 注意：不能在模块级读 os.getenv("CHECKPOINT_DSN")。
# web_backend.py 是 `import jp_db` 之后才调 _ensure_env() 加载 .env 的，
# 模块级读会拿到空字符串，结果永远是「没配 DSN」。
_dsn_cache: str | None = None


def _dsn() -> str:
    global _dsn_cache
    if _dsn_cache is not None:
        return _dsn_cache
    dsn = os.getenv("CHECKPOINT_DSN") or ""
    if not dsn:
        # 自己兜底加载一次 .env，避免依赖调用方的加载顺序
        try:
            from dotenv import load_dotenv
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (os.path.join(here, ".env"),
                         os.path.join(os.path.dirname(here), ".env")):
                if os.path.exists(cand):
                    load_dotenv(cand, override=False)
                    break
            dsn = os.getenv("CHECKPOINT_DSN") or ""
        except Exception:
            pass
    _dsn_cache = dsn
    return dsn


_pool = None
_ready = False
_lock = threading.Lock()

# 数据库不可用时的内存兜底
_MEM_RESUMES: dict[str, dict] = {}
_MEM_SESSIONS: dict[str, dict] = {}
_MEM_MSGS: dict[str, list[dict]] = {}

DDL = """
create table if not exists jp_resumes (
  id          text primary key,
  filename    text,
  jd          text,
  profile     jsonb,
  verified    jsonb,
  result      jsonb,
  analysis    text,
  created_at  timestamptz default now()
);

create table if not exists jp_sessions (
  id          text primary key,
  kind        text not null,
  resume_id   text,
  title       text,
  mode        text,
  answered    int default 0,
  total       int default 0,
  ended       boolean default false,
  end_reason  text,
  scores      jsonb,
  log         jsonb,
  created_at  timestamptz default now(),
  updated_at  timestamptz default now()
);
create index if not exists idx_jp_sessions_kind
  on jp_sessions (kind, updated_at desc);

create table if not exists jp_chat_messages (
  id         bigserial primary key,
  session_id text not null references jp_sessions(id) on delete cascade,
  role       text not null,
  content    text not null,
  created_at timestamptz default now()
);
create index if not exists idx_jp_chat_msgs_sid
  on jp_chat_messages (session_id, id);
"""


def init() -> bool:
    """建连接池 + 建表。返回是否可用。失败不抛异常。"""
    global _pool, _ready
    with _lock:
        if _ready:
            return _pool is not None
        _ready = True
        dsn = _dsn()
        if not dsn:
            print("[db] 没配 CHECKPOINT_DSN，会话记录存内存")
            return False
        try:
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            _pool = ConnectionPool(
                conninfo=dsn,
                min_size=1,
                max_size=4,
                kwargs={"autocommit": True, "prepare_threshold": 0,
                        "row_factory": dict_row},
                open=True,
            )
            with _pool.connection() as conn:
                with conn.cursor() as cur:
                    # psycopg3 不允许一次 execute 多条语句，必须拆开逐条跑
                    for stmt in (s.strip() for s in DDL.split(";")):
                        if stmt:
                            cur.execute(stmt)
            print("[db] 表已就绪：jp_resumes / jp_sessions / jp_chat_messages")
            return True
        except Exception as e:
            print(f"[db] 不可用，退回内存：{type(e).__name__}: {e}")
            _pool = None
            return False


def available() -> bool:
    return _pool is not None


def _rows(sql: str, params: tuple = ()) -> list[dict]:
    with _pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


def _exec(sql: str, params: tuple = ()) -> int:
    with _pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.rowcount


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


# ---------------------------------------------------------------- 简历
def get_resume(rid: str) -> dict | None:
    if not init():
        return _MEM_RESUMES.get(rid)
    try:
        rows = _rows("select * from jp_resumes where id=%s", (rid,))
        if not rows:
            return None
        r = rows[0]
        return {
            "id": r["id"], "filename": r["filename"], "jd": r["jd"],
            "profile": r["profile"] or {}, "verified": r["verified"] or [],
            "result": r["result"] or [], "analysis": r["analysis"] or "",
        }
    except Exception as e:
        print(f"[db] get_resume 失败：{e}")
        return _MEM_RESUMES.get(rid)


def save_resume(rid: str, filename: str, jd: str, state: dict) -> None:
    rec = {
        "id": rid, "filename": filename, "jd": jd,
        "profile": state.get("profile") or {},
        "verified": state.get("verified") or [],
        "result": state.get("result") or [],
        "analysis": state.get("analysis") or "",
    }
    _MEM_RESUMES[rid] = rec
    if not init():
        return
    try:
        _exec(
            """insert into jp_resumes (id, filename, jd, profile, verified, result, analysis)
               values (%s,%s,%s,%s,%s,%s,%s)
               on conflict (id) do update set
                 filename=excluded.filename, jd=excluded.jd,
                 profile=excluded.profile, verified=excluded.verified,
                 result=excluded.result, analysis=excluded.analysis""",
            (rid, filename, jd, _dumps(rec["profile"]),
             _dumps(rec["verified"]), _dumps(rec["result"]), rec["analysis"]),
        )
    except Exception as e:
        print(f"[db] save_resume 失败：{e}")


# ---------------------------------------------------------------- 会话
def list_sessions(kind: str, limit: int = 50) -> list[dict]:
    if not init():
        return sorted(
            [s for s in _MEM_SESSIONS.values() if s.get("kind") == kind],
            key=lambda x: x.get("updated_at") or 0, reverse=True)[:limit]
    try:
        rows = _rows(
            """select id, kind, resume_id, title, mode, answered, total,
                      ended, end_reason,
                      extract(epoch from updated_at)*1000 as updated_at,
                      (select count(*) from jp_chat_messages m
                        where m.session_id = s.id) as msg_count
               from jp_sessions s
               where kind=%s order by updated_at desc limit %s""",
            (kind, limit),
        )
        out = []
        for r in rows:
            d = dict(r)
            d["updated_at"] = int(d["updated_at"] or 0)
            if kind == "chat":
                d["count"] = d.pop("msg_count", 0)
            out.append(d)
        return out
    except Exception as e:
        print(f"[db] list_sessions 失败：{e}")
        return []


def get_session(sid: str) -> dict | None:
    if not init():
        return _MEM_SESSIONS.get(sid)
    try:
        rows = _rows(
            """select id, kind, resume_id, title, mode, answered, total,
                      ended, end_reason, scores, log,
                      extract(epoch from updated_at)*1000 as updated_at
               from jp_sessions where id=%s""", (sid,))
        return dict(rows[0]) if rows else None
    except Exception as e:
        print(f"[db] get_session 失败：{e}")
        return _MEM_SESSIONS.get(sid)


def upsert_session(rec: dict) -> None:
    """rec 里至少要 id / kind；其余字段缺省用默认值。"""
    sid = rec["id"]
    cur = _MEM_SESSIONS.get(sid) or {}
    merged = {**cur, **rec}
    merged.setdefault("kind", "interview")
    merged.setdefault("answered", 0)
    merged.setdefault("total", 0)
    merged.setdefault("ended", False)
    merged["updated_at"] = merged.get("updated_at") or 0
    _MEM_SESSIONS[sid] = merged

    if not init():
        return
    try:
        _exec(
            """insert into jp_sessions
                 (id, kind, resume_id, title, mode, answered, total,
                  ended, end_reason, scores, log, updated_at)
               values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, now())
               on conflict (id) do update set
                 title=coalesce(excluded.title, jp_sessions.title),
                 mode=coalesce(excluded.mode, jp_sessions.mode),
                 answered=excluded.answered, total=excluded.total,
                 ended=excluded.ended,
                 end_reason=coalesce(excluded.end_reason, jp_sessions.end_reason),
                 scores=coalesce(excluded.scores, jp_sessions.scores),
                 log=coalesce(excluded.log, jp_sessions.log),
                 updated_at=now()""",
            (sid, merged.get("kind"), merged.get("resume_id"),
             merged.get("title"), merged.get("mode"),
             merged.get("answered") or 0, merged.get("total") or 0,
             bool(merged.get("ended")),
             merged.get("end_reason"),
             _dumps(merged["scores"]) if merged.get("scores") is not None else None,
             _dumps(merged["log"]) if merged.get("log") is not None else None),
        )
    except Exception as e:
        print(f"[db] upsert_session 失败：{e}")


def delete_session(sid: str) -> bool:
    _MEM_SESSIONS.pop(sid, None)
    _MEM_MSGS.pop(sid, None)
    if not init():
        return True
    try:
        _exec("delete from jp_sessions where id=%s", (sid,))
        return True
    except Exception as e:
        print(f"[db] delete_session 失败：{e}")
        return False


# ---------------------------------------------------------------- 问答消息
def list_messages(sid: str, limit: int = 20) -> list[dict]:
    if not init():
        return (_MEM_MSGS.get(sid) or [])[-limit:]
    try:
        rows = _rows(
            """select role, content from jp_chat_messages
               where session_id=%s order by id desc limit %s""",
            (sid, limit))
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
    except Exception as e:
        print(f"[db] list_messages 失败：{e}")
        return []


def add_messages(sid: str, msgs: list[dict]) -> None:
    """msgs 是 [{"role":..,"content":..}, ...]，一次写多条。"""
    arr = _MEM_MSGS.setdefault(sid, [])
    arr.extend(msgs)
    del arr[:-40]
    if not init():
        return
    try:
        with _pool.connection() as conn:
            with conn.cursor() as cur:
                for m in msgs:
                    cur.execute(
                        """insert into jp_chat_messages (session_id, role, content)
                           values (%s,%s,%s)""",
                        (sid, m["role"], m["content"]))
    except Exception as e:
        print(f"[db] add_messages 失败：{e}")


def close() -> None:
    global _pool
    if _pool is not None:
        try:
            _pool.close()
        except Exception:
            pass
        _pool = None
