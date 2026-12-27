"""JobPilot 后端：简历分析 + 模拟面试 + 自由问答

三个能力共用一个 FastAPI 服务：
    /api/analyze            上传简历 -> 跑图 -> 报告
    /api/interview/*        模拟面试（多轮会话）
    /api/chat               自由问答（不需要简历，多轮会话）

启动：
    python web_backend.py
    python web_backend.py --port 8010

打开：
    http://127.0.0.1:8000/            前端页面
    http://127.0.0.1:8000/docs        接口调试
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from langgraph.types import Command

import jp_db

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

GRAPH_FILE = os.getenv("LANGGRAPH_GRAPH", str(BASE_DIR / "main.py") + ":graph")
# 对话/出题/评分用的模型。注意：这和 main.py 里跑报告的模型是两回事，
# 前端会把两个都显示出来，不要只显示一个。
MODEL = os.getenv("JP_MODEL", "qwen-plus")

# ------------------------------------------------ 图加载
_graph = None
_module = None


def _split_graph_ref(spec: str) -> tuple[str, str]:
    """把 "路径.py:变量名" 拆开。

    必须从右边找冒号：Windows 盘符 "D:" 里也有冒号，
    partition(":") 会把 "D:\\...\\main.py:graph" 切成 ("D", ":", "\\...")。
    """
    if ":" not in spec:
        return spec, "graph"
    path, _, var = spec.rpartition(":")
    # 形如 "D:\\x.py" 这种只有盘符冒号的情况，var 会是路径的一部分
    if not var or "/" in var or "\\" in var or ".py" in var:
        return spec, "graph"
    return path, var


def _is_graph(obj: Any) -> bool:
    return hasattr(obj, "invoke") and (
        hasattr(obj, "get_graph") or hasattr(obj, "nodes"))


def load_graph():
    global _graph, _module
    if _graph is not None:
        return _graph
    _ensure_env()          # main.py 模块级就要用到 TONGYI_API_KEY
    ref, var = _split_graph_ref(GRAPH_FILE)
    path = Path(ref).resolve()
    if not path.exists():
        raise RuntimeError(f"图文件不存在：{path}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    name = "_lg_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    obj = getattr(module, var or "graph", None)
    if not _is_graph(obj):
        raise RuntimeError(f"{path} 里的 {var or 'graph'} 不是编译后的图")
    print(f"[graph] {path.name}:{var or 'graph'} 已加载")
    _graph = obj
    _module = module
    return obj


def report_model() -> str:
    """从 main.py 里读出报告实际用的模型名，避免前端显示的和真实的不一致。"""
    try:
        _ensure_env()      # main.py 在模块级就创建 ChatOpenAI，必须先有 key
        load_graph()
        obj = getattr(_module, "llm", None)
        if obj is None:
            return "未声明"
        return (getattr(obj, "model_name", None)
                or getattr(obj, "model", None)
                or "未知")
    except Exception as e:
        return f"未加载({type(e).__name__}: {str(e)[:80]})"


def run_graph(state: dict) -> dict:
    """跑图，兼容有/无 checkpointer 两种情况。"""
    g = load_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    try:
        return g.invoke(state, cfg)
    except ValueError as e:
        if "checkpointer" in str(e).lower():
            return g.invoke(state)
        raise


# ------------------------------------------------ LLM
_llm = None


def _env_candidates() -> list[Path]:
    """按优先级列出可能的 .env 位置。"""
    cands = [
        Path(os.getenv("JP_ENV", "")) if os.getenv("JP_ENV") else None,
        BASE_DIR / ".env",
        BASE_DIR.parent / ".env",
        Path(_split_graph_ref(GRAPH_FILE)[0]).parent / ".env",
        Path(r"D:\python\PythonProject1\.env"),
    ]
    return [p for p in cands if p]


_env_loaded = False


def _ensure_env() -> None:
    """加载 .env。main.py 在模块级就创建 ChatOpenAI，所以必须先于图加载。"""
    global _env_loaded
    if _env_loaded:
        return
    from dotenv import load_dotenv

    for p in _env_candidates():
        if p.exists():
            load_dotenv(p, override=False)
            print(f"[env] 已加载 {p}")
            break
    else:
        print("[warn] 没找到 .env，将依赖系统环境变量")
    _env_loaded = True


def llm():
    global _llm
    if _llm is not None:
        return _llm
    from openai import OpenAI

    _ensure_env()

    key = os.getenv("TONGYI_API_KEY")
    if not key:
        raise RuntimeError(
            "缺少 TONGYI_API_KEY。请把 .env 放到 web/ 的上级目录，"
            "或设置环境变量 TONGYI_API_KEY / 指向 .env 的 JP_ENV。")

    _llm = OpenAI(
        api_key=key,
        base_url=os.getenv("TONGYI_BASE_URL",
                           "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        timeout=90,
    )
    return _llm


def chat_once(system: str, messages: list[dict], max_tokens: int = 1200) -> str:
    r = llm().chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}] + messages,
        temperature=0.4,
        max_tokens=max_tokens,
    )
    return (r.choices[0].message.content or "").strip()


def parse_json_obj(raw: str) -> dict | None:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# ------------------------------------------------ 追问点 / 出题 / 评分 / 结束判定
# 这一整套已经搬到 interview_graph.py 的独立图里（自己写的）。
# web_backend 只负责 HTTP，不再保留第二份实现。


# ------------------------------------------------ 自由问答的 system prompt
CHAT_SYS = """你是 JobPilot 的求职顾问，服务对象是 2026/2027 届校招应届生（软件工程等专业）。

【能力边界】
你能做：简历诊断、岗位方向选择、技能补强建议、面试准备、求职策略。
你不做：编造公司内幕、承诺拿 offer、评价具体某个人。

【硬性要求】
1. 回答要具体，给可执行的动作，不要「多练习」「多投递」这类空话
2. 涉及简历时，引用【简历原文】里的句子作为依据；没有依据就说「需要你补充」
3. 不确定的就说「我不确定」，不要编
4. 单次回答控制在 300 字以内，除非用户要求详细展开
5. 用 Markdown 组织（小标题、列表），但不要过度使用

【当前是否有简历】
{resume_note}"""


# ------------------------------------------------ 缓存与会话
STATE_CACHE: dict[str, dict] = {}   # resume_id -> 图状态
SESSIONS: dict[str, dict] = {}      # interview session
CHATS: dict[str, dict] = {}         # chat session


_ig_module = None


def interview_graph_module():
    """延迟导入 interview_graph.py。

    它模块级就创建了 ChatOpenAI（读 TONGYI_API_KEY），所以 .env 必须先加载。
    """
    global _ig_module
    if _ig_module is not None:
        return _ig_module
    _ensure_env()
    import interview_graph
    _ig_module = interview_graph
    return _ig_module


def _ig_state(ig, cfg: dict) -> dict:
    """取某个 thread 的 state values；thread 不存在时返回 {}。"""
    snap = ig.graph.get_state(cfg)
    return dict(snap.values or {})


# ------------------------------------------------ FastAPI
app = FastAPI(title="JobPilot", version="0.3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL,
            "report_model": report_model(),
            "resumes": len(STATE_CACHE), "interviews": len(SESSIONS),
            "chats": len(CHATS), "db": jp_db.available()}


# ---------- 静态前端 ----------
# 开发期必须禁缓存：index.html 没有 Cache-Control 时浏览器会按启发式规则
# 缓存它，于是你改了 app.js 却仍然加载旧的（因为 HTML 里的引用没变）。
# 前端加 ?v=N 只能治一半，根子在这。
_NO_STORE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}


@app.get("/")
def index():
    f = WEB_DIR / "index.html"
    if not f.exists():
        raise HTTPException(404, "web/index.html 不存在")
    return FileResponse(f, headers=_NO_STORE)


@app.get("/style.css")
def css():
    return FileResponse(WEB_DIR / "style.css", media_type="text/css",
                        headers=_NO_STORE)


@app.get("/app.js")
def js():
    return FileResponse(WEB_DIR / "app.js", media_type="application/javascript",
                        headers=_NO_STORE)


# ---------- 简历分析 ----------
def _fmt(v: Any) -> str:
    if v in (None, "", []):
        return "—"
    return "、".join(map(str, v)) if isinstance(v, list) else str(v)


def _markdown(state: dict) -> str:
    labels = {"name": "姓名", "school": "学校", "degree": "学历",
              "skill": "技能", "experience": "经历", "project": "项目",
              "target_role": "目标岗位", "target_city": "目标城市",
              "grad_year": "毕业年份"}
    lines = ["## 简历解析结果", ""]
    p = state.get("profile")
    if isinstance(p, dict):
        for k, v in p.items():
            lines.append(f"- **{labels.get(k, k)}**：{_fmt(v)}")
    for k, t in (("ambiguities", "待确认"), ("errors", "异常")):
        items = state.get(k)
        if items:
            items = [items] if isinstance(items, str) else items
            lines += ["", f"## {t}", ""] + [f"- {_fmt(i)}" for i in items]
    return "\n".join(lines)


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), jd: str = Form("")):
    if not file.filename:
        raise HTTPException(400, "未收到文件名")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(400, "文件不能超过 10 MB")
    suffix = Path(file.filename).suffix.lower() or ".pdf"
    if suffix not in (".pdf", ".docx", ".txt"):
        raise HTTPException(400, "仅支持 PDF / DOCX / TXT")

    # rid 要包含 jd：否则换了 JD 但文件没变，会命中旧结果，JD 白填。
    rid = hashlib.md5(raw + (jd or "").encode("utf-8")).hexdigest()[:12]

    hit = jp_db.get_resume(rid)
    if hit:
        STATE_CACHE[rid] = hit          # 塞回内存，面试/问答还要用
        return {"resume_id": rid, "result": hit.get("analysis", ""), "cached": True}

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        state = await asyncio.to_thread(
            run_graph, {"resume_pdf": tmp_path, "messages": []})
    except Exception as e:
        raise HTTPException(500, f"执行失败：{type(e).__name__}: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    STATE_CACHE[rid] = state
    jp_db.save_resume(rid, file.filename or "", jd or "", state)
    return {"resume_id": rid, "result": state.get("analysis", ""), "cached": False}


# ---------- 模拟面试（基于 interview_graph.py 的独立图）----------
class StartReq(BaseModel):
    resume_id: str | None = None
    # auto: 由模型判断何时结束；fixed: 问完 max_rounds 就结束
    mode: str = Field(default="auto", description="auto 或 fixed")
    max_rounds: int = Field(default=8, ge=1, le=12)


class StartResp(BaseModel):
    session_id: str
    question: str
    label: str
    index: int
    total: int
    candidate: str
    mode: str


@app.post("/api/interview/start", response_model=StartResp)
def interview_start(req: StartReq) -> StartResp:
    if not req.resume_id:
        raise HTTPException(400, "请先分析简历拿到 resume_id")
    state = STATE_CACHE.get(req.resume_id) or jp_db.get_resume(req.resume_id)
    if not state:
        raise HTTPException(404, "简历缓存失效，请重新分析")
    STATE_CACHE[req.resume_id] = state

    mode = req.mode if req.mode in ("auto", "fixed") else "auto"
    max_rounds = max(1, min(12, req.max_rounds))

    ig = interview_graph_module()
    sid = uuid.uuid4().hex[:8]
    cfg = {"configurable": {"thread_id": sid}}

    init = {
        "resume_id": req.resume_id,
        "profile": state.get("profile") or {},
        "verified": state.get("verified") or [],
        "result": state.get("result") or [],
        "mode": mode,
        "max_rounds": max_rounds,
    }
    try:
        out = ig.graph.invoke(init, cfg)
    except Exception as e:
        raise HTTPException(500, f"面试启动失败：{type(e).__name__}: {e}")

    intr = out.get("__interrupt__")
    if not intr:
        # prepare 认为没有可问的追问点（targets 为空，ended=True）
        raise HTTPException(400, out.get("end_reason") or "无法从这份简历提取追问点")

    payload = intr[0].value
    profile = state.get("profile") or {}
    SESSIONS[sid] = {"resume_id": req.resume_id, "mode": mode,
                     "max_rounds": max_rounds, "profile": profile}

    # 落库：侧边栏列表从这里读
    who = profile.get("name") or "某同学"
    how = "模型判断" if mode == "auto" else f"{max_rounds} 题"
    jp_db.upsert_session({
        "id": sid, "kind": "interview", "resume_id": req.resume_id,
        "title": f"{who} · {how}", "mode": mode,
        "answered": 0, "total": payload.get("total", 0), "ended": False,
    })

    return StartResp(
        session_id=sid,
        question=payload.get("question", ""),
        label=payload.get("label", ""),
        index=payload.get("index", 1),
        total=payload.get("total", 0),
        candidate=(state.get("profile") or {}).get("name") or "某同学",
        mode=mode,
    )


class AnswerReq(BaseModel):
    session_id: str
    answer: str


@app.post("/api/interview/answer")
def interview_answer(req: AnswerReq) -> dict:
    sid = req.session_id
    ans = (req.answer or "").strip()
    if not ans:
        raise HTTPException(400, "回答不能为空")

    ig = interview_graph_module()
    cfg = {"configurable": {"thread_id": sid}}
    snap = ig.graph.get_state(cfg)
    values = dict(snap.values or {})
    if not values:
        raise HTTPException(404, "会话不存在")

    pending = any(getattr(t, "interrupts", None) for t in (snap.tasks or []))
    if not pending or values.get("ended"):
        raise HTTPException(400, "面试已结束")

    try:
        out = ig.graph.invoke(Command(resume=ans), cfg)
    except Exception as e:
        raise HTTPException(500, f"评分失败：{type(e).__name__}: {e}")

    score = out.get("score") or {}
    idx = out.get("idx", 0)
    targets = out.get("targets") or []
    intr = out.get("__interrupt__")
    done = not intr

    resp = {"index": idx, "total": len(targets), "score": score,
            "done": done, "question": None, "label": None,
            "end_reason": out.get("end_reason") or ""}
    if intr:
        payload = intr[0].value
        resp.update(question=payload.get("question"),
                    label=payload.get("label"),
                    index=payload.get("index", idx + 1),
                    total=payload.get("total", len(targets)))

    # 更新进度到数据库
    rec = jp_db.get_session(sid) or {}
    scores = list(rec.get("scores") or [])
    if score.get("total") is not None:
        scores.append(score.get("total"))
    jp_db.upsert_session({
        "id": sid, "kind": "interview",
        "resume_id": rec.get("resume_id"),
        "title": rec.get("title"), "mode": rec.get("mode"),
        "answered": idx, "total": len(targets),
        "ended": done, "end_reason": out.get("end_reason") or "",
        "scores": scores,
    })
    return resp


class PauseReq(BaseModel):
    session_id: str


@app.post("/api/interview/pause")
def interview_pause(req: PauseReq) -> dict:
    """面试本来就停在 interrupt 上等回答；这里只返回当前进度，不改状态。"""
    ig = interview_graph_module()
    values = _ig_state(ig, {"configurable": {"thread_id": req.session_id}})
    if not values:
        raise HTTPException(404, "会话不存在")
    return {"ok": True,
            "answered": values.get("idx", 0),
            "current_question": values.get("current_q"),
            "hint": "进度已保留。回答或调用 /api/interview/resume。"}


@app.post("/api/interview/resume")
def interview_resume(req: PauseReq) -> dict:
    ig = interview_graph_module()
    values = _ig_state(ig, {"configurable": {"thread_id": req.session_id}})
    if not values:
        raise HTTPException(404, "会话不存在")
    if values.get("ended"):
        raise HTTPException(400, "面试已结束，无法恢复")
    return {"ok": True,
            "answered": values.get("idx", 0),
            "current_question": values.get("current_q"),
            "total": len(values.get("targets") or [])}


class EndReq(BaseModel):
    session_id: str


@app.post("/api/interview/end")
def interview_end(req: EndReq) -> dict:
    ig = interview_graph_module()
    values = _ig_state(ig, {"configurable": {"thread_id": req.session_id}})
    if not values:
        raise HTTPException(404, "会话不存在")
    h = values.get("history") or []
    if not h:
        raise HTTPException(400, "还没有回答，无法生成报告")
    total = [x["score"]["total"] for x in h]
    avg = round(sum(total) / len(total), 2)
    weak = sum(1 for x in total if x < 3)
    strong = sum(1 for x in total if x >= 4)
    advice = ("整体质量较高，重点补技术深度的反问。"
              if avg >= 4 else
              "回答偏空泛，建议按「背景-做法-结果」补细节。"
              if avg < 3 else
              "整体尚可，个别问题缺少量化支撑。")
    rec = jp_db.get_session(req.session_id) or {}
    jp_db.upsert_session({
        "id": req.session_id, "kind": "interview",
        "resume_id": rec.get("resume_id"), "title": rec.get("title"),
        "mode": rec.get("mode"), "answered": len(h),
        "total": rec.get("total") or len(h), "ended": True,
        "end_reason": rec.get("end_reason") or "",
        "scores": total,
    })

    return {"candidate": (values.get("profile") or {}).get("name") or "某同学",
            "rounds": len(h), "average": avg, "strong": strong,
            "weak": weak, "detail": h, "advice": advice}


# ---------- 会话记录（侧边栏用）----------
@app.get("/api/interview/sessions")
def interview_sessions() -> list[dict]:
    return jp_db.list_sessions("interview")


@app.get("/api/interview/session/{sid}")
def interview_session_detail(sid: str) -> dict:
    rec = jp_db.get_session(sid)
    if not rec:
        raise HTTPException(404, "会话不存在")
    ig = interview_graph_module()
    try:
        snap = ig.graph.get_state({"configurable": {"thread_id": sid}})
        values = dict(snap.values or {})
        pending = any(getattr(t, "interrupts", None) for t in (snap.tasks or []))
    except Exception:
        values, pending = {}, False
    rec["live"] = bool(pending and not values.get("ended"))
    rec["current_question"] = values.get("current_q")
    rec["history"] = values.get("history") or []
    rec["candidate"] = (values.get("profile") or {}).get("name") or ""
    return rec


@app.delete("/api/interview/session/{sid}")
def interview_session_delete(sid: str) -> dict:
    SESSIONS.pop(sid, None)
    jp_db.delete_session(sid)
    try:
        ig = interview_graph_module()
        saver = getattr(ig.graph, "checkpointer", None)
        if saver is not None and hasattr(saver, "delete_thread"):
            saver.delete_thread(sid)
    except Exception as e:
        print(f"[warn] 删除图状态失败：{type(e).__name__}: {e}")
    return {"ok": True}


# ---------- 自由问答 ----------
class ChatReq(BaseModel):
    message: str
    session_id: str | None = None
    resume_id: str | None = None


@app.post("/api/chat")
def chat(req: ChatReq) -> dict:
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(400, "消息不能为空")

    sid = req.session_id or uuid.uuid4().hex[:8]
    rec = jp_db.get_session(sid) or {}
    s = CHATS.setdefault(sid, {"history": [], "resume_id": None})
    if req.resume_id:
        s["resume_id"] = req.resume_id
    if not s["history"]:
        s["history"] = jp_db.list_messages(sid, 20)     # 重启后从库里恢复

    # 拼简历上下文
    resume_note = "当前没有上传简历。你可以给通用的求职建议。"
    ctx = ""
    rid_of_chat = s.get("resume_id") or rec.get("resume_id") or ""
    state = STATE_CACHE.get(rid_of_chat) or jp_db.get_resume(rid_of_chat)
    if state:
        p = state.get("profile") or {}
        resume_note = "用户已上传简历，摘要如下，回答可以引用。"
        ctx = ("\n\n【简历摘要】\n"
               f"学校：{p.get('school')}｜学历：{p.get('degree')}｜"
               f"届别：{p.get('grad_year')}\n"
               f"技能：{'、'.join((p.get('skill') or [])[:12])}\n"
               f"意向：{p.get('target_role') or '未填'}\n"
               f"项目：{'；'.join((p.get('project') or [])[:2])}\n")
        # 附上前几条已核实结论，作为依据
        vs = [v for v in (state.get("verified") or []) if v.get("supported")][:5]
        if vs:
            ctx += "\n【已核实结论（可引用原文）】\n"
            for v in vs:
                ctx += f"- {v['claim']}（原文：{v['quote']}）\n"

    system = CHAT_SYS.format(resume_note=resume_note) + ctx

    history = s["history"][-8:]
    messages = history + [
        {"role": "user", "content": msg}
    ]

    try:
        reply = chat_once(system, messages, 1500)
    except Exception as e:
        raise HTTPException(500, f"回答失败：{type(e).__name__}: {e}")

    new_msgs = [{"role": "user", "content": msg},
                {"role": "assistant", "content": reply}]
    s["history"].extend(new_msgs)
    s["history"] = s["history"][-20:]

    # 顺序不能反：jp_chat_messages.session_id 有外键指向 jp_sessions，
    # 先插消息会因为会话行还不存在而外键冲突（第一轮必然丢消息）。
    jp_db.upsert_session({
        "id": sid, "kind": "chat",
        "resume_id": rid_of_chat or None,
        "title": rec.get("title") or msg[:24],
        "ended": False,
    })
    jp_db.add_messages(sid, new_msgs)

    return {"session_id": sid, "reply": reply}


@app.get("/api/chat/sessions")
def chat_sessions() -> list[dict]:
    return jp_db.list_sessions("chat")


@app.get("/api/chat/session/{sid}")
def chat_session_detail(sid: str) -> dict:
    rec = jp_db.get_session(sid)
    if not rec:
        raise HTTPException(404, "会话不存在")
    rec["msgs"] = jp_db.list_messages(sid, 100)
    return rec


@app.delete("/api/chat/session/{sid}")
def chat_session_delete(sid: str) -> dict:
    CHATS.pop(sid, None)
    jp_db.delete_session(sid)
    return {"ok": True}


class ResetReq(BaseModel):
    session_id: str


@app.post("/api/chat/reset")
def chat_reset(req: ResetReq) -> dict:
    CHATS.pop(req.session_id, None)
    return {"ok": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import atexit
    import uvicorn

    ok = jp_db.init()          # 建表；失败会自动退回内存
    atexit.register(jp_db.close)

    print("=" * 66)
    print("JobPilot 已启动")
    print(f"  页面      : http://127.0.0.1:{a.port}/")
    print(f"  接口调试  : http://127.0.0.1:{a.port}/docs")
    print(f"  模型      : {MODEL}")
    print(f"  数据库    : {'已连接' if ok else '未连接（会话存内存）'}")
    print("=" * 66)
    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
