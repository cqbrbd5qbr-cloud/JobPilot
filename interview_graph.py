import json
import os
import re
from typing import TypedDict

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph,START,END
from langgraph.types import interrupt

from langgraph.checkpoint.memory import InMemorySaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
load_dotenv(verbose=True)


class InterviewState(TypedDict,total=False):
    resume_id: str
    profile:dict
    verified:list[dict]
    result:list
    targets: list
    idx: int
    history: list
    current_q: str
    current_label: str
    answer: str
    score: dict
    mode: str
    max_rounds: int
    ended: bool
    end_reason: str
model=ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("TONGYI_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.2
)
_METRIC = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|％|ms|毫秒|微秒|us|秒|分钟|小时|天|倍|万|亿|"
    r"条|元|块|QPS|qps|TPS|tps|个百分点|个点|token)"
)
def extract_targets(profile,verified,result,limit=12):
    """4 类来源 + 去重 + 兜底，返回追问点列表。"""
    out=[]
    seen=set()
    def add(t):
        key= "".join(str(t["quote"]).split())[:40]
        if key in seen:
            return
        seen.add(key)
        out.append(t)

    # 1. 推断类：模型推断的结论，简历没直说
    for v in verified:
        if v.get("kind") == "judgement" and v.get("supported"):
            add({
                "type": "inference", "label": "推断",
                "quote": v.get("quote", ""),
                "why": "这是系统推断出来的，简历没有直接写。",
                "hint": "请用具体经历证明这个判断成立。",
            })

    # 2. 数字存疑：有指标数字，但没说怎么测的
    for v in verified:
        q = v.get("quote") or ""
        if len(q) <= 40 and _METRIC.search(q):
            add({
                "type": "number", "label": "数字存疑", "quote": q,
                "why": "有指标数字，但没说清怎么测的、基线是多少。",
                "hint": "请说明测量方法、对比基线、样本量。",
            })

    # 3. 技能缺口：某个岗位缺 3 项以上
    for r in result:
        missing = r.get("missing") or []
        if len(missing) >= 3:
            add({
                "type": "gap", "label": "技能缺口",
                "quote": "、".join(missing[:5]),
                "why": f"岗位「{r.get('title')}」缺 {len(missing)} 项技能，"
                       f"也可能只是没写出来。",
                "hint": "如果实际会，请说明你用它做过什么。",
            })

    # 4. 项目模糊：描述太短
    for proj in (profile.get("project") or []):
        if len(proj) < 40:
            add({
                "type": "vague", "label": "项目模糊", "quote": proj,
                "why": "没说清你的角色和具体工作。",
                "hint": "请按「背景 - 做了什么 - 结果」讲一遍。",
            })

    # 5. 兜底：上面都没挖到，用技能栏做「技能深度」
    if not out:
        for s in (profile.get("skill") or [])[:3]:
            add({
                "type": "skill_depth", "label": "技能深度",
                "quote": f"技能：{s}",
                "why": f"「{s}」只罗列在技能栏，没有项目佐证。",
                "hint": f"请说明你用 {s} 做过什么。",
            })

    return out[:limit]
ASK_SYS = """你是一名资深校招面试官。根据给定追问点，提出一个具体问题。
要求：
1. 紧扣引用原文
2. 具体，禁止问「还有什么想补充」
3. 只输出问题本身，不要解释、不要序号
4. 中文，不超过 60 字"""
def make_question(t,profile):
    user = (
        f"候选人：{profile.get('name') or '某同学'}"
        f"（{profile.get('school') or ''}）\n"
        f"求职意向：{profile.get('target_role') or '未填'}\n\n"
        f"追问类型：{t['label']}\n"
        f"简历原文：{t['quote']}\n"
        f"为什么追问：{t['why']}\n"
        f"希望考察：{t['hint']}"
    )
    try:
        answer=model.invoke(
            [
                {"role":"system","content":ASK_SYS},
                {
                    "role":"user","content":user
                }
            ]        )
        return (answer.content or "" ).strip()
    except Exception as e:
        return f"请说明：{t['quote']} 具体是怎么做的？"

def prepare(state : InterviewState) -> dict:
    profile = state.get("profile") or {}
    verified = state.get("verified") or []
    results = state.get("result") or []
    max_rounds = state.get("max_rounds") or 8
    targets = extract_targets(profile, verified, results)[:max_rounds]
    if not targets:
        return{
            "targets": [],
            "idx": 0,
            "history": [],
            "current_q": "",
            "current_label": "",
            "ended": True,
            "end_reason": "无法从这份简历提取追问点",
        }
    t=targets[0]
    q=make_question(t, profile)
    return {
        "targets": targets,
        "idx": 0,
        "history":[],
        "current_q": q,
        "current_label": t["label"],
        "ended": False,
        "end_reason":"面试还没有结束"
    }
def ask (state:InterviewState) -> dict:
    answer = interrupt(
        {
            "question":state["current_q"],
            "label":state["current_label"],
            "index":state["idx"]+1,
            "total":len(state["targets"]),
        }
    )
    return {
        "answer":answer
    }
SCORE_SYS = """你是严格的校招面试官，评估候选人的回答。

【维度】每项 1-5 分
1. 逻辑性：说清「背景-做法-结果」了吗
2. 完整性：回应了问题核心吗
3. 表达力：清晰、有结构、无废话吗

【要求】空泛回答给 1-2 分；有具体数字、技术细节给 4-5 分；不要因礼貌抬分。

【输出】严格 JSON，不要代码块：
{"logic":3,"complete":3,"express":4,"total":3.3,"comment":"一句话点评"}"""
def score(state:InterviewState) -> dict:
    answer=state.get("answer") or ""
    targets=state.get("targets") or []
    current_q=state.get("current_q")
    idx=state.get("idx") or 0
    t = targets[idx] if idx < len(targets) else {}
    why=t.get("why") or ""
    users = f"问题：{current_q}\n\n候选人的回答：{answer}\n\n追问背景：{why}"
    try:
        response=model.invoke(
        [{"role":"system","content":SCORE_SYS},
        {
            "role":"user","content":users
        }]
        )
        raw=(response.content or "").strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        d = json.loads(m.group(0))
        for k in ("logic", "complete", "express"):
            d[k] = max(1, min(5, int(d.get(k, 2))))
        d["total"] = round((d["logic"] + d["complete"] + d["express"]) / 3, 1)
        d.setdefault("comment", "")
    except Exception:
        d = {"logic": 2, "complete": 2, "express": 2,
             "total": 2.0, "comment": "评分失败"}
        d.setdefault("comment", "")
    return {
        "score": d,
        "history": (state.get("history") or []) + [{
            "question": current_q,
            "answer": answer,
            "score": d,
            "label": state.get("current_label") or "",
            "quote": t.get("quote") or "",
        }],
        "idx": idx + 1,
    }
DECIDE_SYS = """你是这场技术面试的主考官。你的任务不是"把准备好的题问完"，
而是判断"继续追问还能不能带来新信息"。

【硬性规则】
- 已答不足 4 轮：必须继续
- 已答达到 8 轮：倾向结束，除非还有没碰过的弱点类型

【结束的信号】（满足任意两条才该停）
1. 连续 2 题得分都低于 2.5 —— 对方已经答不出，再问是消耗
2. 已答轮次 >= 6，且最近 3 题都是同一类追问（比如全是"数字存疑"）
3. 剩余追问点和已问过的内容高度重叠（同一个项目/同一句话反复问）
4. 已覆盖 3 种以上不同弱点类型，且得分稳定

【重要】
- "还有没问的点"不是继续的理由。备用题永远有，但面试该在信息饱和时结束。
- 得分高也不代表该继续：答得好说明这一点已经验证清楚了。
- 只问了 4 题就停是偷懒；问了 8 题还在问同一类问题是凑数。
- 你只输出判断，不需要照顾对方的情绪。

【输出】严格 JSON，不要代码块：
{"action":"continue 或 stop","reason":"不超过 30 字的理由"}"""
def decide(state:InterviewState) -> dict:
    targets = state.get("targets") or []
    idx=state.get("idx") or 0
    max_rounds = state.get("max_rounds") or 12
    mode = state.get("mode") or "auto"
    if idx>=len(targets):
        return {"ended": True, "end_reason": "追问点已全部问完"}
    if idx>=max_rounds:
        return {"ended": True, "end_reason": f"已达 {max_rounds} 轮上限"}
    if mode=="auto" and idx>=4:
        hist=state.get("history") or []
        remaining=targets[idx:]
        profile=state.get("profile") or {}
        scores=[h["score"]["total"] for h in hist]
        avg=sum(scores)/len(scores) if scores else 0
        last2=scores[-2:]

        kinds={}
        for h in hist:
            kinds[h["label"]]=kinds.get(h["label"],0)+1
        kind_txt="、".join(f"{k}×{v}" for k,v in kinds.items()) or "（无）"

        hist_txt = "\n".join(
            f"{i}. [{h['label']}] 得分 {h['score']['total']}  问：{h['question'][:40]}"
            for i, h in enumerate(hist, 1)
        ) or "（无）"

        rem_txt = "、".join(
            f"{t['label']}:{t['quote'][:20]}" for t in remaining[:5]
        ) or "（无）"

        user = (
            f"候选人：{profile.get('name') or '某同学'}"
            f"（{profile.get('target_role') or '未定方向'}）\n"
            f"已答 {idx} 轮，平均分 {avg:.1f}\n"
            f"最近两题得分：{last2}\n"
            f"已覆盖的追问类型：{kind_txt}\n\n"
            f"【已问过的题】\n{hist_txt}\n\n"
            f"【还没问的追问点（{len(remaining)} 个）】\n{rem_txt}"
        )
        try:
            msg=model.invoke(
                [{
                    "role":"system","content":DECIDE_SYS
                },
                    {
                        "role":"user","content":user
                    }
                ]
            )
            raw = (msg.content or "").strip()
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
            m = re.search(r"\{.*\}", raw, flags=re.S)
            d = json.loads(m.group(0))
        except Exception:
            d = {"action": "continue", "reason": "判定失败，继续"}
        if str(d.get("action","continue")) == "stop":
            return{"ended": True,
                "end_reason": str(d.get("reason") or "模型判断该结束")[:40]}
    return {"ended": False, "end_reason": ""}
def next_q(state:InterviewState) -> dict:
    targets = state.get("targets") or []
    idx=state.get("idx") or 0
    profile=state.get("profile") or []
    t=targets[idx]
    q=make_question(t,profile)
    return {"current_q": q, "current_label": t["label"]}

DSN = os.getenv("CHECKPOINT_DSN") or ""
_pool = None
_pg_saver = None


def get_checkpointer():
    """数据库可用就用 Postgres，不可用就退回内存，别让服务起不来。"""
    global _pool, _pg_saver
    if _pg_saver is not None:
        return _pg_saver

    try:
        _pool = ConnectionPool(
            conninfo=DSN,
            min_size=1,          # ← 必须写，默认是 4
            max_size=5,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            open=True,
        )
        _pg_saver = PostgresSaver(_pool)
        _pg_saver.setup()        # 幂等：表已存在就什么都不做
        print("[checkpoint] PostgresSaver 就绪")
    except Exception as e:
        print(f"[warn] Postgres 不可用，退回内存：{type(e).__name__}: {e}")
        _pg_saver = InMemorySaver()

    return _pg_saver
builder=StateGraph(InterviewState)
builder.add_node("prepare",prepare)
builder.add_node("ask",ask)
builder.add_node("score",score)
builder.add_node("decide",decide)
builder.add_node("next_q",next_q)
builder.add_edge(START,"prepare")
builder.add_conditional_edges("prepare",
    lambda s: "end" if s.get("ended") else "ask",
    {"ask": "ask", "end": END})
builder.add_edge("ask","score")
builder.add_edge("score", "decide")
builder.add_conditional_edges("decide",
    lambda s: "end" if s.get("ended") else "next_q",
    {"next_q": "next_q", "end": END})
builder.add_edge("next_q","ask")
graph = builder.compile(checkpointer=get_checkpointer())
