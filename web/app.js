/* JobPilot 前端逻辑 —— 无依赖，原生 JS */

const API = '';           // 同源部署，留空即可

const state = {
  resumeId: null,
  file: null,
  sessionId: null,        // 面试会话
  chatSessionId: null,    // 问答会话
  answered: 0,
  total: 0,
  mode: 'auto',
  candidate: '',
  ended: false,
  scores: [],
  log: [],                // 面试气泡日志，用于重放历史会话
  busy: false,
};

const $ = (id) => document.getElementById(id);

/* ---------------- 会话记录存储 ----------------
   优先走后端接口（接 Postgres 后就有了），拿不到就退回 localStorage。
   后端一旦加上 /api/interview/sessions，这里自动切换，前端不用再改。
*/
const Sessions = (() => {
  const LS_KEY = 'jobpilot.sessions.v1';
  const cache = { interview: [], chat: [] };
  const EP = (kind) => (kind === 'interview' ? 'interview' : 'chat');

  function readLS() {
    try {
      return JSON.parse(localStorage.getItem(LS_KEY) || '{}');
    } catch (_) { return {}; }
  }
  function writeLS(obj) {
    try { localStorage.setItem(LS_KEY, JSON.stringify(obj)); } catch (_) {}
  }
  function localList(kind) {
    const all = readLS();
    return (all[kind] || []).sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
  }
  function localSave(kind, rec) {
    const all = readLS();
    const arr = all[kind] || [];
    const i = arr.findIndex((x) => x.id === rec.id);
    if (i >= 0) arr[i] = rec; else arr.unshift(rec);
    all[kind] = arr.slice(0, 60);
    writeLS(all);
  }
  function localRemove(kind, id) {
    const all = readLS();
    all[kind] = (all[kind] || []).filter((x) => x.id !== id);
    writeLS(all);
  }

  return {
    /* 列表：数据库是权威来源；只在本地存在的旧记录也保留，标 _local */
    async list(kind) {
      let remote = null;
      try {
        const r = await api(`/api/${EP(kind)}/sessions`);
        if (Array.isArray(r)) remote = r;
      } catch (_) { /* 后端没接数据库时走本地 */ }

      if (!remote) {
        cache[kind] = localList(kind);
        return cache[kind];
      }
      const seen = new Set(remote.map((x) => x.id));
      const localOnly = localList(kind)
        .filter((x) => !seen.has(x.id))
        .map((x) => Object.assign({}, x, { _local: true }));
      cache[kind] = remote.concat(localOnly);
      return cache[kind];
    },

    /* 本地存着完整气泡日志，优先用它 */
    get(kind, id) {
      return localList(kind).find((x) => x.id === id)
          || (cache[kind] || []).find((x) => x.id === id) || null;
    },

    /* 详情：面试带 history，问答带 msgs */
    async detail(kind, id) {
      const local = this.get(kind, id);
      try {
        const r = await api(`/api/${EP(kind)}/session/${id}`);
        if (r && r.id) {
          if (local && local.log) r.log = local.log;
          if (local && local.msgs) r.msgs = local.msgs;
          return r;
        }
      } catch (_) { /* 本地旧记录后端没有，正常 */ }
      return local;
    },

    save(kind, rec) {
      rec.updated_at = Date.now();
      const arr = cache[kind] || [];
      const i = arr.findIndex((x) => x.id === rec.id);
      if (i >= 0) arr[i] = rec; else arr.unshift(rec);
      cache[kind] = arr;
      localSave(kind, rec);          // 本地留一份，用于气泡重放
    },

    async remove(kind, id) {
      cache[kind] = (cache[kind] || []).filter((x) => x.id !== id);
      localRemove(kind, id);
      try {
        await api(`/api/${EP(kind)}/session/${id}`, { method: 'DELETE' });
      } catch (_) {}
    },
  };
})();

function relTime(ts) {
  if (!ts) return '';
  const d = Date.now() - ts;
  if (d < 60e3) return '刚刚';
  if (d < 3600e3) return Math.floor(d / 60e3) + ' 分钟前';
  if (d < 86400e3) return Math.floor(d / 3600e3) + ' 小时前';
  const t = new Date(ts);
  return `${t.getMonth() + 1}/${t.getDate()}`;
}

/* ---------------- 工具 ---------------- */
function toast(msg, isErr = false) {
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast show' + (isErr ? ' err' : '');
  clearTimeout(t._timer);
  t._timer = setTimeout(() => { t.className = 'toast'; }, 3200);
}

function fmtSize(n) {
  if (n < 1024) return n + ' B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
  return (n / 1024 / 1024).toFixed(1) + ' MB';
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

/* 极简 Markdown：支持标题/列表/表格/代码/粗体/引用 */
function md(src) {
  if (!src) return '';
  const blocks = [];
  let s = String(src);

  // 代码块先抽出来占位
  s = s.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    blocks.push('<pre><code>' + esc(code.replace(/\n$/, '')) + '</code></pre>');
    return '\u0000B' + (blocks.length - 1) + '\u0000';
  });

  // 表格
  s = s.replace(/(^\|.*\|\s*$\n^\|[\s:|-]+\|\s*$\n(?:^\|.*\|\s*$\n?)+)/gm, (m) => {
    const rows = m.trim().split('\n').filter(Boolean);
    if (rows.length < 2) return m;
    const head = rows[0].split('|').slice(1, -1).map((c) => c.trim());
    const body = rows.slice(2).map((r) => r.split('|').slice(1, -1).map((c) => c.trim()));
    let h = '<table><thead><tr>' + head.map((c) => '<th>' + esc(c) + '</th>').join('') + '</tr></thead><tbody>';
    body.forEach((r) => {
      h += '<tr>' + r.map((c) => '<td>' + esc(c) + '</td>').join('') + '</tr>';
    });
    return h + '</tbody></table>';
  });

  s = s.replace(/^######\s+(.*)$/gm, '<h3>$1</h3>');
  s = s.replace(/^###\s+(.*)$/gm, '<h3>$1</h3>');
  s = s.replace(/^##\s+(.*)$/gm, '<h2>$1</h2>');
  s = s.replace(/^#\s+(.*)$/gm, '<h2>$1</h2>');
  s = s.replace(/^&gt;\s?(.*)$/gm, '<blockquote>$1</blockquote>');
  s = s.replace(/^>\s?(.*)$/gm, '<blockquote>$1</blockquote>');
  s = s.replace(/(?:^- .*(?:\n|$))+/gm, (m) =>
    '<ul>' + m.trim().split('\n').map((l) =>
      '<li>' + l.replace(/^-\s*/, '') + '</li>').join('') + '</ul>');
  s = s.replace(/(?:^\d+\. .*(?:\n|$))+/gm, (m) =>
    '<ol>' + m.trim().split('\n').map((l) =>
      '<li>' + l.replace(/^\d+\.\s*/, '') + '</li>').join('') + '</ol>');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/^---$/gm, '<hr>');

  const html = s.split(/\n{2,}/).filter(Boolean).map((chunk) => {
    const t = chunk.trim();
    if (/^<(h2|h3|ul|ol|pre|table|blockquote|hr)/.test(t)) return t;
    return '<p>' + t.replace(/\n/g, '<br>') + '</p>';
  }).join('\n');

  return html.replace(/\u0000B(\d+)\u0000/g, (_, i) => blocks[Number(i)]);
}

async function api(path, opts = {}) {
  const r = await fetch(API + path, opts);
  if (!r.ok) {
    let detail = r.status + ' ' + r.statusText;
    try {
      const j = await r.json();
      if (j.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail);
    } catch (_) {}
    throw new Error(detail);
  }
  return r.json();
}

function setBtn(btn, loading) {
  if (!btn) return;
  btn.disabled = loading;
  btn.classList.toggle('loading', loading);
}

/* ---------------- Tab 切换 ---------------- */
function activateTab(name) {
  const tab = document.querySelector(`.tab[data-tab="${name}"]`);
  const panel = $('panel-' + name);
  if (!tab || !panel) return;
  document.querySelectorAll('.tab').forEach((x) => x.classList.remove('active'));
  document.querySelectorAll('.panel').forEach((x) => x.classList.remove('active'));
  tab.classList.add('active');
  panel.classList.add('active');
  if (name === 'interview') loadSessions('interview');
  if (name === 'chat') loadSessions('chat');
}

document.querySelectorAll('.tab').forEach((t) => {
  t.addEventListener('click', () => {
    activateTab(t.dataset.tab);
    history.replaceState(null, '', '#' + t.dataset.tab);
  });
});

/* 支持 /#interview 这样的直链（刷新后停在同一页） */
if (location.hash) activateTab(location.hash.slice(1));

/* ---------------- 会话侧边栏 ---------------- */
const KIND_LABEL = { interview: '面试', chat: '对话' };

function sessionItemHTML(rec, kind, activeId) {
  const meta = kind === 'interview'
    ? `${rec.answered || 0}/${rec.total || '?'} 题${rec.ended ? ' · 已结束' : ''}`
    : `${rec.count || 0} 条消息`;
  return `
    <div class="session-item${rec.id === activeId ? ' active' : ''}" data-id="${rec.id}">
      <span class="s-title">${esc(rec.title || '未命名')}</span>
      <span class="s-meta">${esc(meta)} · ${relTime(rec.updated_at)}${rec._local ? ' · 本地' : ''}</span>
      <button class="s-del" data-del="${rec.id}" title="删除">✕</button>
    </div>`;
}

async function loadSessions(kind) {
  const box = $(kind === 'interview' ? 'interviewSessions' : 'chatSessions');
  if (!box) return;
  const list = await Sessions.list(kind);
  if (!list.length) {
    box.innerHTML =
      `<p class="session-empty">还没有${KIND_LABEL[kind]}记录<br>` +
      `<span style="font-size:10.5px;opacity:.7">` +
      `${kind === 'interview' ? '跑一场面试后' : '问一句话后'}这里会出现记录` +
      `</span></p>`;
    return;
  }
  const activeId = kind === 'interview' ? state.sessionId : state.chatSessionId;
  box.innerHTML = list.map((r) => sessionItemHTML(r, kind, activeId)).join('');
  bindSessionItems(box, kind);
}

function bindSessionItems(box, kind) {
  box.querySelectorAll('.session-item').forEach((el) => {
    el.addEventListener('click', (e) => {
      if (e.target.dataset.del) return;      // 点删除按钮不触发打开
      openSession(kind, el.dataset.id)
        .catch((err) => toast('打开失败：' + err.message, true));
    });
  });
  box.querySelectorAll('.s-del').forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const id = btn.dataset.del;
      const cur = kind === 'interview' ? state.sessionId : state.chatSessionId;
      if (id === cur) {
        toast('这是当前正在用的会话，先新建一个再删', true);
        return;
      }
      await Sessions.remove(kind, id);
      loadSessions(kind);
      toast('已删除');
    });
  });
}

/* 从后端的 history 重建气泡日志（数据库里的会话没有 log 字段） */
function buildLogFromHistory(history, total, endReason) {
  const out = [];
  const n = total || history.length;
  history.forEach((h, i) => {
    out.push({ t: 'q', q: h.question, label: h.label || '',
               idx: i + 1, total: n });
    out.push({ t: 'a', text: h.answer || '' });
    if (h.score) out.push({ t: 's', score: h.score });
  });
  if (endReason) out.push({ t: 'end', reason: endReason });
  return out;
}

/* 打开一条历史会话 */
async function openSession(kind, id) {
  let rec;
  try {
    rec = await Sessions.detail(kind, id);
  } catch (e) {
    toast('打开失败：' + e.message, true);
    return;
  }
  if (!rec) { toast('记录已失效', true); return; }

  if (kind === 'interview') {
    if (state.busy) { toast('请等当前回答结束', true); return; }

    let log = rec.log || [];
    if (!log.length && (rec.history || []).length) {
      log = buildLogFromHistory(rec.history, rec.total, rec.end_reason);
    }

    state.sessionId = rec.id;
    state.mode = rec.mode || 'auto';
    state.candidate = rec.candidate || '';
    state.total = rec.total || 0;
    state.scores = rec.scores || [];
    state.log = log.slice();
    state.ended = !!rec.ended;

    const live = rec.live !== undefined ? !!rec.live : !rec.ended;
    state.answered = (rec.history || []).length || rec.answered || 0;

    paused = false;
    $('btnPauseInterview').textContent = '暂停';
    $('answerInput').disabled = false;
    $('btnSendAnswer').disabled = false;

    const body = $('interviewBody');
    body.innerHTML = '';
    log.forEach((it) => replayInterviewItem(body, it));

    // 进行中的会话：把当前该回答的题补在最后
    if (live && rec.current_question) {
      const idx = state.answered + 1;
      questionBubble(body, rec.current_question, '', idx, rec.total || 0);
      state.log.push({ t: 'q', q: rec.current_question, label: '',
                       idx, total: rec.total || 0 });
      state.answered = idx;
    }

    $('interviewInput').style.display = live ? 'flex' : 'none';
    $('btnEndInterview').style.display = live ? 'inline-flex' : 'none';
    $('btnPauseInterview').style.display = live ? 'inline-flex' : 'none';
    $('progressBox').style.display = 'block';
    updateProgress();
    if (live) $('answerInput').focus();
    loadSessions('interview');
    toast(live ? '已打开进行中的面试，可以接着答'
               : '已打开面试记录（已结束）');
    return;
  }

  // chat
  state.chatSessionId = rec.id;
  const body = $('chatBody');
  body.innerHTML = '';
  const msgs = rec.msgs || [];
  msgs.forEach((m) => {
    if (m.role === 'user') addBubble(body, 'user', esc(m.content));
    else {
      const b = addBubble(body, 'bot', '');
      b.innerHTML = `<div class="markdown">${md(m.content)}</div>`;
    }
  });
  if (!msgs.length) {
    body.innerHTML =
      '<div class="empty"><div class="empty-icon">💬</div>' +
      '<p>可以问：我这个简历投什么方向好？<br>缺什么技能？面试会被问什么？</p></div>';
  }
  body.scrollTop = body.scrollHeight;
  loadSessions('chat');
  toast('已打开对话记录');
}

function replayInterviewItem(body, it) {
  if (it.t === 'q') questionBubble(body, it.q, it.label, it.idx, it.total);
  else if (it.t === 'a') addBubble(body, 'user', esc(it.text));
  else if (it.t === 's') addBubble(body, 'bot', scoreCard(it.score));
  else if (it.t === 'end') {
    addBubble(body, 'bot',
      `<div style="font-size:11.5px;color:#6b7280">结束原因：${esc(it.reason || '')}</div>`);
  } else if (it.t === 'report') addBubble(body, 'bot', it.html);
}

/* ---------------- 健康检查 ---------------- */
(async function ping() {
  const st = $('status');
  try {
    const h = await api('/health');
    const parts = [`问答 ${h.model}`];
    if (h.report_model) parts.push(`报告 ${h.report_model}`);
    $('statusText').textContent = '已连接 · ' + parts.join(' · ');
    st.querySelector('.dot').className = 'dot ok';
  } catch (e) {
    $('statusText').textContent = '后端未启动';
    st.querySelector('.dot').className = 'dot bad';
  }
})();

/* ---------------- Tab1：上传与文件 ---------------- */
const dz = $('dropzone');
const fi = $('fileInput');

dz.addEventListener('click', () => fi.click());
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', (e) => {
  e.preventDefault();
  dz.classList.remove('drag');
  if (e.dataTransfer.files.length) pickFile(e.dataTransfer.files[0]);
});
fi.addEventListener('change', () => {
  if (fi.files.length) pickFile(fi.files[0]);
});

function pickFile(f) {
  const ok = /\.(pdf|docx|txt)$/i.test(f.name);
  if (!ok) { toast('只支持 PDF / DOCX / TXT', true); return; }
  if (f.size > 10 * 1024 * 1024) { toast('文件不能超过 10 MB', true); return; }
  state.file = f;
  $('fileName').textContent = f.name;
  $('fileSize').textContent = fmtSize(f.size);
  $('filebar').classList.add('show');
  $('btnAnalyze').disabled = false;
}

$('clearFile').addEventListener('click', (e) => {
  e.stopPropagation();
  state.file = null;
  fi.value = '';
  $('filebar').classList.remove('show');
  $('btnAnalyze').disabled = true;
});

$('btnAnalyze').addEventListener('click', async () => {
  if (!state.file) return;
  const btn = $('btnAnalyze');
  setBtn(btn, true);
  const fd = new FormData();
  fd.append('file', state.file);
  fd.append('jd', $('jdInput').value || '');

  try {
    const res = await api('/api/analyze', { method: 'POST', body: fd });
    state.resumeId = res.resume_id;
    $('analyzeEmpty').style.display = 'none';
    $('analyzeResult').style.display = 'block';
    $('analyzeResult').innerHTML = md(res.result || '（无内容）');
    $('analyzeActions').style.display = 'flex';
    toast(res.cached ? '命中缓存，秒出结果' : '分析完成');

    // 更新面试 Tab 的简历状态
    const p = $('resumePill');
    p.innerHTML = '<span class="pill">' + esc(state.file.name) + ' · 已就绪</span>';
    const nt = $('interviewNotice');
    nt.textContent = '简历已就绪，可以开始面试。';
    nt.classList.add('ok');
    $('btnStartInterview').disabled = false;
  } catch (e) {
    toast('分析失败：' + e.message, true);
  } finally {
    setBtn(btn, false);
  }
});

$('btnCopy').addEventListener('click', () => {
  const txt = $('analyzeResult').innerText;
  navigator.clipboard.writeText(txt).then(
    () => toast('已复制'),
    () => toast('复制失败', true));
});

$('btnGoInterview').addEventListener('click', () => {
  document.querySelector('.tab[data-tab="interview"]').click();
});

/* ---------------- Tab2：模拟面试 ---------------- */
function addBubble(body, role, html) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  const av = document.createElement('div');
  av.className = 'av';
  av.textContent = role === 'user' ? '我' : 'AI';
  const b = document.createElement('div');
  b.className = 'bubble';
  b.innerHTML = html;
  wrap.appendChild(av);
  wrap.appendChild(b);
  body.appendChild(wrap);
  body.scrollTop = body.scrollHeight;
  return b;
}

function typingBubble(body) {
  const wrap = document.createElement('div');
  wrap.className = 'msg bot';
  wrap.innerHTML =
    '<div class="av">AI</div><div class="bubble">' +
    '<div class="typing"><span></span><span></span><span></span></div></div>';
  body.appendChild(wrap);
  body.scrollTop = body.scrollHeight;
  return wrap;
}

const TAG_CLASS = {
  '推断': 'inference',
  '数字存疑': 'number',
  '技能缺口': 'gap',
  '项目模糊': 'vague',
  '技能深度': 'skill',
};

function questionBubble(body, q, label, idx, total) {
  const tagCls = TAG_CLASS[label] || 'vague';
  const html =
    (label ? `<span class="tag ${tagCls}">${esc(label)}</span>` : '') +
    `<div style="font-size:11px;color:#6b7280;margin-bottom:6px">第 ${idx} / ${total} 题</div>` +
    `<div>${esc(q)}</div>`;
  return addBubble(body, 'bot', html);
}

function scoreCard(score) {
  const t = score.total ?? 2;
  const cls = t >= 4 ? 'high' : (t >= 3 ? 'mid' : 'low');
  return `
    <div class="score-card">
      <div class="score-head">
        <span class="score-total ${cls}">${t}</span>
        <span style="font-size:11px;color:#6b7280">/ 5 分</span>
      </div>
      <div class="score-dims">
        <span>逻辑 <b>${score.logic ?? '-'}</b></span>
        <span>完整 <b>${score.complete ?? '-'}</b></span>
        <span>表达 <b>${score.express ?? '-'}</b></span>
      </div>
      ${score.comment ? `<div class="score-comment">${esc(score.comment)}</div>` : ''}
    </div>`;
}

async function startInterview() {
  const body = $('interviewBody');
  const btn = $('btnStartInterview');

  if (!state.resumeId) {
    toast('请先在「简历分析」里上传并分析一份简历', true);
    return;
  }

  const mode = document.querySelector('input[name="imode"]:checked')?.value || 'auto';
  const maxRounds = Number($('maxRounds')?.value || 8);

  setBtn(btn, true);

  body.innerHTML = '';
  state.answered = 0;
  state.scores = [];
  state.mode = mode;
  state.total = maxRounds;
  state.log = [];
  $('avgScore').textContent = '—';

  const tip = typingBubble(body);
  try {
    const res = await api('/api/interview/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ resume_id: state.resumeId, mode, max_rounds: maxRounds }),
    });
    tip.remove();

    state.sessionId = res.session_id;
    state.total = res.total;
    state.answered = 1;
    state.candidate = res.candidate || '面试';
    state.ended = false;

    $('interviewInput').style.display = 'flex';
    $('btnEndInterview').style.display = 'inline-flex';
    $('btnPauseInterview').style.display = 'inline-flex';
    $('progressBox').style.display = 'block';
    updateProgress();

    questionBubble(body, res.question, res.label, res.index, res.total);
    state.log.push({ t: 'q', q: res.question, label: res.label,
                     idx: res.index, total: res.total });
    saveInterviewSession(false);
    $('answerInput').focus();
  } catch (e) {
    tip.remove();
    addBubble(body, 'bot', `<span style="color:#dc2626">${esc(e.message)}</span>`);
    toast(e.message, true);
  } finally {
    setBtn(btn, false);
  }
}

/* 把当前面试状态写进会话记录 */
function saveInterviewSession(ended, endReason) {
  if (!state.sessionId) return;
  const rec = Sessions.get('interview', state.sessionId) || {};
  const who = state.candidate || '面试';
  const how = state.mode === 'auto' ? '模型判断' : `${state.total || '?'} 题`;
  const isEnded = ended ?? rec.ended ?? false;
  state.ended = isEnded;
  Sessions.save('interview', {
    id: state.sessionId,
    title: rec.title || `${who} · ${how}`,
    candidate: who,
    mode: state.mode,
    answered: state.answered,
    total: state.total,
    ended: isEnded,
    end_reason: endReason || rec.end_reason || '',
    scores: state.scores,
    log: state.log || [],
    created_at: rec.created_at || Date.now(),
  });
  loadSessions('interview');
}

$('btnStartInterview').addEventListener('click', startInterview);

/* 模式切换：固定题数时才显示题数下拉 */
document.querySelectorAll('input[name="imode"]').forEach((r) => {
  r.addEventListener('change', () => {
    const fixed = document.querySelector('input[name="imode"]:checked').value === 'fixed';
    $('fixedHint').style.display = fixed ? 'block' : 'none';
  });
});

/* 暂停 / 恢复 */
let paused = false;

$('btnPauseInterview').addEventListener('click', async () => {
  if (!state.sessionId) return;
  const btn = $('btnPauseInterview');
  try {
    if (!paused) {
      const r = await api('/api/interview/pause', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: state.sessionId }),
      });
      paused = true;
      btn.textContent = '继续回答';
      $('answerInput').disabled = true;
      $('btnSendAnswer').disabled = true;
      toast(`已暂停，已回答 ${r.answered} 题，进度保留`);
    } else {
      await api('/api/interview/resume', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: state.sessionId }),
      });
      paused = false;
      btn.textContent = '暂停';
      $('answerInput').disabled = false;
      $('btnSendAnswer').disabled = false;
      $('answerInput').focus();
      toast('已恢复');
    }
  } catch (e) {
    toast(e.message, true);
  }
});

function updateProgress() {
  // auto 模式题数不固定，进度显示"已答第 N 题"，不显示分母
  if (state.mode === 'auto') {
    // 进行中：answered 是"当前第几题"，已答 = answered - 1
    // 已结束：answered 就是已答题数
    const done = state.ended ? state.answered : state.answered - 1;
    $('progressText').textContent = `已答 ${done} 题`;
    const pct = Math.min(100, (done / 8) * 100);
    $('progressFill').style.width = pct + '%';
  } else {
    const pct = state.total ? (state.answered / state.total) * 100 : 0;
    $('progressFill').style.width = pct + '%';
    $('progressText').textContent = `${state.answered} / ${state.total}`;
  }
  if (state.scores.length) {
    const avg = state.scores.reduce((a, b) => a + b, 0) / state.scores.length;
    $('avgScore').textContent = avg.toFixed(1);
  }
}

async function sendAnswer() {
  const ta = $('answerInput');
  const text = ta.value.trim();
  if (!text || !state.sessionId) return;
  if (state.busy) return;

  const body = $('interviewBody');
  state.busy = true;
  ta.value = '';

  addBubble(body, 'user', esc(text));
  const tip = typingBubble(body);

  try {
    const res = await api('/api/interview/answer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: state.sessionId, answer: text }),
    });
    tip.remove();

    state.scores.push(res.score.total);
    addBubble(body, 'bot', scoreCard(res.score));
    state.log.push({ t: 'a', text });
    state.log.push({ t: 's', score: res.score });

    if (res.done) {
      $('interviewInput').style.display = 'none';
      $('btnEndInterview').style.display = 'none';
      $('btnPauseInterview').style.display = 'none';
      if (res.end_reason) {
        addBubble(body, 'bot',
          `<div style="font-size:11.5px;color:#6b7280">结束原因：${esc(res.end_reason)}</div>`);
        state.log.push({ t: 'end', reason: res.end_reason });
      }
      saveInterviewSession(true, res.end_reason);
      await endInterview(true);
    } else {
      state.answered += 1;
      updateProgress();
      questionBubble(body, res.question, res.label, res.index, res.total);
      state.log.push({ t: 'q', q: res.question, label: res.label,
                       idx: res.index, total: res.total });
      saveInterviewSession(false);
      ta.focus();
    }
  } catch (e) {
    tip.remove();
    addBubble(body, 'bot', `<span style="color:#dc2626">${esc(e.message)}</span>`);
    toast(e.message, true);
    // 后端重启过 / 会话已被清理：这条记录只剩本地回放，标成已结束
    if (/会话不存在|已结束/.test(e.message)) {
      $('interviewInput').style.display = 'none';
      $('btnEndInterview').style.display = 'none';
      $('btnPauseInterview').style.display = 'none';
      saveInterviewSession(true, '服务重启，会话已失效');
    }
  } finally {
    state.busy = false;
  }
}

$('btnSendAnswer').addEventListener('click', sendAnswer);

async function endInterview(auto) {
  if (!state.sessionId) return;
  const body = $('interviewBody');
  const tip = typingBubble(body);
  try {
    const res = await api('/api/interview/end', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: state.sessionId }),
    });
    tip.remove();

    const html = `
      <div class="summary-card">
        <h3>面试报告${auto ? '' : '（提前结束）'}</h3>
        <div class="summary-stats">
          <div><div class="num">${res.rounds}</div><div class="lbl">回答题数</div></div>
          <div><div class="num">${res.average}</div><div class="lbl">平均分</div></div>
          <div><div class="num">${res.strong}</div><div class="lbl">强项题</div></div>
          <div><div class="num">${res.weak}</div><div class="lbl">弱项题</div></div>
        </div>
        <div class="summary-advice">${esc(res.advice)}</div>
      </div>`;
    addBubble(body, 'bot', html);
    $('interviewInput').style.display = 'none';
    $('btnEndInterview').style.display = 'none';
    $('btnPauseInterview').style.display = 'none';

    // 把报告也存进会话记录，重开时能重放
    state.log = state.log || [];
    state.log.push({ t: 'report', html });
    state.scores = (state.log || []).filter((x) => x.t === 's')
      .map((x) => x.score.total);
    saveInterviewSession(true);
    toast('面试已结束');
  } catch (e) {
    tip.remove();
    toast(e.message, true);
  }
}

$('btnEndInterview').addEventListener('click', () => endInterview(false));

$('answerInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    sendAnswer();
  }
});

/* ---------------- Tab3：自由问答 ---------------- */
const chatBody = $('chatBody');

async function sendChat(text) {
  if (!text.trim() || state.busy) return;
  state.busy = true;

  // 新对话：先拿一个 session_id
  if (!state.chatSessionId) {
    state.chatSessionId = 'c' + Date.now().toString(36) +
      Math.random().toString(36).slice(2, 6);
  }

  const holder = chatBody.querySelector('.empty');
  if (holder) holder.remove();

  addBubble(chatBody, 'user', esc(text));
  const tip = typingBubble(chatBody);

  try {
    const res = await api('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text,
        session_id: state.chatSessionId,
        resume_id: state.resumeId,
      }),
    });
    tip.remove();
    state.chatSessionId = res.session_id;
    const b = addBubble(chatBody, 'bot', '');
    b.innerHTML = `<div class="markdown">${md(res.reply)}</div>`;
    chatBody.scrollTop = chatBody.scrollHeight;

    // 存进侧边栏记录
    const rec = Sessions.get('chat', state.chatSessionId) || {};
    const msgs = (rec.msgs || []).concat([
      { role: 'user', content: text },
      { role: 'assistant', content: res.reply },
    ]);
    Sessions.save('chat', {
      id: state.chatSessionId,
      title: rec.title || text.slice(0, 22),
      msgs,
      count: msgs.length,
      created_at: rec.created_at || Date.now(),
    });
    loadSessions('chat');
  } catch (e) {
    tip.remove();
    addBubble(chatBody, 'bot',
      `<span style="color:#dc2626">${esc(e.message)}</span>`);
    toast(e.message, true);
  } finally {
    state.busy = false;
  }
}

$('btnSendChat').addEventListener('click', () => {
  const ta = $('chatInput');
  const v = ta.value.trim();
  if (!v) return;
  ta.value = '';
  sendChat(v);
});

$('chatInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    $('btnSendChat').click();
  }
});

document.querySelectorAll('.chip').forEach((c) => {
  c.addEventListener('click', () => sendChat(c.dataset.q));
});

$('btnResetChat').addEventListener('click', async () => {
  if (state.chatSessionId) {
    try {
      await api('/api/chat/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: state.chatSessionId }),
      });
    } catch (_) {}
  }
  state.chatSessionId = null;
  chatBody.innerHTML =
    '<div class="empty"><div class="empty-icon">💬</div>' +
    '<p>可以问：我这个简历投什么方向好？<br>缺什么技能？面试会被问什么？</p></div>';
  loadSessions('chat');
  toast('已开新对话');
});

/* 侧边栏「＋」：新建会话 */
$('btnNewInterview').addEventListener('click', () => {
  if (state.busy) { toast('请等当前回答结束', true); return; }
  state.sessionId = null;
  state.log = [];
  state.scores = [];
  state.answered = 0;
  state.total = 0;
  $('interviewBody').innerHTML =
    '<div class="empty"><div class="empty-icon">🎤</div>' +
    '<p>点「开始面试」后，这里会出现第一道题</p></div>';
  $('interviewInput').style.display = 'none';
  $('btnEndInterview').style.display = 'none';
  $('btnPauseInterview').style.display = 'none';
  $('progressBox').style.display = 'none';
  $('avgScore').textContent = '—';
  loadSessions('interview');
  toast('已清空，可以开始新面试');
});

$('btnNewChat').addEventListener('click', () => {
  state.chatSessionId = null;
  chatBody.innerHTML =
    '<div class="empty"><div class="empty-icon">💬</div>' +
    '<p>可以问：我这个简历投什么方向好？<br>缺什么技能？面试会被问什么？</p></div>';
  loadSessions('chat');
  toast('已开新对话');
});

/* 启动时拉一次两个列表 */
loadSessions('interview');
loadSessions('chat');
