"""单文件离线演示页（契约 §13）：场景回放 → 特征曲线 → 判级 → 处置分支/倒计时 → 报告 → 问答。

不依赖任何 CDN / 外部静态资源；所有数据来自本机 FastAPI 接口。
"""

from __future__ import annotations

from app.config import get_settings

_DEMO_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>驾驶疲劳风险处置 Agent · 演示</title>
<style>
  :root { --bg:#0f172a; --panel:#16213a; --line:#27324d; --text:#e6edf7; --muted:#93a4bf;
          --high:#f87171; --medium:#fbbf24; --low:#34d399; --accent:#60a5fa; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif; }
  header { padding:18px 24px; border-bottom:1px solid var(--line); display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
  header h1 { font-size:18px; margin:0; font-weight:600; }
  .badge { padding:2px 10px; border:1px solid var(--line); border-radius:999px; color:var(--muted); font-size:12px; }
  main { max-width:1180px; margin:0 auto; padding:20px 24px 60px; display:grid; gap:18px; }
  section { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }
  section h2 { margin:0 0 12px; font-size:15px; color:var(--accent); font-weight:600; }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  button { background:#22304e; color:var(--text); border:1px solid #33436a; border-radius:8px; padding:7px 14px;
           cursor:pointer; font-size:13px; }
  button:hover { border-color:var(--accent); }
  button.primary { background:#1d4ed8; border-color:#1d4ed8; }
  button.warn { background:#92400e; border-color:#b45309; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  input, textarea, select { background:#0d152b; border:1px solid #2c3a5c; color:var(--text); border-radius:8px;
           padding:8px 10px; font:inherit; }
  input[type=text] { min-width:220px; }
  textarea { width:100%; min-height:64px; resize:vertical; }
  .muted { color:var(--muted); font-size:12px; }
  .charts { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:12px; }
  canvas { width:100%; height:150px; background:#0b1224; border:1px solid #1f2b45; border-radius:8px; }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:8px; margin-top:10px; }
  .stat { background:#0d152b; border:1px solid #1f2b45; border-radius:8px; padding:8px 10px; }
  .stat b { display:block; font-size:16px; }
  .stat span { color:var(--muted); font-size:12px; }
  .risk-high { color:var(--high); } .risk-medium { color:var(--medium); } .risk-low { color:var(--low); }
  .event-card { background:#0d152b; border:1px solid #1f2b45; border-left:4px solid var(--muted); border-radius:8px;
           padding:10px 12px; margin-top:8px; }
  .event-card.high { border-left-color:var(--high); } .event-card.medium { border-left-color:var(--medium); }
  .event-card.low { border-left-color:var(--low); }
  .pill { display:inline-block; padding:1px 8px; border-radius:999px; background:#1e293b; font-size:12px; margin-right:6px; }
  pre.log { background:#0b1224; border:1px solid #1f2b45; border-radius:8px; padding:10px; overflow:auto;
           max-height:220px; font-size:12px; white-space:pre-wrap; }
  .tool-call { font-size:12px; color:var(--muted); }
  .source { border-left:2px solid var(--accent); padding-left:8px; margin:6px 0; font-size:12px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width: 860px) { .grid2 { grid-template-columns:1fr; } }
  .err { color:var(--high); font-size:12px; }
  a { color:var(--accent); }
</style>
</head>
<body>
<header>
  <h1>驾驶疲劳风险处置 Agent</h1>
  <span class="badge" id="healthBadge">健康检查中…</span>
  <span class="badge">端口 8001 · 离线演示</span>
  <span class="muted">特征 → 事件 → 判级 → LangGraph 双图处置 → 报告 → 问答</span>
</header>
<main>

<section>
  <h2>① 场景回放（确定性合成关键点 fixtures）</h2>
  <div class="row">
    <button data-scenario="normal">normal · 正常</button>
    <button data-scenario="blink">blink · 闭眼</button>
    <button data-scenario="yawn">yawn · 哈欠</button>
    <button data-scenario="head_down">head_down · 低头</button>
    <span class="muted" id="replayHint">300 帧 / 20 秒 / 逐帧特征</span>
  </div>
  <div class="charts" style="margin-top:12px">
    <div><div class="muted">EAR（1€ 平滑展示）</div><canvas id="earChart" width="600" height="150"></canvas></div>
    <div><div class="muted">MAR</div><canvas id="marChart" width="600" height="150"></canvas></div>
    <div><div class="muted">PERCLOS30s / 闭眼毫秒</div><canvas id="perclosChart" width="600" height="150"></canvas></div>
  </div>
  <div class="stats" id="replayStats"></div>
</section>

<section>
  <h2>② 注入事件：判级 + 处置分支</h2>
  <div class="row">
    <input type="text" id="vin" value="LSVFA49J8N2123456" maxlength="17" title="17 位 VIN">
    <button class="primary" id="injectHigh">注入高危事件（高速夜间/闭眼）</button>
    <button id="injectNormal">注入低危事件</button>
    <span class="muted">时间戳取当前时刻；低于 60 秒不算迟到</span>
  </div>
  <div id="eventResult"></div>
</section>

<section>
  <h2>③ 最近事件与处置状态（WAITING 倒计时 / 超时只升级一次）</h2>
  <div class="row"><button id="refreshEvents">刷新事件列表</button>
    <span class="muted">司机回复 resting 结束处置；continue 保持等待到超时</span></div>
  <div id="eventsList"></div>
</section>

<section>
  <h2>④ 行程报告（SQL 统计 + 数字校验）</h2>
  <div class="row">
    <input type="text" id="reportTrip" placeholder="tripId（留空用最近事件的行程）">
    <button class="primary" id="genReport">生成报告</button>
    <span class="muted" id="reportHint"></span>
  </div>
  <div id="reportBox"></div>
</section>

<section>
  <h2>⑤ 问答（实时数据强制走工具，知识库带来源）</h2>
  <div class="row">
    <input type="text" id="chatVin" placeholder="vin（可选）">
    <input type="text" id="chatTrip" placeholder="tripId（可选）">
  </div>
  <textarea id="chatMsg" style="margin-top:10px">我这趟的疲劳风险怎么样？顺便说说夜间高速为什么更容易疲劳？</textarea>
  <div class="row" style="margin-top:8px">
    <button class="primary" id="sendChat">发送</button>
    <span class="muted">离线模式下用规则意图分类 + 知识库检索，数值全部来自工具/数据库</span>
  </div>
  <div id="chatBox"></div>
</section>

<section>
  <h2>⑥ 工具清单（GET /tools）</h2>
  <div id="toolsBox" class="muted">加载中…</div>
</section>

</main>
<script>
const $ = (id) => document.getElementById(id);
const RISK = { high: "高危", medium: "中危", low: "低危" };
const STATUS = { WAITING: "等待司机反馈", CLOSED: "已关闭", ESCALATED: "已升级", SILENT: "静默", SUPPRESSED: "冷却抑制", LATE_PENDING: "迟到待补偿", SAVED: "已保存" };
let lastTripId = null;

async function api(path, options) {
  const res = await fetch(path, Object.assign({ headers: { "Content-Type": "application/json" } }, options || {}));
  let body = null;
  try { body = await res.json(); } catch (e) { body = null; }
  if (!res.ok) {
    const msg = body && body.error ? (body.error.message || body.error.code) : ("HTTP " + res.status);
    throw new Error(msg);
  }
  return body;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

async function loadHealth() {
  try {
    const h = await api("/health");
    $("healthBadge").textContent = "服务正常 · LLM " + h.llm + " · DB " + h.db + " · 工具 " + h.tools;
  } catch (e) { $("healthBadge").textContent = "健康检查失败：" + e.message; }
}

function drawChart(canvas, series, opts) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 26;
  ctx.clearRect(0, 0, W, H);
  const xs = series[0].data;
  const maxY = opts.maxY;
  ctx.strokeStyle = "#1f2b45"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad + (H - pad * 1.4) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 6, y); ctx.stroke();
    ctx.fillStyle = "#64748b"; ctx.font = "10px sans-serif";
    ctx.fillText(String(Math.round(maxY * (4 - i) / 4 * 100) / 100), 2, y + 3);
  }
  const n = xs.length || 1;
  series.forEach((s) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.5; ctx.beginPath();
    s.data.forEach((v, i) => {
      const x = pad + (W - pad - 8) * i / Math.max(1, n - 1);
      const y = H - pad * 0.4 - (H - pad * 1.4) * Math.min(1, v / maxY);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.fillStyle = "#93a4bf"; ctx.font = "10px sans-serif";
  ctx.fillText(opts.label, pad + 4, 12);
  if (opts.threshold !== undefined) {
    const y = H - pad * 0.4 - (H - pad * 1.4) * Math.min(1, opts.threshold / maxY);
    ctx.strokeStyle = "#f87171"; ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.moveTo(pad, y); ctx.lineTo(W - 6, y); ctx.stroke(); ctx.setLineDash([]);
  }
}

function renderReplay(payload) {
  const frames = payload.frames || [];
  $("replayHint").textContent = payload.summary ? ("场景 " + payload.scenario + " · " + frames.length + " 帧") : "";
  drawChart($("earChart"), [{ data: frames.map(f => f.ear), color: "#60a5fa" }], { maxY: 0.5, label: "EAR", threshold: frames.length ? frames[0].earThreshold : 0.18 });
  drawChart($("marChart"), [{ data: frames.map(f => f.mar), color: "#fbbf24" }], { maxY: 1.0, label: "MAR", threshold: 0.6 });
  drawChart($("perclosChart"), [
    { data: frames.map(f => f.perclos30s), color: "#f87171" },
    { data: frames.map(f => (f.closedDurationMs || 0) / 10000), color: "#a78bfa", width: 1 }
  ], { maxY: 1.0, label: "PERCLOS30s / 闭眼毫秒÷10000", threshold: 0.5 });
  const s = payload.summary || {};
  const box = $("replayStats"); box.innerHTML = "";
  const stats = [
    ["最大 PERCLOS30s", s.maxPerclos30s], ["最长连续闭眼(ms)", s.maxClosedDurationMs],
    ["哈欠次数(60s)", s.maxYawnCount60s], ["最大低头角度(°)", s.maxPitchAbs],
    ["丢帧数", s.droppedFrames], ["标定阈值", s.earThreshold]
  ];
  stats.forEach(([k, v]) => { const d = el("div", "stat"); d.appendChild(el("b", null, v === undefined || v === null ? "-" : String(v))); d.appendChild(el("span", null, k)); box.appendChild(d); });
}

async function replay(scenario) {
  try {
    const data = await api("/features/replay?scenario=" + scenario + "&limit=300");
    renderReplay(data);
  } catch (e) { $("replayHint").textContent = "回放失败：" + e.message; }
}

function nowIso() {
  const d = new Date();
  const pad = (n, w) => String(n).padStart(w, "0");
  const off = -d.getTimezoneOffset();
  const sign = off >= 0 ? "+" : "-";
  const abs = Math.abs(off);
  return d.getFullYear() + "-" + pad(d.getMonth() + 1, 2) + "-" + pad(d.getDate(), 2) + "T" +
    pad(d.getHours(), 2) + ":" + pad(d.getMinutes(), 2) + ":" + pad(d.getSeconds(), 2) + "." +
    pad(d.getMilliseconds(), 3) + sign + pad(Math.floor(abs / 60), 2) + ":" + pad(abs % 60, 2);
}

function baseEvent(high) {
  const vin = $("vin").value.trim() || "LSVFA49J8N2123456";
  return {
    eventId: "EV-DEMO-" + Date.now(),
    vin: vin,
    timestamp: nowIso(),
    features: high ? {
      ear: 0.11, earLeft: 0.10, earRight: 0.12, mar: 0.32, perclos30s: 0.62, perclos60s: 0.36,
      closedDurationMs: 4200, yawnCount60s: 1, headPose: { pitch: 6.5, yaw: 2.0, roll: -1.5 }, gazeOffset: { x: 0.12, y: 0.08 }
    } : {
      ear: 0.29, earLeft: 0.28, earRight: 0.30, mar: 0.22, perclos30s: 0.06, perclos60s: 0.05,
      closedDurationMs: 180, yawnCount60s: 0, headPose: { pitch: 1.5, yaw: 0.5, roll: 0.2 }, gazeOffset: { x: 0.05, y: 0.03 }
    },
    context: {
      speedKph: high ? 108 : 62, continuousDriveMin: high ? 185 : 35,
      localTime: high ? "02:15" : "10:30",
      roadType: high ? "highway" : "urban", weather: high ? "clear" : "cloudy"
    }
  };
}

function riskClass(level) { return "risk-" + level; }

function renderEvent(result) {
  const box = $("eventResult"); box.innerHTML = "";
  if (!result) return;
  const card = el("div", "event-card " + result.riskLevel);
  const head = el("div");
  head.innerHTML = "<b class='" + riskClass(result.riskLevel) + "'>" + RISK[result.riskLevel] + "（风险分 " + result.riskScore + "）</b>"
    + " <span class='pill'>branch: " + result.disposition.branch + "</span>"
    + "<span class='pill'>status: " + (STATUS[result.disposition.status] || result.disposition.status) + "</span>"
    + (result.disposition.deadline ? "<span class='pill'>deadline: " + result.disposition.deadline + "</span>" : "")
    + (result.disposition.suppressed ? "<span class='pill'>冷却抑制</span>" : "");
  card.appendChild(head);
  const reasons = el("div", "muted", "触发原因：" + (result.reasons || []).join("；"));
  card.appendChild(reasons);
  const actions = el("div", "muted", "话术：处置分支 " + result.disposition.branch + "，notifyCount=" + result.disposition.notifyCount);
  card.appendChild(actions);
  const replyRow = el("div", "row");
  if (result.disposition.status === "WAITING") {
    const b1 = el("button", "primary", "司机回复：已在休息");
    b1.onclick = () => reply(result.eventId, "resting");
    const b2 = el("button", "warn", "司机回复：还能继续开");
    b2.onclick = () => reply(result.eventId, "continue");
    replyRow.appendChild(b1); replyRow.appendChild(b2);
    const t = el("span", "muted", "倒计时：计算中…");
    replyRow.appendChild(t);
    startCountdown(result.disposition.deadline, t);
  }
  card.appendChild(replyRow);
  box.appendChild(card);
  if (result.tripId) lastTripId = result.tripId;
}

function startCountdown(deadlineIso, node) {
  if (!deadlineIso) { node.textContent = ""; return; }
  const end = new Date(deadlineIso).getTime();
  const tick = () => {
    const left = end - Date.now();
    if (left <= 0) { node.textContent = "已超时：后台调度将自动升级（只升级一次）"; return; }
    node.textContent = "倒计时：" + Math.ceil(left / 1000) + " 秒后超时升级";
    setTimeout(tick, 1000);
  };
  tick();
}

async function inject(high) {
  try {
    const payload = baseEvent(high);
    const result = await api("/events", { method: "POST", body: JSON.stringify(payload) });
    renderEvent(result);
    if (result.tripId) { $("reportTrip").value = result.tripId; $("chatTrip").value = result.tripId; }
    $("chatVin").value = payload.vin;
    refreshEvents();
  } catch (e) {
    const box = $("eventResult"); box.innerHTML = "<div class='err'>注入失败：" + e.message + "</div>";
  }
}

async function reply(eventId, value) {
  try {
    const result = await api("/events/" + encodeURIComponent(eventId) + "/reply", { method: "POST", body: JSON.stringify({ reply: value }) });
    const old = $("eventResult").firstChild;
    if (old) old.remove();
    const card = el("div", "event-card");
    card.appendChild(el("div", null, "司机回复已记录：" + (value === "resting" ? "已在休息" : "继续驾驶") + " · 状态 " + (STATUS[result.status] || result.status)));
    $("eventResult").appendChild(card);
    refreshEvents();
  } catch (e) { alert("回复失败：" + e.message); }
}

async function refreshEvents() {
  try {
    const data = await api("/events?limit=8");
    const box = $("eventsList"); box.innerHTML = "";
    if (!data.count) { box.appendChild(el("div", "muted", "暂无事件，先注入一条高危事件。")); return; }
    data.events.forEach((e) => {
      const card = el("div", "event-card " + e.riskLevel);
      const line = el("div");
      line.innerHTML = "<b class='" + riskClass(e.riskLevel) + "'>" + RISK[e.riskLevel] + "</b>"
        + " <span class='pill'>" + e.vin + "</span>"
        + "<span class='pill'>" + (e.tripId || "-") + "</span>"
        + "<span class='pill'>" + e.timestamp + "</span>"
        + " <span class='muted'>score " + e.riskScore + " · " + (e.reasons || []).slice(0, 2).join("；") + "</span>";
      card.appendChild(line);
      box.appendChild(card);
    });
    if (data.events[0]) {
      if (!$("reportTrip").value) $("reportTrip").value = data.events[0].tripId || "";
      if (!$("chatTrip").value) $("chatTrip").value = data.events[0].tripId || "";
      if (!$("chatVin").value) $("chatVin").value = data.events[0].vin || "";
    }
  } catch (e) { $("eventsList").textContent = "刷新失败：" + e.message; }
}

async function generateReport() {
  const tripId = $("reportTrip").value.trim();
  if (!tripId) { $("reportHint").textContent = "请先注入事件或填写 tripId"; return; }
  $("reportHint").textContent = "生成中…";
  try {
    const report = await api("/trips/" + encodeURIComponent(tripId) + "/report", { method: "POST" });
    $("reportHint").textContent = report.numberCheck.passed ? "数字校验通过" : "数字校验未通过（已回退模板）";
    const box = $("reportBox"); box.innerHTML = "";
    const stats = report.stats || {};
    const grid = el("div", "stats");
    [["事件总数", stats.eventCount], ["高危", (stats.byRisk || {}).high], ["中危", (stats.byRisk || {}).medium],
     ["低危", (stats.byRisk || {}).low], ["最大 PERCLOS30s", stats.maxPerclos30s],
     ["最长闭眼(ms)", stats.maxClosedDurationMs], ["平均车速", stats.avgSpeedKph],
     ["数字校验", report.numberCheck.passed ? "通过" : "未通过"]].forEach(([k, v]) => {
      const d = el("div", "stat"); d.appendChild(el("b", null, v === undefined || v === null ? "-" : String(v))); d.appendChild(el("span", null, k)); grid.appendChild(d);
    });
    box.appendChild(grid);
    const nar = el("div", "event-card"); nar.style.marginTop = "12px";
    nar.appendChild(el("div", null, report.narrative));
    box.appendChild(nar);
    const evi = el("div", "muted", "证据事件：" + ((report.evidence && report.evidence.eventIds) || []).join("、"));
    box.appendChild(evi);
  } catch (e) { $("reportHint").textContent = "生成失败：" + e.message; }
}

async function sendChat() {
  const message = $("chatMsg").value.trim();
  if (!message) return;
  const box = $("chatBox"); box.innerHTML = "<div class='muted'>思考中…</div>";
  try {
    const payload = { message: message };
    if ($("chatVin").value.trim()) payload.vin = $("chatVin").value.trim();
    if ($("chatTrip").value.trim()) payload.tripId = $("chatTrip").value.trim();
    const result = await api("/chat", { method: "POST", body: JSON.stringify(payload) });
    box.innerHTML = "";
    const card = el("div", "event-card");
    card.appendChild(el("div", null, result.reply));
    const meta = el("div", "tool-call", "intent: " + result.intent + " · 意图方法: " + result.intentMethod + " · 工具规划: " + result.planMethod + " · usedLlm: " + result.usedLlm + " · " + result.latencyMs + " ms");
    card.appendChild(meta);
    (result.toolCalls || []).forEach((call) => {
      card.appendChild(el("div", "tool-call", "工具调用：" + call.name + " " + JSON.stringify(call.params) + (call.ok ? " ✓" : " ✗")));
    });
    (result.sources || []).forEach((src) => {
      const node = el("div", "source");
      node.innerHTML = "<b>" + src.title + "</b><br>" + src.content + "<div class='muted'>来源：" + src.source + "</div>";
      card.appendChild(node);
    });
    box.appendChild(card);
  } catch (e) { box.innerHTML = "<div class='err'>问答失败：" + e.message + "</div>"; }
}

async function loadTools() {
  try {
    const data = await api("/tools");
    const box = $("toolsBox"); box.innerHTML = "";
    data.tools.forEach((t) => {
      const card = el("div", "event-card");
      card.innerHTML = "<b>" + t.name + "</b> <span class='pill'>" + (t.readOnly ? "只读" : "写") + "</span>"
        + "<span class='pill'>权限：" + (t.allowedBranches || []).join("/") + "</span>"
        + "<div class='muted'>" + t.description + "</div>";
      box.appendChild(card);
    });
  } catch (e) { $("toolsBox").textContent = "工具清单加载失败：" + e.message; }
}

document.querySelectorAll("[data-scenario]").forEach((btn) => {
  btn.onclick = () => replay(btn.getAttribute("data-scenario"));
});
$("injectHigh").onclick = () => inject(true);
$("injectNormal").onclick = () => inject(false);
$("refreshEvents").onclick = refreshEvents;
$("genReport").onclick = generateReport;
$("sendChat").onclick = sendChat;

loadHealth();
loadTools();
replay("normal");
refreshEvents();
</script>
</body>
</html>
"""


def build_demo_html() -> str:
    settings = get_settings()
    return _DEMO_HTML.replace("驾驶疲劳风险处置 Agent · 演示", f"{settings.app_name} · 演示")
