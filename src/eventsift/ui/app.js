"use strict";
const $ = (s, at = document) => at.querySelector(s);
const el = (tag, cls = "", text = "") => { const x = document.createElement(tag); if (cls) x.className = cls; if (text) x.textContent = text; return x; };
const icon = (name, cls = "") => {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"), u = document.createElementNS("http://www.w3.org/2000/svg", "use");
  u.setAttribute("href", "#" + name); s.append(u); if (cls) s.setAttribute("class", cls); return s;
};
const post = (path, data = {}) => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }).then(r => r.json());
const still = matchMedia("(prefers-reduced-motion: reduce)");

// ---- 弹簧：把真实的弹簧曲线采样成 CSS 缓动，位移动画交给合成线程，主线程忙时也不掉帧 ----
function spring(bounce, ms) {
  const z = 1 - bounce, w = 2 * Math.PI / (ms / 1000) , wd = w * Math.sqrt(1 - z * z), n = 48;
  let end = ms / 1000; while (Math.exp(-z * w * end) > .002) end += .02;
  const at = t => 1 - Math.exp(-z * w * t) * (Math.cos(wd * t) + z * w / wd * Math.sin(wd * t));
  return { duration: end * 1000, easing: `linear(${Array.from({ length: n + 1 }, (_, i) => i === n ? 1 : at(end * i / n).toFixed(4)).join()})` };
}
const SOFT = spring(.12, 420), LIVELY = spring(.3, 460), QUICK = spring(.08, 300);
document.documentElement.style.setProperty("--spring", LIVELY.easing);
const move = (x, frames, how = SOFT, more = {}) => x.animate(frames, { ...how, ...(still.matches ? { duration: 1 } : {}), fill: "backwards", ...more });

// 列表里别的卡片平滑让位：先记旧位置，改完再从旧位置滑过来
function reflow(items, change) {
  const seen = [...items].slice(0, 14), old = new Map(seen.map(x => [x, x.offsetTop]));
  change();
  for (const [x, y] of old) if (x.isConnected && x.offsetTop !== y) move(x, [{ transform: `translateY(${y - x.offsetTop}px)` }, { transform: "none" }]);
}

// ---- 筛子：一根有弹性的弦。信号落下来，弦自己决定放不放过去 ----
const flow = (() => {
  const c = $("#flow"), g = c.getContext("2d"), N = 72, T = 30000, y = new Float32Array(N + 1), v = new Float32Array(N + 1), f = new Float32Array(N + 1);
  const dots = new Map(), from = { notifications: $("#src-notifications"), phone: $("#src-phone"), microphone: $("#src-microphone"), system: $("#src-system") };
  let W = 0, L = 0, R = 0, base = 0, ink = "", soft = "", hot = "", running = false, last = 0, start = {}, home = {}, floor = 0, frames = [];

  function measure() {
    const d = devicePixelRatio || 1, box = c.getBoundingClientRect();
    W = box.width; c.width = W * d; c.height = box.height * d; g.setTransform(d, 0, 0, d, 0, 0);
    const half = Math.min(W / 2 - 34, 190); L = W / 2 - half; R = W / 2 + half;
    for (const k in from) { const b = from[k].getBoundingClientRect(); start[k] = { x: b.x + b.width / 2, y: b.y + b.height / 2 }; }
    const n = $("nav").getBoundingClientRect(), t = $("#tab-digest").getBoundingClientRect();
    base = start.system.y + (n.y - start.system.y) * .62; home = { x: t.x + t.width / 2, y: t.y + t.height / 2 }; floor = $("main").getBoundingClientRect().y + 34;
    paint(); wake();
  }
  function paint() {
    const probe = x => { const p = el("i"); p.style.color = `var(${x})`; document.body.append(p); const s = getComputedStyle(p).color; p.remove(); return s; };
    ink = probe("--ink"); soft = probe("--soft"); hot = probe("--hot");
  }
  const spot = x => (x - L) / (R - L) * N;
  const height = x => { const s = Math.max(0, Math.min(N, spot(x))), i = Math.min(N - 1, s | 0); return base + y[i] + (y[i + 1] - y[i]) * (s - i); };
  function push(where, x, amount) { const s = spot(x); for (let i = Math.max(1, s - 5 | 0); i < Math.min(N, s + 6); i++) where[i] += amount * Math.exp(-((i - s) ** 2) / 5); }
  const press = (x, px) => { const s = Math.max(.08, Math.min(.92, spot(x) / N)); push(f, x, px * T / (N * s * (1 - s)) / 3.96); };  // 压下 px 像素要多大的力

  function drop(id, family) {
    const s = start[family]; if (!s) return;
    if (document.hidden || still.matches) return;
    move(from[family], [{ transform: "scale(1)" }, { transform: "scale(1.07)" }, { transform: "scale(1)" }], { duration: 320, easing: "ease-out" });
    if (dots.size > 70) return;
    const x = Math.max(L + 26, Math.min(R - 26, W / 2 + (s.x - W / 2) * .8 + (Math.random() - .5) * 70));
    dots.set(id, { id, x: s.x, y: s.y + 18, vx: (x - s.x) / .5, vy: 40, r: 4.5, state: "fall", t: 0, a: 1, fate: null });
    wake();
  }
  // 结论来了。没有圆点可以变（窗口在后台、刚打开）就直接显示
  function decide(id, action, land, to) {
    const d = dots.get(id);
    if (!d || document.hidden) { dots.delete(id); land(null); return; }
    let landed = false; d.fate = action; d.to = to; d.land = x => { if (!landed) { landed = true; land(x); } }; wake();
    if (["notify", "merge", "digest"].includes(action)) setTimeout(() => d.land(null), 1600);  // 动画万一卡住，内容也得出来
  }
  function settle(d, dt) {
    d.t += dt;
    if (d.state === "fall") {
      d.vy += 1000 * dt; d.x += d.vx * dt; d.y += d.vy * dt;
      if (d.y >= height(d.x) - d.r) { push(v, d.x, 150); d.state = "rest"; d.t = 0; d.y = height(d.x) - d.r; }
    } else if (d.state === "rest") {
      d.x += d.vx * dt; d.vx *= Math.exp(-7 * dt);
      for (const o of dots.values()) if (o !== d && o.state === "rest" && Math.abs(o.x - d.x) < 13) d.vx += (d.x >= o.x ? 1 : -1) * 220 * dt;  // 等着的排开，不叠在一起
      if (d.x < L + 20 || d.x > R - 20) { d.x = Math.max(L + 20, Math.min(R - 20, d.x)); d.vx = 0; }
      d.a = d.t < .5 ? 1 : .68 + .32 * Math.cos((d.t - .5) * 3.4);  // 等大模型的时候轻轻呼吸
      press(d.x, 4); d.y = height(d.x) - d.r;
      if (d.fate && d.t > .07) { d.t = 0; d.a = 1; d.state = d.fate === "notify" ? "sink" : d.fate === "digest" || d.fate === "merge" ? "pass" : "melt"; if (d.state === "pass") d.from = { x: d.x, y: d.y }; }
    } else if (d.state === "melt") {                              // 不要紧：化在弦上
      d.a = Math.max(0, 1 - d.t / .3); d.y = height(d.x) - d.r * d.a; if (!d.a) finish(d);
    } else if (d.state === "pass") {                              // 正事：穿过去，落进“汇总”
      const p = Math.min(1, d.t / .55), tab = d.to || home, e = p < .5 ? 4 * p ** 3 : 1 - (2 - 2 * p) ** 3 / 2;
      d.x = d.from.x + (tab.x - d.from.x) * e; d.y = d.from.y + (tab.y - d.from.y) * p ** 1.7; d.a = 1 - Math.max(0, p - .8) * 5; if (p === 1) finish(d);
    } else if (d.state === "sink") {                              // 急事：把弦压到底，变红，冲过去
      const p = Math.min(1, d.t / .36); d.heat = p; d.r = 4.5 + 6.5 * p; press(d.x, 8 + 96 * p * p); d.y = height(d.x) - d.r;
      if (p === 1) { d.state = "burst"; d.vy = 460; push(v, d.x, -700); }
    } else {
      d.vy += 1500 * dt; d.y += d.vy * dt; d.x += (W / 2 - d.x) * 5 * dt; if (d.y >= floor) finish(d);
    }
  }
  function finish(d) { dots.delete(d.id); d.land?.(d.state === "burst" ? d : null); }

  function frame(now) {
    const gap = Math.min(50, now - last); last = now; frames.push(gap); if (frames.length > 1200) frames.shift();
    const steps = Math.max(1, Math.round(gap / 1000 * 480)), dt = gap / 1000 / steps;
    let energy = 0;
    for (let k = 0; k < steps; k++) {
      f.fill(0); for (const d of dots.values()) settle(d, dt);
      for (let i = 1; i < N; i++) v[i] += (T * (y[i - 1] + y[i + 1] - 2 * y[i]) - 90 * y[i] - 7 * v[i] + f[i]) * dt;
      for (let i = 1; i < N; i++) y[i] += v[i] * dt;
    }
    for (let i = 1; i < N; i++) energy += Math.abs(y[i]) + Math.abs(v[i]) * .02;
    draw();
    if (dots.size || energy > .6) requestAnimationFrame(frame); else { y.fill(0); v.fill(0); draw(); running = false; }
  }
  function draw() {
    g.clearRect(0, 0, W, 400); g.lineCap = "round"; g.lineJoin = "round";
    g.beginPath(); for (let i = 0; i <= N; i++) g.lineTo(L + (R - L) * i / N, base + y[i]);
    g.strokeStyle = ink; g.globalAlpha = .85; g.lineWidth = 2.4; g.stroke();
    for (const d of dots.values()) {
      if (d.a <= 0) continue;
      g.globalAlpha = d.a * (d.state === "fall" ? Math.min(1, Math.max(0, (d.y - start.system.y - 26) / 14)) : 1);
      const stretch = d.state === "burst" || d.state === "fall" ? Math.min(.35, Math.abs(d.vy) / 2600) : 0;
      g.fillStyle = d.fate === "notify" && d.heat ? hot : soft; g.beginPath(); g.ellipse(d.x, d.y, d.r * (1 - stretch * .5) * (d.state === "melt" ? 2 - d.a : 1), d.r * (1 + stretch) * (d.state === "melt" ? d.a : 1), 0, 0, 7); g.fill();
    }
    g.globalAlpha = 1;
  }
  function wake() { if (!running && W) { running = true; last = performance.now(); requestAnimationFrame(frame); } }
  addEventListener("resize", measure);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { paint(); wake(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) for (const d of [...dots.values()]) if (d.fate) { dots.delete(d.id); d.land(null); } last = performance.now(); });
  return { measure, drop, decide, clear: () => dots.clear(), frames: () => frames };
})();

// ---- 提醒和汇总 ----
const GLYPH = { im: "chat", mail: "mail", calendar: "day", voice: "mic", system: "screen", screen: "screen", phone: "bell" };
const lists = { alerts: $("#alerts ul"), digest: $("#digest ul") };
const clock = ts => { const s = Date.now() / 1000 - ts; return s < 60 ? "刚刚" : s < 3600 ? `${s / 60 | 0} 分钟前` : new Date(ts * 1000).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", hour12: false }); };

function row(name, it) {
  const li = el("li"), mark = el("div", "mark"), body = el("div"), who = el("div", "who"), time = el("time", "", clock(it.ts)), ok = el("button", "done");
  mark.append(icon(GLYPH[it.source] || "bell")); time.dataset.ts = it.ts;
  who.append(el("span", "", it.where && it.source === "im" ? `${it.who} · ${it.where}` : it.who), time);
  body.append(who, el("div", "what", it.text)); ok.append(icon("check")); ok.ariaLabel = "看完了";
  const learn = el("button", "learn"), up = name === "digest"; learn.append(icon(up ? "bell" : "mute")); learn.ariaLabel = learn.title = up ? "以后这类要提醒" : "以后这类不用提醒";
  learn.onclick = async () => {
    const r = await post("/taste", { id: it.id, alert: up }); if (!r || r.error) { note(el("p", "", r?.error || "没记住，再试一次")); return; }
    leave(name, li, up ? 1 : -1); learned(r.who, up);
  };
  li.append(mark, body, learn, ok); li.dataset.id = it.id;
  li.addEventListener("click", e => { if (document.body.classList.contains("veiled") && !e.target.closest("button")) li.classList.toggle("peek"); });
  for (const x of it.more || []) also(li, x);
  ok.onclick = () => leave(name, li, 1); swipe(name, li);
  return li;
}
function learned(who, up) {
  const box = el("div", "rule"), b = el("button", "pill"); b.append(icon("undo"), "撤销"); b.onclick = () => { post("/taste/undo"); hush(); };
  box.append(icon(up ? "bell" : "mute"), el("strong", "", who), el("small", "", up ? "这类以后提醒" : "这类以后不提醒"), b); note(box);
}
// 别处也在说同一件事：卡片上叠一个来源图标，点开看原话
function also(li, it) {
  let from = $(".from", li), rest = $(".rest > div", li);
  if (!from) {
    from = el("button", "from"); from.ariaExpanded = "false"; $(".who", li).append(from);
    const fold = el("div", "rest"); fold.append(rest = el("div")); $(".what", li).after(fold);
    from.onclick = () => { from.ariaExpanded = String(li.classList.toggle("open")); };
  }
  const pic = GLYPH[it.source] || "bell";
  if (![...from.children].some(x => x.dataset.pic === pic)) { const i = icon(pic); i.dataset.pic = pic; from.append(i); }
  const p = el("p"); p.append(el("span", "", it.who), it.text); rest.append(p); from.ariaLabel = `另外 ${rest.children.length} 处也在说`;
}
function count() {
  for (const n in lists) {
    const k = lists[n].children.length, b = $(`#tab-${n} b`);
    if (b.textContent !== (k ? String(k) : "")) { b.textContent = k || ""; if (k) move(b, [{ transform: "translateY(-7px)", opacity: 0 }, { transform: "none", opacity: 1 }], LIVELY); }
    const s = $("#" + n), was = s.classList.contains("empty"); s.classList.toggle("empty", !k);
    if (!k && !was && n === "alerts") move($(".calm svg", s), [{ transform: "scale(.4)" }, { transform: "none" }], LIVELY);
  }
  $("#sweep").classList.toggle("on", tab === "digest" && lists.digest.children.length > 1);
}
function add(name, it, dot) {
  const ul = lists[name], li = row(name, it), max = name === "alerts" ? 50 : 200;
  reflow(ul.children, () => { ul.prepend(li); while (ul.children.length > max) ul.lastChild.remove(); });
  if (name === "alerts" && tab === "alerts") {
    const b = li.getBoundingClientRect(); li.style.transformOrigin = dot ? `${dot.x - b.x}px 0` : "50% 0";
    move(li, [{ transform: "scale(.12, .2)", opacity: 0 }, { opacity: 1, offset: .12 }, { transform: "none", opacity: 1 }], LIVELY);
    move($(".mark", li), [{ transform: "scale(.3)" }, { transform: "none" }], LIVELY, { delay: 90 });
  } else move(li, [{ opacity: 0, transform: "translateY(-10px)" }, { opacity: 1, transform: "none" }]);
  count();
}
function leave(name, li, side, from = 0) {
  if (li.dataset.gone) return; li.dataset.gone = 1; li.inert = true;
  post("/done", { list: name, ids: [li.dataset.id] });
  const go = li.animate([{ transform: `translateX(${from}px)`, opacity: 1 - Math.abs(from) / 400 }, { transform: `translateX(${side * (innerWidth * .9)}px)`, opacity: 0 }], { duration: still.matches ? 1 : 260, easing: "cubic-bezier(.3,.1,.6,1)", fill: "forwards" });
  go.onfinish = () => { reflow(lists[name].children, () => li.remove()); count(); };
}
function swipe(name, li) {
  let x0 = null, dx = 0, at = 0, speed = 0;
  li.onpointerdown = e => { if (e.button || e.target.closest("button, .what") && e.pointerType === "mouse" && e.target.closest("button")) return; x0 = e.clientX; dx = speed = 0; at = e.timeStamp; };
  li.onpointermove = e => {
    if (x0 === null) return; const now = e.clientX - x0;
    if (Math.abs(now) > 8 && !li.hasPointerCapture(e.pointerId)) { li.setPointerCapture(e.pointerId); getSelection().removeAllRanges(); }
    if (!li.hasPointerCapture(e.pointerId)) return;
    speed = .6 * speed + .4 * (now - dx) / Math.max(1, e.timeStamp - at); at = e.timeStamp; dx = now;
    li.style.transform = `translateX(${dx}px)`; li.style.opacity = 1 - Math.abs(dx) / 400;
  };
  li.onpointerup = li.onpointercancel = () => {
    if (x0 === null) return; x0 = null; li.style.transform = li.style.opacity = "";
    if (!dx) return;
    if (Math.abs(dx) > 130 || Math.abs(speed) > .6 && dx * speed > 0) leave(name, li, Math.sign(dx), dx);
    else move(li, [{ transform: `translateX(${dx}px)` }, { transform: "none" }], LIVELY);
    dx = 0;
  };
}
$("#sweep").onclick = () => {
  const all = [...lists.digest.children]; post("/done", { list: "digest", ids: all.map(x => x.dataset.id) });
  all.forEach((x, i) => { x.inert = true; const a = x.animate([{ transform: "none", opacity: 1 }, { transform: "translateX(60px)", opacity: 0 }], { duration: still.matches ? 1 : 240, delay: Math.min(i, 12) * 28, easing: "ease-in", fill: "forwards" }); a.onfinish = () => { x.remove(); count(); }; });
};
setInterval(() => { for (const t of document.querySelectorAll("time")) t.textContent = clock(t.dataset.ts); }, 20000);

// ---- 切换：两页一左一右，跟着滑块走 ----
let tab = "alerts";
function show(name, quiet) {
  if (tab === name && !quiet) { $("#" + name).scrollTo({ top: 0, behavior: "smooth" }); return; }
  const right = name === "digest", w = innerWidth, other = right ? "alerts" : "digest", t = $("#thumb"), was = getComputedStyle(t).transform;
  tab = name;
  for (const n of ["alerts", "digest"]) { $("#tab-" + n).ariaSelected = n === name; $("#" + n).inert = n !== name; }
  t.style.transform = right ? "translateX(100%)" : "none"; $("#" + name).style.transform = "none"; $("#" + other).style.transform = `translateX(${right ? -w : w}px)`;
  $("#" + other).style.visibility = "hidden"; $("#" + name).style.visibility = "";
  if (!quiet) {
    move(t, [{ transform: was }, { transform: t.style.transform }]);
    move($("#" + name), [{ transform: `translateX(${right ? w : -w}px)` }, { transform: "none" }]);
    move($("#" + other), [{ transform: "none", visibility: "visible" }, { transform: `translateX(${right ? -w : w}px)`, visibility: "visible" }]);
  }
  count();
}
$("#tab-alerts").onclick = () => show("alerts"); $("#tab-digest").onclick = () => show("digest");
$("nav").onkeydown = e => { if (/Arrow(Left|Right)/.test(e.key)) { const n = e.key === "ArrowRight" ? "digest" : "alerts"; show(n); $("#tab-" + n).focus(); } };

// ---- 信号源 ----
let sources = {};
function source(name, s) {
  sources[name] = s; const b = $("#src-" + name); b.dataset.state = s.state; b.ariaPressed = s.state === "on";
  if (s.state !== "on") $(".ring", b).style.transform = "scale(0)";
}
for (const b of document.querySelectorAll("header button")) b.onclick = () => {
  const name = b.id.slice(4), s = sources[name];
  if (name === "phone" && pairing && !$(".pair")) { pairCard(); return; }  // 配对码收起来了，再点一下拿回来
  if (!s || s.state === "starting" && !(name === "phone" && pairing)) return;
  move(b, [{ transform: "scale(.88)" }, { transform: "none" }], LIVELY);
  if (s.state === "error" && b.dataset.told !== s.note) { b.dataset.told = s.note; note(el("p", "", s.note), 12000); return; }  // 先说哪里坏了，再点一次重试
  b.dataset.told = ""; post("/source", { name, on: s.state !== "on" && s.state !== "starting" });
};

// ---- 配对手机：照着这两行填 ----
let pairing = null;
function pairCard() {
  const box = el("div", "pair"), left = el("div", "left"), bar = el("i"), ms = Math.max(0, pairing.until * 1000 - Date.now());
  left.append(bar); box.append(icon("phone"), el("small", "", "电脑地址"), el("strong", "", pairing.at[0] || "没连上局域网"), el("small", "", "配对码"), el("strong", "code", pairing.code), left);
  note(box, 0); bar.animate([{ transform: `scaleX(${ms / 300000})` }, { transform: "scaleX(0)" }], { duration: ms, fill: "forwards" });
}

// ---- 规则 ----
const FACE = { notify: ["bell", "hot"], only: ["bell", "hot"], mute: ["mute", ""], digest: ["tray", ""], record: ["mute", ""], ignore: ["close", ""] };
const say = r => r.kind === "only" ? `只有${r.label}` : r.label;
let rules = [], opened = "";
function setRules(next) {
  const box = $("#rules"), old = new Map([...box.children].map(x => [x.dataset.id, x])), places = new Map([...old].map(([k, x]) => [k, x.offsetLeft]));
  rules = next;
  for (const [id, x] of old) if (!next.some(r => r.id === id)) x.remove();
  next.forEach((r, i) => {
    let x = old.get(r.id); const fresh = !x;
    if (fresh) {
      x = el("button", "chip"); x.dataset.id = r.id; const [pic, cls] = FACE[r.kind]; x.append(icon(pic, cls), el("span", "", say(r))); if (r.when) x.append(el("small", "", r.when));
      x.onclick = () => { if (opened === r.id) hush(); else { note(face(r, "forget"), 0); opened = r.id; } };
    }
    if (box.children[i] !== x) box.insertBefore(x, box.children[i] || null);
    if (fresh) move(x, [{ transform: "translateY(26px) scale(.7)", opacity: 0 }, { transform: "none", opacity: 1 }], LIVELY, { delay: 60 });
  });
  for (const [id, left] of places) { const x = old.get(id); if (x.isConnected && x.offsetLeft !== left) move(x, [{ transform: `translateX(${left - x.offsetLeft}px)` }, { transform: "none" }]); }
}
setInterval(() => { const now = Date.now() / 1000, left = rules.filter(r => !r.until || r.until > now); if (left.length !== rules.length) setRules(left); }, 5000);

function face(r, act) {
  const box = el("div", "rule"), [pic, cls] = FACE[r.kind], b = el("button", "pill");
  box.append(icon(pic, cls), el("strong", "", say(r))); const sub = [r.when, r.urgent_ok ? "急事除外" : ""].filter(Boolean).join(" · "); if (sub) box.append(el("small", "", sub));
  b.append(icon(act === "undo" ? "undo" : "close"), act === "undo" ? "撤销" : "删除");
  b.onclick = () => { post("/" + act, { id: r.id }); hush(); }; box.append(b); return box;
}

// ---- 大模型回话里的 Markdown：只认最常见的几样，一律当文字放进去，不解析网页代码，也不给链接 ----
function prose(text) {
  const box = el("div", "prose"); let list = null, code = null;
  const inline = (at, s) => {
    for (const part of s.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
      if (/^\*\*[^*]+\*\*$/.test(part)) at.append(el("strong", "", part.slice(2, -2))); else if (/^`[^`]+`$/.test(part)) at.append(el("code", "", part.slice(1, -1))); else if (part) at.append(part);
    }
    return at;
  };
  for (const line of text.split("\n")) {
    if (/^\s*```/.test(line)) { code = code ? null : box.appendChild(el("pre")); list = null; continue; }
    if (code) { code.append(line + "\n"); continue; }
    const item = line.match(/^\s*(?:([-*•])|(\d+)[.、)])\s+(.*)/), head = line.match(/^#{1,6}\s+(.*)/);
    if (item) {
      const kind = item[1] ? "UL" : "OL"; if (list?.tagName !== kind) { list = box.appendChild(el(kind)); if (item[2]) list.start = +item[2]; }
      list.append(inline(el("li"), item[3])); continue;
    }
    if (!line.trim()) continue;  // 有编号的列表中间常空一行，别拆成两个
    list = null; box.append(inline(el("p", head ? "head" : ""), head ? head[1] : line));
  }
  return box;
}

// ---- 回话 ----
let timer = 0;
function hush() {
  clearTimeout(timer); opened = ""; const n = $(".note"); if (!n || n.dataset.gone) return; n.dataset.gone = 1; n.inert = true;
  n.animate([{ transform: "none", opacity: 1 }, { transform: "translateY(14px) scale(.96)", opacity: 0 }], { duration: still.matches ? 1 : 190, easing: "ease-in", fill: "forwards" }).onfinish = () => n.remove();
}
function note(content, ms = 9000) {
  clearTimeout(timer); opened = ""; const n = el("div", "note"); n.append(...[content].flat()); $("#reply").replaceChildren(n);
  move(n, [{ transform: "translateY(30px) scale(.9)", opacity: 0 }, { opacity: 1, offset: .2 }, { transform: "none", opacity: 1 }], LIVELY);
  if (ms) linger(ms);
}
function linger(ms) {
  const n = $(".note"), go = () => { clearTimeout(timer); timer = setTimeout(hush, ms); }; if (!n) return;
  if (!n.matches(":hover")) go(); n.onpointerenter = () => clearTimeout(timer); n.onpointerleave = go;
}
$("main").addEventListener("pointerdown", () => hush());

function effect(a) {  // 改完以后，最近的提醒会少哪些、多哪些
  const box = el("div", "effect");
  for (const k of ["less", "more"]) if (a[k]?.count) {
    const line = el("div", k), last = a[k].last.at(-1); line.append(el("em", "", `${k === "less" ? "少" : "多"} ${a[k].count} 条`), el("span", "", `${last.who}：${last.text}`)); box.append(line);
  }
  if (a.unseen?.length) box.append(el("div", "", `还没见过“${a.unseen.join("”“")}”`));
  return box.children.length ? [box] : [];
}

const form = $("#ask"), words = $("#words"), hint = $(".hint"), TRY = ["只有妈妈找我才提醒", "球友群今晚别吵我", "快递晚点一起看", "撤销"];
let model = "loading", turn = 0;
function hints() {
  const text = model === "ready" ? TRY[turn++ % TRY.length] : model === "loading" ? "正在准备…" : "大模型未连接";
  if (hint.textContent === text) return; hint.textContent = text; move(hint, [{ transform: "translateY(12px)", opacity: 0 }, { transform: "none", opacity: 1 }]);
}
setInterval(() => { if (!words.value && !document.hidden) hints(); }, 5000);
const typed = () => form.classList.toggle("typed", !!words.value); words.oninput = typed;
let live = null;  // 正在边答边显示的那句
form.onsubmit = async e => {
  e.preventDefault(); const text = words.value.trim(); if (!text || form.classList.contains("busy")) return;
  form.classList.add("busy"); hush();
  const me = live = { turn: crypto.randomUUID(), line: null };
  let a; try { a = await post("/say", { text, turn: me.turn }); } catch { a = { kind: "error", text: "没有送到，再试一次" }; }
  form.classList.remove("busy"); live = null;
  if (a.kind === "error" || a.kind === "unclear") { note(el("p", "", a.text)); words.select(); return; }  // 原话留着，方便改
  words.value = ""; typed();
  const r = rules.find(r => r.id === a.new);
  if (me.line) { if (me.line.isConnected) { me.line.replaceChildren(...prose(a.text).childNodes); linger(20000); } }  // 看到一半关掉的，不再弹出来
  else if (r) note([face(r, "undo"), ...effect(a)], 12000);
  else if (a.kind === "chat") note(prose(a.text), 20000);
  else if (a.kind === "list" && !rules.length) note(el("p", "", a.text), 20000);
  else for (const [i, x] of [...$("#rules").children].entries()) move(x, [{ transform: "none" }, { transform: "translateY(-7px)" }, { transform: "none" }], { duration: 420, easing: "ease-in-out" }, { delay: i * 60 });
};
addEventListener("keydown", e => { if (e.key === "Escape") hush(); });

// ---- 标注：看不到程序当时怎么判断的，免得顺着它选 ----
const review = (() => {
  const box = $("#review"), deck = $(".deck", box), rest = $("#review-rest"), WANT = [["notify", "bell", "马上提醒"], ["digest", "tray", "晚点看"], ["none", "close", "不用告诉"]];
  const LOST = [["im", "chat", "聊天"], ["mail", "mail", "邮件"], ["phone", "bell", "应用通知"], ["calendar", "day", "日历"]];
  let items = [], done = 0, page = [], picks = new Map(), at = 0, stage = "", never = {}, turning = false;
  const cards = () => [...deck.querySelectorAll(".ask")];

  function legend() { const x = el("div", "legend"); WANT.forEach(([, pic, name], i) => { const s = el("span"); s.append(el("kbd", "", i + 1), icon(pic), name); x.append(s); }); return x; }
  function card(it) {
    const x = el("div", "ask"), body = el("div"), who = el("div", "who"), pick = el("div", "pick"); x.dataset.id = it.id;
    who.append(el("span", "", it.where && it.source === "im" ? `${it.who} · ${it.where}` : it.who), el("time", "", clock(it.ts))); $("time", who).dataset.ts = it.ts;
    body.append(who, el("div", "what", it.text)); pick.setAttribute("role", "radiogroup");
    for (const [want, pic, name] of WANT) {
      const b = el("button"); b.append(icon(pic)); b.dataset.want = want; b.ariaLabel = name; b.title = name; b.setAttribute("role", "radio"); b.ariaChecked = "false";
      b.onclick = () => { at = page.indexOf(it); choose(want); }; pick.append(b);
    }
    x.append(body, pick); return x;
  }
  function focus(i) { at = i; cards().forEach((x, k) => x.classList.toggle("at", k === i)); cards()[i]?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
  function choose(want) {
    if (stage !== "ask" || turning || !page[at]) return;
    picks.set(page[at].id, want); const x = cards()[at];
    for (const b of x.querySelectorAll(".pick button")) b.ariaChecked = String(b.dataset.want === want);
    move($(`[data-want=${want}]`, x), [{ transform: "scale(.8)" }, { transform: "none" }], LIVELY);
    const next = page.findIndex(p => !picks.has(p.id)); focus(next < 0 ? at : next); button();
  }
  function button() { rest.textContent = stage !== "ask" ? stage === "lost" ? "没有了" : "完成" : page.every(p => picks.has(p.id)) ? "下一页" : picks.size ? "其余不用告诉" : "都不用告诉"; if (stage === "lost" && Object.keys(never).length) rest.textContent = "好了"; }
  function progress() { $(".track i", box).style.transform = `scaleX(${items.length ? done / items.length : 1})`; $(".top b", box).textContent = done < items.length ? items.length - done : ""; }
  function swap(...next) {
    deck.replaceChildren(...next); deck.scrollTop = 0;
    [...deck.children].forEach((x, i) => move(x, [{ transform: "translateX(46px)", opacity: 0 }, { transform: "none", opacity: 1 }], SOFT, { delay: i * 26 }));
  }
  function turn() {
    page = items.slice(done, done + 6); picks = new Map(); progress();
    if (!page.length) { lost(); return; }
    stage = "ask"; swap(legend(), ...page.map(card)); focus(0); button();
  }
  function lost() {  // 只记来源和条数，没有能打字的地方
    stage = "lost"; never = {}; const x = el("div", "lost"), g = el("div"); x.append(el("h2", "", "有没有该提醒、却没出现过的？"), g);
    for (const [name, pic, title] of LOST) {
      const b = el("button"), n = el("b"); b.append(icon(pic), n); b.ariaLabel = title; b.title = title; g.append(b);
      b.onclick = () => { never[name] = (never[name] || 0) + 1; n.textContent = never[name]; move(n, [{ transform: "scale(.5)" }, { transform: "none" }], LIVELY); button(); };
      b.oncontextmenu = e => { e.preventDefault(); if (never[name] > 1) never[name]--; else delete never[name]; n.textContent = never[name] || ""; button(); };
    }
    swap(x); button();
  }
  async function result() {
    const r = await post("/review/finish", { never }); stage = "score";
    const x = el("div", "score"), g = el("div"); x.append(el("h2", "", "这次的提醒"), g);
    for (const [n, name, hot] of [[r.right, "提醒对了"], [r.wrong, "多打扰"], [r.missed, "漏掉", r.missed]]) { const c = el("div"); c.append(el("strong", hot ? "hot" : "", String(n)), el("small", "", name)); g.append(c); }
    swap(x); button();
  }
  async function next() {
    if (turning) return; turning = true;
    try {
      if (stage === "ask") {
        const wants = Object.fromEntries(page.map(p => [p.id, picks.get(p.id) || "none"]));
        await post("/review/answer", { wants }); done += page.length; turn();
      } else if (stage === "lost") await result(); else close();
    } catch { note(el("p", "", "没有存上，再点一次")); } finally { turning = false; }
  }
  async function open() {
    const got = await post("/review"); if (got.error) { note(el("p", "", got.error)); return; }
    hush(); items = got.items; done = 0; box.inert = false; box.classList.add("on"); for (const x of document.querySelectorAll("header, .bar, main, footer")) x.inert = true;
    turn(); rest.focus({ preventScroll: true });
  }
  function close() { stage = ""; box.inert = true; box.classList.remove("on"); for (const x of document.querySelectorAll("header, .bar, main, footer")) x.inert = false; items = []; page = []; setTimeout(() => { if (!stage) deck.replaceChildren(); }, 250); }
  rest.onclick = next; $("#review-close").onclick = close; $("#review-open").onclick = open;
  addEventListener("keydown", e => {
    if (!stage || e.ctrlKey || e.altKey || e.metaKey || e.repeat) return;
    if (e.key === "Escape") close();
    else if (/^[123]$/.test(e.key)) choose(WANT[e.key - 1][0]);
    else if (/^Arrow(Up|Down)$/.test(e.key) && stage === "ask") { e.preventDefault(); focus(Math.max(0, Math.min(page.length - 1, at + (e.key === "ArrowDown" ? 1 : -1)))); }
    else if (e.key === "Enter" && document.activeElement?.tagName !== "BUTTON") next();
  });
  return { ready: () => $("#review-open").classList.add("on") };
})();

// ---- 提示音：两个柔和的音，不用音频文件 ----
let audio;
function chime() {
  try {
    audio ??= new AudioContext(); const t = audio.currentTime + .02;
    for (const [k, hz] of [[0, 784], [.13, 1175]]) { const o = audio.createOscillator(), v = audio.createGain(); o.frequency.value = hz; o.connect(v).connect(audio.destination); v.gain.setValueAtTime(0, t + k); v.gain.linearRampToValueAtTime(.09, t + k + .012); v.gain.exponentialRampToValueAtTime(.0001, t + k + .7); o.start(t + k); o.stop(t + k + .75); }
  } catch { /* 没有声音设备也不影响提醒 */ }
}

// ---- 接收 ----
const on = {
  hello(m) {
    flow.clear(); for (const n in lists) lists[n].replaceChildren(...m[n].map(x => row(n, x)));
    for (const n in m.sources) source(n, m.sources[n]);
    if (m.review) review.ready(); setRules(m.rules); on.model({ state: m.model }); count(); on.pair({ card: m.pair }); on.busy({ what: m.busy });
  },
  busy(m) {  // 正在演示或全屏：照常弹出，但盖住内容，点一下才看得到
    document.body.classList.toggle("veiled", !!m.what); if (!m.what) for (const x of document.querySelectorAll(".peek")) x.classList.remove("peek");
  },
  in(m) { flow.drop(m.id, m.family); },
  out(m) {
    const name = m.action === "notify" ? "alerts" : m.action === "digest" ? "digest" : "";
    if (m.action === "merge") {
      const find = () => [...lists.alerts.children].find(x => x.dataset.id === m.into), li = find(), box = li && tab === "alerts" ? $(".mark", li).getBoundingClientRect() : null;
      const put = tries => {
        const li = find();
        if (!li) return tries ? setTimeout(put, 150, tries - 1) : add("digest", m.item, null);  // 那张卡片还没落下来；一直没有就是刚被划掉了
        also(li, m.item);
        move($(".mark", li), [{ transform: "scale(1)" }, { transform: "scale(1.16)", offset: .3 }, { transform: "none" }], LIVELY);
        move($(".from", li).lastChild, [{ transform: "scale(0)" }, { transform: "none" }], LIVELY);
      };
      flow.decide(m.id, "merge", () => put(20), box && box.y < innerHeight - 190 ? { x: box.x + box.width / 2, y: box.y + box.height / 2 } : null);
      return;
    }
    review.ready(); if (name === "alerts" && !document.body.classList.contains("veiled")) chime();
    flow.decide(m.id, m.action, dot => { if (name) add(name, m.item, dot); });
  },
  source(m) { source(m.name, m); if (m.name === "phone" && m.state === "off" && $(".phones")) hush(); },
  pair(m) { pairing = m.card; if (pairing) pairCard(); else if ($(".pair")) hush(); },
  paired(m) {
    const box = el("div", "pair"), ok = icon("check"); box.append(ok, el("strong", "", m.name)); note(box, 4000);
    move(ok, [{ transform: "scale(.3)" }, { transform: "none" }], LIVELY, { delay: 90 });
  },
  phone(m) {  // 换了网络时手机上要改地址，所以每次打开都露一下
    const box = el("div", "rule phones"), b = el("button", "pill"); b.append(icon("plus"), "手机"); b.onclick = () => post("/pair");
    box.append(icon("phone"), el("strong", "", m.names.join("、")), el("small", "", m.at[0] || "没连上局域网"), b); note(box, 8000);
  },
  model(m) { model = m.state; words.disabled = model === "loading" || model === "none"; turn = 0; if (!words.value) hints(); },
  rules(m) { setRules(m.rules); },
  level(m) { const r = $("#src-microphone .ring"); r.style.transition = "transform .12s linear"; r.style.transform = `scale(${Math.min(1, .25 + Math.sqrt(m.value))})`; },
  say(m) {
    if (live?.turn !== m.turn) return;
    if (!live.line) { note(live.line = prose(m.text), 0); return; }
    const n = live.line.parentNode, was = n.offsetHeight; live.line.replaceChildren(...prose(m.text).childNodes);
    const more = n.offsetHeight - was; if (more) move(n, [{ transform: `translateY(${more}px)` }, { transform: "none" }], QUICK, { composite: "add" });  // 多出一行时平滑长高
  },
  trouble(m) { note(el("p", "", m.text), 15000); },
};
show("alerts", true); flow.measure(); document.fonts.ready.then(flow.measure);
const stream = new EventSource("/events");
stream.onmessage = e => { const m = JSON.parse(e.data); on[m.type]?.(m); };
stream.onerror = () => { for (const n in sources) source(n, { state: "starting" }); };
