const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const SAMPLE = {
  aman: [["diet", "Vegetarian"], ["budget", "Can spend up to 900 per person"], ["activity", "Likes bowling and arcade games"]],
  riya: [["activity", "Loves board games and puzzles"], ["other", "Prefers places near Sector 29"]],
  kabir: [["activity", "Gets bored at plain dinners"], ["activity", "Into escape rooms"]],
  neha: [["budget", "Can spend up to 1000 per person"], ["other", "Likes quiet places"]],
};
const TYPES = {
  diet: { category: "food", key: "diet" },
  budget: { category: "budget", key: "max_budget" },
  activity: { category: "activity", key: null },
  other: { category: "other", key: null },
};

let group = load();
const cache = {};

function load() {
  try { return JSON.parse(localStorage.getItem("huddle.group") || "[]"); } catch { return []; }
}
function save() {
  try { localStorage.setItem("huddle.group", JSON.stringify(group)); } catch {}
}
function hue(name) {
  let h = 0;
  for (const c of name) h = (h * 31 + c.charCodeAt(0)) % 360;
  return h;
}
const color = (name) => `hsl(${hue(name)} 85% 68%)`;

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "content-type": "application/json" }, ...opts });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.status === 204 ? null : res.json();
}

async function refreshFriends() {
  for (const name of group) cache[name] = await api(`/users/${encodeURIComponent(name)}/memories`);
  $("friendList").innerHTML = group.length
    ? group.map((name) => `
      <div class="friend">
        <div class="top">
          <span class="avatar" style="background:${color(name)}">${esc(name[0].toUpperCase())}</span>
          ${esc(name)}
          <button data-remove="${esc(name)}" title="Remove from group">✕</button>
        </div>
        <div class="chips">${(cache[name] || []).map((m) =>
          `<span class="chip ${m.key === "diet" ? "diet" : m.key === "max_budget" ? "budget" : ""}">${esc(m.text)}</span>`).join("") ||
          '<span class="chip">nothing saved yet</span>'}</div>
      </div>`).join("")
    : '<p class="hint">No one here yet. Add a friend or load the sample group.</p>';
  renderRing();
}

let gathering = false;
let gatherT = 0;

function renderRing(gather = false) {
  gathering = gather;
  $("ring").innerHTML = '<div class="orbit-line"></div>' + group.map((name) =>
    `<div class="node" style="background-color:${color(name)};box-shadow:0 0 28px ${color(name)}">${esc(name[0].toUpperCase())}</div>`).join("");
}

// Friends orbit the meetup pin on a tilted ellipse. Nodes in front get bigger and brighter,
// which gives a cheap 3D feel. When a plan runs they spiral into the pin.
function animateOrbit(t) {
  const nodes = $("ring").querySelectorAll(".node");
  gatherT += ((gathering ? 1 : 0) - gatherT) * 0.06;
  const n = nodes.length || 1;
  nodes.forEach((el, i) => {
    const a = t / 2600 + (i / n) * Math.PI * 2;
    const r = 170 * (1 - gatherT);
    const x = Math.cos(a) * r;
    const z = Math.sin(a);
    const y = z * 60 * (1 - gatherT) - Math.cos(a) * 18 * (1 - gatherT);
    const s = (0.72 + (z + 1) * 0.22) * (1 - gatherT * 0.55);
    el.style.transform = `translate(${x}px, ${y}px) scale(${s})`;
    el.style.zIndex = z > 0 ? 3 : 1;
    el.style.opacity = 0.55 + (z + 1) * 0.225;
  });
  requestAnimationFrame(animateOrbit);
}
requestAnimationFrame(animateOrbit);

$("addForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = $("fName").value.trim().toLowerCase();
  const t = TYPES[$("fType").value];
  await api(`/users/${encodeURIComponent(name)}/memories`, {
    method: "POST",
    body: JSON.stringify({ text: $("fText").value.trim(), category: t.category, key: t.key }),
  });
  if (!group.includes(name)) group.push(name);
  save();
  $("fText").value = "";
  refreshFriends();
});

$("friendList").addEventListener("click", (e) => {
  const name = e.target.dataset.remove;
  if (!name) return;
  group = group.filter((g) => g !== name);
  save();
  refreshFriends();
});

$("sample").addEventListener("click", async () => {
  for (const [name, mems] of Object.entries(SAMPLE)) {
    await api(`/users/${name}/memories`, { method: "DELETE" });
    for (const [type, text] of mems) {
      const t = TYPES[type];
      await api(`/users/${name}/memories`, { method: "POST", body: JSON.stringify({ text, category: t.category, key: t.key }) });
    }
  }
  group = Object.keys(SAMPLE);
  save();
  refreshFriends();
});

$("askForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!group.length) { $("summary").textContent = "Add at least one friend first."; return; }
  $("go").disabled = true;
  $("go").textContent = "Planning…";
  $("options").innerHTML = "";
  $("summary").textContent = "";
  $("steps").innerHTML = '<li class="muted">Agent is thinking…</li>';
  renderRing(true);
  try {
    const body = { group, ask: $("ask").value.trim() };
    if ($("day").value) body.day = $("day").value;
    const [res] = await Promise.all([api("/plan", { method: "POST", body: JSON.stringify(body) }), wait(900)]);
    showTrace(res);
    showPlan(res);
  } catch (err) {
    $("summary").textContent = "Something went wrong: " + err.message;
  } finally {
    $("go").disabled = false;
    $("go").textContent = "Plan it";
    setTimeout(() => renderRing(false), 400);
  }
});

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function showTrace(res) {
  $("sTools").textContent = res.tool_calls;
  $("sRepairs").textContent = res.repairs;
  $("sTokens").textContent = res.context_tokens;
  const steps = [`context built (${res.context_tokens} tokens${res.dropped_context.length ? `, trimmed ${res.dropped_context.length} parts` : ""})`, ...res.steps];
  $("steps").innerHTML = steps.map((s, i) =>
    `<li class="${s.startsWith("plan rejected") ? "reject" : ""}" style="animation-delay:${i * 0.18}s">${esc(s)}</li>`).join("");
  $("fallback").textContent = res.fallback_reason ? `Fallback used: ${res.fallback_reason}` : "";
}

function showPlan(res) {
  $("summary").textContent = res.plan.summary;
  const fit = Object.fromEntries(res.fit.map((f) => [f.venue_id, f]));
  const score = (o) => (fit[o.venue_id] ? fit[o.venue_id].group_score : 0);
  const ranked = [...res.plan.options].sort((a, b) => score(b) - score(a));
  $("options").innerHTML = ranked.map((o) => {
    const f = fit[o.venue_id] || { group_score: 0, members: [] };
    return `<div class="card">
      <div class="score" style="--p:${f.group_score}"><b>${f.group_score}</b></div>
      <h3>${esc(o.venue_name)}</h3>
      <div class="meta">~₹${o.est_cost_per_person} per person</div>
      <div class="why">${esc(o.why_it_fits)}</div>
      ${f.members.map((m) => `<div class="member">
        <div class="row"><span>${esc(m.user)}</span><span>${m.score}</span></div>
        <div class="bar"><i data-w="${m.score}"></i></div>
        ${m.reasons.map((r) => `<small>✓ ${esc(r)}</small>`).join("")}
        ${m.concerns.map((c) => `<small class="warn">! ${esc(c)}</small>`).join("")}
      </div>`).join("")}
    </div>`;
  }).join("");
  requestAnimationFrame(() => document.querySelectorAll(".bar i").forEach((b) => (b.style.width = b.dataset.w + "%")));
}

document.addEventListener("mousemove", (e) => {
  const card = e.target.closest && e.target.closest(".card");
  document.querySelectorAll(".card").forEach((c) => { if (c !== card) c.style.transform = ""; });
  if (!card) return;
  const r = card.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width - 0.5;
  const y = (e.clientY - r.top) / r.height - 0.5;
  card.style.transform = `rotateY(${x * 14}deg) rotateX(${-y * 14}deg) translateZ(10px)`;
});

api("/health").then((h) => {
  $("mode").textContent = h.mode === "demo" ? "demo mode · no API key" : `live · ${h.mode}`;
  $("mode").classList.toggle("live", h.mode !== "demo");
}).catch(() => ($("mode").textContent = "offline"));

refreshFriends();
