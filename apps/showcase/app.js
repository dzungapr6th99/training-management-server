// Trang giới thiệu GraspTransfer: mọi số đọc từ data/showcase.json (xuất bằng scripts/export_showcase.py).
// Không có backend; trang chỉ hiển thị, không tính lại kết luận nào ngoài định dạng số.

const nf = (digits) => new Intl.NumberFormat("vi-VN", { maximumFractionDigits: digits, minimumFractionDigits: digits });
const n0 = nf(0);
const n2 = nf(2);

const SUITE_LABEL = {
  nominal: "Không nhiễu",
  ood_obs_noise: "Nhiễu encoder (state)",
  ood_image_color_shift: "Lệch màu ảnh",
  ood_image_brightness: "Độ sáng ảnh",
  ood_image_shift: "Lệch camera",
  ood_action_delay: "Trễ action 3–4 bước",
  ood_image_noise: "Nhiễu ảnh",
  ood_image_blur: "Mờ ảnh",
  ood_action_noise: "Nhiễu action",
};
const VERDICT = { pass: "Đạt", warn: "Đạt, chưa chắc", fail: "Không đạt" };
const STATUS = { pass: "Đạt", warn: "Cảnh báo", fail: "Không đạt", skip: "Chưa kiểm" };

/** Tạo phần tử: h("div", {class: "x"}, "text", child, ...). Chữ luôn đi qua textContent. */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const svgNS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  for (const c of children) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

const wilson = (lo, hi) => `[${n2.format(Math.max(0, lo))}; ${n2.format(Math.min(1, hi))}]`;
const show = (id) => { document.getElementById(id).hidden = false; };

function seedStrip({ name, meta, k, n, lo, hi, seeds, verdict, why }) {
  const score = h("span", { class: "score" }, `${k}/${n} `, h("small", {}, wilson(lo, hi)));
  return h("div", { class: "strip" },
    h("div", { class: "strip-head" },
      h("span", { class: "name" }, name),
      meta ? h("span", { class: "meta" }, meta) : null,
      verdict ? h("span", { class: `verdict ${verdict}` }, VERDICT[verdict]) : null,
      score),
    h("div", { class: "seeds", role: "img", "aria-label": `${name}: ${k} trên ${n} lần thử thành công` },
      seeds.map(([seed, ok]) => h("i", { class: ok ? null : "bad", title: `seed ${seed}: ${ok ? "gắp được" : "hỏng"}` }))),
    why ? h("p", { class: "why" }, why) : null);
}

function headline(d) {
  const sim = d.sim.find((r) => r.tag === "act_dual_orca_v1_30k_n50");
  const runs = [...d.gate2].sort((a, b) => a.ran_at.localeCompare(b.ran_at));
  const broken = runs.find((r) => r.verdict === "fail");
  const fixed = runs.find((r) => r.verdict !== "fail" && broken && r.device === broken.device);
  const stat = (cls, value, label) => h("div", { class: `stat ${cls}` }, h("div", { class: "value" }, value), h("div", { class: "label" }, label));
  document.getElementById("headline").append(
    stat("", `${sim.k}/${sim.n}`, "trong sim, cùng 50 vị trí khối"),
    broken ? stat("bad", `${broken.k}/${broken.n}`, `cùng model trên ${broken.device}`) : null,
    fixed ? stat("good", `${fixed.k}/${fixed.n}`, "sau khi sửa lỗi mà kiểm tra tĩnh đã cảnh báo") : null,
  );
}

function dataSection(d) {
  const ds = d.dataset;
  const t = d.training;
  const video = document.getElementById("clip");
  video.src = d.clip.file;
  document.getElementById("clip-caption").textContent =
    `Episode ${d.clip.episode}: “${d.clip.task}”, ${n2.format(d.clip.seconds)} s, ba camera (${d.clip.cameras.join(", ")}).`;
  const stats = [
    ["Episode", n0.format(ds.episodes)],
    ["Frame", n0.format(ds.frames)],
    ["State / action", `${ds.state_dim}-D / ${ds.action_dim}-D`],
    ["Camera", `${ds.cameras} · ${n0.format(ds.fps)} fps`],
    ["Model", t.model_type.toUpperCase()],
    ["Bước huấn luyện", `${n0.format(t.steps)} · batch ${t.batch_size}`],
    ["Thời gian", `${nf(1).format(t.wall_hours)} giờ, một GPU`],
    ["Loss", `${nf(2).format(t.loss_first)} → ${nf(3).format(t.final_loss)}`],
  ];
  document.getElementById("data-stats").append(...stats.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))));
  lossChart(t.loss);
  document.getElementById("loss-note").textContent =
    "Trục dọc theo log. Loss thấp chỉ nói model bắt chước tốt dữ liệu, không nói nó chạy được ngoài máy huấn luyện.";
  show("s-data");
}

function lossChart(points) {
  const W = 880, H = 240, L = 48, R = 12, T = 10, B = 28;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => Math.log10(p[1]));
  const xMax = Math.max(...xs);
  const yMin = Math.floor(Math.min(...ys)), yMax = Math.ceil(Math.max(...ys));
  const x = (v) => L + (v / xMax) * (W - L - R);
  const y = (v) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);
  const grid = s("g", { class: "grid" });
  for (let e = yMin; e <= yMax; e++) {
    grid.append(s("line", { x1: L, x2: W - R, y1: y(e), y2: y(e) }));
    grid.append(s("text", { x: L - 8, y: y(e) + 4, "text-anchor": "end" }, String(10 ** e)));
  }
  for (let v = 0; v <= xMax; v += 10000) {
    grid.append(s("text", { x: x(v), y: H - 6, "text-anchor": "middle" }, v === 0 ? "0" : `${v / 1000}k`));
  }
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(Math.log10(p[1])).toFixed(1)}`).join("");
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Đường loss theo bước huấn luyện, trục log" },
    grid, s("path", { class: "line", d: path }));
  document.getElementById("loss-chart").append(svg);
}

function simSection(d) {
  const rows = d.sim.filter((r) => r.family !== "smolvla" && r.tag !== "act_dual_orca_v1_30k_masked_n50");
  document.getElementById("sim-strips").append(...rows.map((r) => seedStrip({
    name: r.label,
    meta: r.family === "expert" ? "người dạy" : "policy học được",
    k: r.k, n: r.n, lo: r.lo, hi: r.hi, seeds: r.seeds,
  })));
  show("s-sim");
}

function gate1Section(d) {
  const list = document.getElementById("gate1-checks");
  for (const c of d.gate1.checks) {
    list.append(h("li", { class: c.name === "state_variance" ? "hl" : null },
      h("span", { class: `pill ${c.status}` }, STATUS[c.status] ?? c.status),
      h("div", {}, h("div", { class: "label" }, c.label), h("div", { class: "reason" }, c.reason))));
  }
  show("s-gate1");
}

function fr3Section(d) {
  const box = document.getElementById("fr3-bars");
  for (const row of d.fr3.suites) {
    const bar = (cls, r) => h("div", { class: `bar ${cls}` },
      h("span", { style: `width:${(100 * r.k) / r.n}%` }), h("b", {}, `${r.k}/${r.n}`));
    box.append(h("div", { class: `bar-row${row.suite === "ood_obs_noise" ? " hl" : ""}` },
      h("div", { class: "bar-name" }, SUITE_LABEL[row.suite] ?? row.suite),
      h("div", { class: "bar-pair" }, bar("orig", row.original), bar("mask", row.masked))));
  }
  document.getElementById("fr3-note").textContent =
    `Mức sàng lọc, ${d.fr3.suites[0].original.n} lần thử mỗi dòng: dùng để tìm mảng yếu, chưa đủ để kết luận tỉ lệ. ${d.fr3.labels[0]}`;
  show("s-fr3");
}

function gate2Section(d) {
  const runs = [...d.gate2].sort((a, b) => a.ran_at.localeCompare(b.ran_at));
  const strips = document.getElementById("gate2-strips");
  for (const r of runs) {
    const failed = new Set(r.failed_seeds);
    const seeds = [];
    for (let seed = r.seed_first; seed <= r.seed_last; seed++) seeds.push([seed, failed.has(seed) ? 0 : 1]);
    const masked = r.model_id.includes("masked");
    const dist = r.hand_dist_median_m === null ? null : `tay dừng cách khối (trung vị) ${n0.format(r.hand_dist_median_m * 100)} cm`;
    strips.append(seedStrip({
      name: `${masked ? "Bản đã che" : "Bản gốc"} · ${r.device}`,
      meta: `ROS 2 ${r.ros_distro} · ${r.ran_at.slice(0, 10)} · ${r.operator}`,
      k: r.k, n: r.n, lo: r.lo, hi: r.hi, seeds, verdict: r.verdict,
      why: [dist, ...r.reasons].filter(Boolean).join(" · "),
    }));
  }
  const lat = document.getElementById("latency");
  const max = 250;
  for (const r of runs) {
    const label = `${r.model_id.includes("masked") ? "Bản đã che" : "Bản gốc"} · ${r.device}`;
    const track = h("div", { class: "lat-track" }, h("div", { class: "limit", style: `left:${(200 / max) * 100}%` }));
    if (r.infer_ms_p95 === null) {
      track.append(h("b", { class: "na", style: "left:8px" }, "không ghi trong log của lượt này"));
    } else {
      const w = Math.min(100, (r.infer_ms_p95 / max) * 100);
      track.prepend(h("span", { style: `width:${w}%` }));
      track.append(h("b", { style: `left:calc(${w}% + 8px)` }, `${n0.format(r.infer_ms_p95)} ms`));
    }
    lat.append(h("div", { class: "lat-row" }, h("div", {}, label), track));
  }
  show("s-gate2");
}

function nextSection(d) {
  const rows = d.sim.filter((r) => r.family !== "expert");
  const table = document.getElementById("next-table");
  table.append(h("thead", {}, h("tr", {},
    h("th", {}, "Model"), h("th", {}, "Gắp được (sim)"), h("th", {}, "Wilson 95%"),
    h("th", {}, "Mỗi lần suy luận, GPU máy chủ"))));
  table.append(h("tbody", {}, rows.map((r) => h("tr", {},
    h("td", {}, r.label),
    h("td", { class: "num" }, `${r.k}/${r.n}`),
    h("td", { class: "num" }, wilson(r.lo, r.hi)),
    h("td", { class: `num${r.infer_ms > 200 ? " over" : ""}` }, `${n0.format(r.infer_ms)} ms`)))));
  show("s-next");
}

/** Lộ trình (data/roadmap.json, sửa tay): mỗi mốc một tab; phần kết quả (`sections`) được chuyển vào tab của mốc đó. */
const STATUS_LABEL = { done: "Xong", current: "Đang làm", next: "Sắp tới" };
const slug = (m) => m.title.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/g, "d").replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
let milestoneSlugs = [];

function selectMilestone(id, { focus = false } = {}) {
  for (const tab of document.querySelectorAll("#ms-tabs [role=tab]")) {
    const on = tab.dataset.ms === id;
    tab.setAttribute("aria-selected", on);
    tab.tabIndex = on ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !on;
    if (on && focus) tab.focus();
  }
  for (const a of document.querySelectorAll("#toc a.sb-ms")) a.toggleAttribute("data-selected", a.dataset.ms === id);
}

async function roadmapSection() {
  let r;
  try {
    const res = await fetch("data/roadmap.json", { cache: "no-cache" });
    if (!res.ok) return;
    r = await res.json();
  } catch {
    return;
  }
  const tabs = document.getElementById("ms-tabs");
  const panels = document.getElementById("ms-panels");
  milestoneSlugs = r.milestones.map(slug);
  r.milestones.forEach((m, i) => {
    const id = milestoneSlugs[i];
    tabs.append(h("button", {
      type: "button", role: "tab", id: `tab-${id}`, class: `ms-tab ${m.status}`, "data-ms": id,
      "aria-controls": `panel-${id}`, "aria-selected": "false", tabindex: "-1",
      onclick: () => selectMilestone(id),
    },
      h("span", { class: "ms-date" }, m.date),
      h("span", { class: "ms-title" }, m.title),
      h("span", { class: `ms-status ${m.status}` }, STATUS_LABEL[m.status] ?? m.status)));
    const phase = r.phases?.find((p) => p.name === m.phase);
    const panel = h("div", { role: "tabpanel", id: `panel-${id}`, class: "ms-panel", "aria-labelledby": `tab-${id}`, hidden: "" },
      phase ? h("p", { class: `ms-phase ${phase.status}` },
        h("span", { class: "ms-phase-name" }, `Giai đoạn: ${phase.name}`), ` ${phase.detail}`) : null,
      h("p", { class: "ms-sub" },m.status === "next" ? `${m.subtitle} · kế hoạch, chưa phải kết quả` : m.subtitle),
      h("ul", { class: "ms-items" }, m.items.map((it) => h("li", {}, it))));
    for (const sid of m.sections ?? []) {
      const sec = document.getElementById(sid);
      if (sec) panel.append(sec);
    }
    panels.append(panel);
  });
  tabs.addEventListener("keydown", (e) => {
    const cur = milestoneSlugs.indexOf(document.activeElement?.dataset?.ms);
    if (cur < 0) return;
    const next = { ArrowRight: cur + 1, ArrowLeft: cur - 1, Home: 0, End: milestoneSlugs.length - 1 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    selectMilestone(milestoneSlugs[(next + milestoneSlugs.length) % milestoneSlugs.length], { focus: true });
  });
  // Sidebar: mỗi mốc dưới "Lộ trình", phần kết quả của mốc dưới mốc đó
  document.getElementById("toc-ms").append(...r.milestones.map((m, i) => {
    const id = milestoneSlugs[i];
    const subs = (m.sections ?? []).map((sid) => document.getElementById(sid)).filter(Boolean);
    return h("li", {},
      h("a", { href: `#${id}`, class: `sb-ms ${m.status}`, "data-ms": id, "data-target": "s-roadmap" },
        h("span", { class: "sb-dot", "aria-hidden": "true" }),
        h("span", { class: "sb-ms-title" }, m.title),
        h("span", { class: "sb-date" }, m.date),
        h("span", { class: "sr-only" }, ` (${STATUS_LABEL[m.status] ?? m.status})`)),
      subs.length ? h("ul", { class: "sb-sub" }, subs.map((sec) => h("li", {},
        h("a", { href: `#${sec.id}`, "data-ms": id, "data-target": sec.id },
          sec.dataset.nav ?? sec.querySelector(".step-title")?.textContent ?? sec.id)))) : null);
  }));
  // Mở tab: mốc trong địa chỉ (#gate-2), nếu không thì mốc xong gần nhất
  // Mở tab theo địa chỉ: #gate-2 (mốc) hoặc #s-gate1 (phần trong mốc); không có thì mốc xong gần nhất
  const fromHash = location.hash.slice(1);
  const hashPanel = fromHash && document.getElementById(fromHash)?.closest(".ms-panel");
  const lastDone = [...r.milestones].reverse().find((m) => m.status === "done");
  selectMilestone(milestoneSlugs.includes(fromHash) ? fromHash
    : hashPanel ? hashPanel.id.replace(/^panel-/, "") : slug(lastDone ?? r.milestones[0]));
  // Giai đoạn không gắn mốc nào là việc sau khóa học: gói vào một dòng
  const later = (r.phases ?? []).filter((p) => !r.milestones.some((m) => m.phase === p.name));
  const laterText = later.length ? ` Sau khóa học: ${later.map((p) => `${p.name} (${p.detail.charAt(0).toLowerCase()}${p.detail.slice(1)})`).join(", rồi ")}.` : "";
  document.getElementById("roadmap-note").textContent =
    `Mốc theo lịch của khóa học. Cập nhật ${r.updated.split("-").reverse().join("/")}.${laterText}`;
  show("s-roadmap");
}

let roadmapReady = Promise.resolve();
async function main() {
  roadmapReady = roadmapSection();
  const loading = document.getElementById("loading");
  let d;
  try {
    const res = await fetch("data/showcase.json", { cache: "no-cache" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    d = await res.json();
  } catch (err) {
    loading.textContent = `Không tải được số liệu (data/showcase.json): ${err.message}. Mở trang qua một máy chủ tĩnh, không mở trực tiếp file.`;
    return;
  }
  loading.remove();
  headline(d);
  dataSection(d);
  simSection(d);
  gate1Section(d);
  fr3Section(d);
  gate2Section(d);
  show("s-chat");
  nextSection(d);
  document.getElementById("generated").textContent = `Số liệu xuất lúc ${d.generated_at.replace("T", " ")}.`;
  show("foot");
}

/** Sidebar: bấm một mục thì mở đúng tab rồi cuộn tới; đánh dấu phần đang đọc; ngăn kéo trên màn hẹp. */
const sidebar = document.getElementById("sidebar");
const sbToggle = document.getElementById("sb-toggle");
const sbBackdrop = document.getElementById("sb-backdrop");
function setDrawer(open) {
  sidebar.classList.toggle("open", open);
  sbToggle.setAttribute("aria-expanded", open);
  sbBackdrop.hidden = !open;
}
sbToggle.addEventListener("click", () => setDrawer(!sidebar.classList.contains("open")));
sbBackdrop.addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", (e) => { if (e.key === "Escape") setDrawer(false); });

document.getElementById("toc").addEventListener("click", (e) => {
  const a = e.target.closest("a[data-target]");
  if (!a) return;
  e.preventDefault();
  if (a.dataset.ms) selectMilestone(a.dataset.ms);
  const target = document.getElementById(a.dataset.target);
  target?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  history.replaceState(null, "", a.getAttribute("href"));
  setDrawer(false);
});

let tocObserver;
function syncToc() {
  const links = [...document.querySelectorAll("#toc a[data-target]")];
  for (const a of links) {
    const t = document.getElementById(a.dataset.target);
    a.closest("li").hidden = !t || (t.hidden && !t.closest(".ms-panel"));
  }
  const setCurrent = (id) => {
    let link = id === "s-roadmap"
      ? links.find((l) => l.classList.contains("sb-ms") && l.hasAttribute("data-selected"))
      : links.find((l) => l.dataset.target === id);
    if (!link) return;
    links.forEach((l) => { l.removeAttribute("aria-current"); l.classList.remove("in-branch"); });
    link.setAttribute("aria-current", "true");
    if (link.dataset.ms && !link.classList.contains("sb-ms")) {
      links.find((l) => l.classList.contains("sb-ms") && l.dataset.ms === link.dataset.ms)?.classList.add("in-branch");
    }
    if (sidebar.scrollHeight > sidebar.clientHeight) link.scrollIntoView({ block: "nearest" });
  };
  tocObserver?.disconnect();
  tocObserver = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) setCurrent(e.target.id === "ms-tabs" ? "s-roadmap" : e.target.id);
  }, { rootMargin: "-35% 0px -60% 0px" });
  const ids = new Set(links.map((l) => l.dataset.target));
  // "Lộ trình" bao cả các phần bên trong, nên theo dõi hàng tab thay cho cả khối
  ids.forEach((id) => { const t = document.getElementById(id === "s-roadmap" ? "ms-tabs" : id); if (t) tocObserver.observe(t); });
}

main().then(syncToc);
roadmapReady.then(syncToc);
