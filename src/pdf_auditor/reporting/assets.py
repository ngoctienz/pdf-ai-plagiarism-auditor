"""Tài nguyên CSS và JavaScript tự chứa cho Dashboard báo cáo HTML v3.0."""

from __future__ import annotations

DASHBOARD_CSS = """
  :root { --bg:#f1f5f9; --surface:#fff; --text:#0f172a; --muted:#64748b; --border:#e2e8f0; --navy:#0f172a;
    --red:#dc2626; --red-bg:#fff1f2; --red-border:#fecdd3; --amber:#b45309; --amber-bg:#fffbeb; --amber-border:#fde68a;
    --purple:#6d28d9; --purple-bg:#f5f3ff; --purple-border:#ddd6fe; --blue:#0284c7; --blue-bg:#f0f9ff; --blue-border:#bae6fd;
    --orange:#c2410c; --orange-bg:#fff7ed; --orange-border:#fed7aa; --radius:12px; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }
  .topbar { background:linear-gradient(135deg,#0f172a 0%,#1e293b 55%,#0c4a6e 100%); color:#fff; padding:26px 24px 36px; }
  .container { max-width:1300px; margin:0 auto; padding:0 20px; }
  .brand { font-size:12px; text-transform:uppercase; letter-spacing:1.2px; color:#7dd3fc; font-weight:700; margin-bottom:6px; }
  .topbar h1 { margin:0; font-size:23px; }
  .meta-line { margin-top:8px; font-size:13px; color:#cbd5e1; display:flex; flex-wrap:wrap; gap:14px; }
  .main { margin-top:-22px; padding-bottom:60px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(225px,1fr)); gap:14px; margin-bottom:20px; }
  .card { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); box-shadow:0 1px 3px rgba(15,23,42,.08); padding:18px; }
  .kpi-card { display:flex; align-items:center; justify-content:space-between; gap:10px; }
  .kpi-label { font-size:11.5px; font-weight:700; text-transform:uppercase; color:var(--muted); }
  .kpi-value { font-size:25px; font-weight:800; margin:4px 0 2px; line-height:1.15; }
  .kpi-sub { font-size:12px; color:var(--muted); }
  .section-card { margin-bottom:20px; }
  .section-title { margin:0 0 12px; font-size:16.5px; font-weight:700; display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; }
  .legend { display:flex; flex-wrap:wrap; gap:11px; font-size:12px; color:var(--muted); }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; vertical-align:middle; }
  .bar-chart { display:flex; align-items:flex-end; gap:5px; height:140px; padding:10px 8px 4px; overflow-x:auto; border:1px solid var(--border); border-radius:10px; background:#f8fafc; }
  .bar-col { display:flex; flex-direction:column; align-items:center; min-width:26px; flex:1 0 26px; height:100%; text-decoration:none; color:var(--muted); }
  .bar-track { width:24px; flex:1; display:flex; align-items:flex-end; justify-content:center; gap:2px; }
  .bar-ai { width:7px; border-radius:3px 3px 0 0; } .bar-plag { width:5px; background:#7c3aed; border-radius:3px 3px 0 0; }
  .bar-sem { width:5px; background:#0284c7; border-radius:3px 3px 0 0; } .bar-web { width:5px; background:#ea580c; border-radius:3px 3px 0 0; }
  .bar-lbl { font-size:10px; margin-top:4px; }
  .table-wrap { overflow-x:auto; }
  table { width:100%; border-collapse:collapse; font-size:12.8px; }
  th,td { padding:8px; border-bottom:1px solid var(--border); text-align:left; vertical-align:middle; }
  th { background:#f8fafc; font-size:11px; text-transform:uppercase; color:var(--muted); white-space:nowrap; }
  td.num,th.num { text-align:right; white-space:nowrap; }
  .td-excerpt { color:#334155; max-width:300px; font-size:12.5px; }
  .page-link { color:var(--blue); font-weight:700; text-decoration:none; }
  .pill { display:inline-flex; align-items:center; gap:4px; padding:3px 9px; border-radius:999px; font-size:11.8px; font-weight:600; white-space:nowrap; }
  .pill-red { background:#fee2e2; color:#b91c1c; } .pill-amber { background:#fef3c7; color:#92400e; }
  .pill-purple { background:#ede9fe; color:#5b21b6; } .pill-blue { background:#e0f2fe; color:#0369a1; }
  .pill-orange { background:#ffedd5; color:#c2410c; } .pill-green { background:#dcfce7; color:#166534; } .pill-muted { background:#f1f5f9; color:#475569; }
  .filter-bar { position:sticky; top:0; z-index:40; background:rgba(255,255,255,.97); backdrop-filter:blur(8px); border:1px solid var(--border); border-radius:var(--radius); box-shadow:0 4px 12px rgba(15,23,42,.08); padding:13px 15px; margin-bottom:18px; display:flex; flex-direction:column; gap:10px; }
  .filter-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; justify-content:space-between; }
  .filter-buttons { display:flex; flex-wrap:wrap; gap:6px; }
  .fbtn { border:1px solid var(--border); background:#fff; color:var(--text); padding:6px 11px; border-radius:8px; font-size:12.5px; font-weight:600; cursor:pointer; }
  .fbtn.active { background:var(--navy); color:#fff; border-color:var(--navy); }
  .fbtn.active-red { background:#dc2626; color:#fff; border-color:#dc2626; } .fbtn.active-amber { background:#d97706; color:#fff; border-color:#d97706; }
  .fbtn.active-purple { background:#7c3aed; color:#fff; border-color:#7c3aed; } .fbtn.active-blue { background:#0284c7; color:#fff; border-color:#0284c7; }
  .fbtn.active-orange { background:#ea580c; color:#fff; border-color:#ea580c; }
  .filter-controls { display:flex; flex-wrap:wrap; align-items:center; gap:9px; }
  .search-input,.page-select { padding:6px 10px; border:1px solid #cbd5e1; border-radius:8px; font-size:13px; }
  .page-card { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); margin-bottom:16px; overflow:hidden; scroll-margin-top:130px; }
  .page-card-head { padding:13px 16px; background:#f8fafc; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }
  .page-title-row { display:flex; flex-wrap:wrap; align-items:center; gap:7px; }
  .page-title-row h3 { margin:0; font-size:15.5px; }
  .page-opening { margin-top:4px; font-size:12.2px; color:var(--muted); }
  .page-model-scores { display:flex; gap:10px; font-size:12px; color:#475569; background:#fff; border:1px solid var(--border); border-radius:8px; padding:4px 9px; }
  .page-card-body { padding:14px 16px; display:flex; flex-direction:column; gap:12px; }
  .para-item { padding:13px 15px; border-radius:10px; border:1px solid var(--border); border-left:5px solid #cbd5e1; background:#f8fafc; }
  .para-item.st-ai-high { background:var(--red-bg); border-color:var(--red-border); border-left-color:var(--red); }
  .para-item.st-ai-medium { background:var(--amber-bg); border-color:var(--amber-border); border-left-color:#f59e0b; }
  .para-item.st-plag.st-ai-low { background:var(--purple-bg); border-color:var(--purple-border); border-left-color:var(--purple); }
  .para-item.st-para.st-ai-low { background:var(--blue-bg); border-color:var(--blue-border); border-left-color:var(--blue); }
  .para-item.st-web.st-ai-low { background:var(--orange-bg); border-color:var(--orange-border); border-left-color:var(--orange); }
  .para-head { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:7px; }
  .para-num { font-size:12px; font-weight:700; color:#475569; }
  .para-body { margin:0; font-size:14.2px; color:#1e293b; text-align:justify; }
  .para-meta { margin-top:8px; font-size:11.8px; color:var(--muted); }
  mark.plag-mark { background:#ddd6fe; color:#3b0764; padding:1px 3px; border-radius:4px; border-bottom:2px solid #7c3aed; }
  span.sent-ai-hot { border-bottom:2px dashed #dc2626; background:rgba(220,38,38,.08); padding:1px 2px; border-radius:3px; }
  span.ai-cliche { background:#fde68a; color:#78350f; font-weight:600; padding:0 3px; border-radius:3px; }
  .tips-box,.plag-sources-box,.sem-sources-box,.web-sources-box { margin-top:8px; padding:8px 12px; border-radius:8px; font-size:12.3px; background:rgba(255,255,255,.88); }
  .tips-box { border:1px dashed #f59e0b; color:#92400e; }
  .plag-sources-box { border:1px dashed #c4b5fd; color:#4c1d95; }
  .sem-sources-box { border:1px dashed #7dd3fc; color:#075985; }
  .web-sources-box { border:1px dashed #fdba74; color:#9a3412; }
  .web-sources-box a { color:#c2410c; }
  .tips-box ul,.plag-sources-box ul,.sem-sources-box ul,.web-sources-box ul { margin:4px 0 0; padding-left:18px; }
  .hidden { display:none !important; }
  .disclaimer { background:#fffbeb; border:1px solid #fde68a; color:#92400e; border-radius:12px; padding:12px 16px; margin:18px 0 0; font-size:13px; line-height:1.55; }
  details.skipped-box { background:#fff; border:1px solid var(--border); border-radius:var(--radius); padding:14px 18px; }
  details.skipped-box summary { cursor:pointer; font-weight:700; }
  .empty-state { text-align:center; padding:32px; color:var(--muted); background:#fff; border:1px dashed #cbd5e1; border-radius:var(--radius); }
""".strip()

DASHBOARD_JS = """
(function() {
  let active = "all";
  const btns = document.querySelectorAll("#filterButtons .fbtn");
  const sBox = document.getElementById("searchBox"), aOnly = document.getElementById("onlyAlertPages"),
        pJump = document.getElementById("pageJump"), stEl = document.getElementById("filterStatus"),
        noBox = document.getElementById("noMatchBox"), cards = document.querySelectorAll(".page-card");
  function setCls(btn, f) {
    btns.forEach(b => b.classList.remove("active","active-red","active-amber","active-purple","active-blue","active-orange"));
    if (f==="ai-high"||f==="ai-any") btn.classList.add("active-red");
    else if (f==="ai-med") btn.classList.add("active-amber");
    else if (f==="plag") btn.classList.add("active-purple");
    else if (f==="para") btn.classList.add("active-blue");
    else if (f==="web") btn.classList.add("active-orange");
    else btn.classList.add("active");
  }
  function apply() {
    const q = (sBox.value||"").trim().toLowerCase(), ao = aOnly.checked;
    let vp = 0, vpg = 0;
    cards.forEach(c => {
      if (ao && c.dataset.hasAlert !== "1") { c.classList.add("hidden"); return; }
      let sh = 0;
      c.querySelectorAll(".para-item").forEach(p => {
        const ai=p.dataset.ai, pl=p.dataset.plag==="1", pa=p.dataset.para==="1", wb=p.dataset.web==="1", tx=p.dataset.text||"";
        let ok = true;
        if (active==="ai-any") ok = (ai==="high"||ai==="medium");
        else if (active==="ai-high") ok = (ai==="high");
        else if (active==="ai-med") ok = (ai==="medium");
        else if (active==="plag") ok = pl;
        else if (active==="para") ok = pa;
        else if (active==="web") ok = wb;
        else if (active==="clean") ok = (ai==="low"&&!pl&&!pa&&!wb);
        if (ok && q && !tx.includes(q)) ok = false;
        p.classList.toggle("hidden", !ok);
        if (ok) { sh++; vp++; }
      });
      c.classList.toggle("hidden", sh===0);
      if (sh>0) vpg++;
    });
    stEl.textContent = `Đang hiển thị ${vp} đoạn văn trên ${vpg} trang PDF.`;
    noBox.classList.toggle("hidden", vp>0);
  }
  btns.forEach(b => b.addEventListener("click", () => { active=b.dataset.filter; setCls(b,active); apply(); }));
  sBox.addEventListener("input", apply); aOnly.addEventListener("change", apply);
  pJump.addEventListener("change", () => {
    if (pJump.value && pJump.value!=="all") {
      const el = document.getElementById(pJump.value);
      if (el) { el.classList.remove("hidden"); el.scrollIntoView({behavior:"smooth",block:"start"}); }
      pJump.value="all";
    }
  });
})();
""".strip()
