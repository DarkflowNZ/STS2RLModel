/* SpireNet Training Dashboard SPA */
(function () {
  "use strict";

  const C = window.SpireCharts;
  const $ = (id) => document.getElementById(id);

  const STATE = {
    view: "overview",
    subtab: "cfg-ppo",
    autoRefresh: true,
    pollMs: 3000,
    timer: null,
    overview: null,
    selectedDistillFile: "",
    selectedPpoRun: "",
    selectedLogFile: "",
    selectedCfgName: "",
    cfgData: null,
    cfgRawMode: false,
    ctrlRun: "",
    samplingData: null,
    checkpointsCache: [],
    evaluationsCache: [],
    modalCallback: null,
    initializedSelections: false,
    logLoadedOnce: false,
    cfgLoadedOnce: false,
    artifactsLoadedOnce: false,
    settingsLoadedOnce: false,
  };

  const VIEW_TITLES = {
    overview: "Overview",
    ppo: "PPO Diagnostics",
    logs: "Live Output & Logs",
    config: "Configure & Launch",
    artifacts: "Checkpoints & Evals",
    settings: "Settings",
  };

  const MODEL_TOGGLES = [
    ["seat_symmetry", "Seat Symmetry"],
    ["relic_mech", "Relic Mech"],
    ["class_mech", "Class Mech"],
    ["tactical_mech", "Tactical Mech"],
    ["structured_obs", "Structured Obs"],
    ["public_inputs_v2", "Public Inputs v2"],
    ["random_ban_input", "Random Ban Input"],
    ["fool_mech", "Fool Mech"],
    ["crystal_mech", "Crystal Mech"],
    ["class_deck_mech", "Class Deck Mech"],
  ];

  const LEARNER_TOGGLES = [
    ["fast", "Fast C-Collation"],
    ["cuda_graphs", "CUDA Graphs"],
    ["compile", "torch.compile"],
    ["blocking_sync", "Blocking Sync"],
    ["bag_atomic", "Atomic Bag Grad"],
    ["pipeline_prepare", "Pipeline Prepare"],
    ["allow_ppo_config_change", "Allow PPO Change on Resume"],
  ];

  // ===================================================================== utilities

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDur(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(sec)) return "–";
    sec = Math.max(0, Math.floor(sec));
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${s}s`;
    return `${s}s`;
  }

  function fmtAge(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(sec)) return "–";
    if (sec < 60) return `${Math.floor(sec)}s ago`;
    if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
    return `${(sec / 3600).toFixed(1)}h ago`;
  }

  function fmtTime(epoch) {
    if (!epoch) return "–";
    return new Date(epoch * 1000).toLocaleString();
  }

  function fmtBytes(b) {
    if (!Number.isFinite(b)) return "–";
    if (b >= 1024 * 1024) return (b / (1024 * 1024)).toFixed(1) + " MB";
    if (b >= 1024) return (b / 1024).toFixed(1) + " KB";
    return b + " B";
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = "toast " + kind;
    el.textContent = msg;
    $("toasts").appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4500);
  }

  function confirmModal(title, body, confirmLabel, onConfirm) {
    $("modal-title").textContent = title;
    $("modal-body").textContent = body;
    $("modal-confirm").textContent = confirmLabel || "Confirm";
    STATE.modalCallback = onConfirm;
    $("confirm-modal").classList.add("open");
  }

  function closeModal() {
    $("confirm-modal").classList.remove("open");
    STATE.modalCallback = null;
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function makeTile(label, value, note, cls = "") {
    return (
      `<div class="tile ${cls}">` +
      `<div class="label">${esc(label)}</div>` +
      `<div class="value" title="${esc(value)}">${esc(value)}</div>` +
      `<div class="note" title="${esc(note || "")}">${esc(note || "")}</div>` +
      `</div>`
    );
  }

  function renderLogLines(preEl, lines, filterText = "", autoScroll = false) {
    const needle = (filterText || "").trim().toLowerCase();
    const frag = document.createDocumentFragment();
    let count = 0;
    for (const ln of lines || []) {
      if (needle && !ln.toLowerCase().includes(needle)) continue;
      const span = document.createElement("span");
      span.className = "log-line";
      const lo = ln.toLowerCase();
      if (lo.includes("error") || lo.includes("traceback") || lo.includes("fatal") || lo.includes("exception")) {
        span.classList.add("err");
      } else if (lo.includes("warn") || lo.includes("timeout") || lo.includes("[!]")) {
        span.classList.add("warn");
      } else if (/^\s*iter\s+\d+/.test(ln)) {
        span.classList.add("iter");
      } else if (lo.includes("done:") || lo.includes("saved") || lo.includes("resumed") || lo.includes("loaded teacher")) {
        span.classList.add("ok");
      } else if (ln.startsWith("===") || ln.startsWith("Warm-started")) {
        span.classList.add("head");
      }
      span.textContent = ln + "\n";
      frag.appendChild(span);
      count++;
    }
    if (count === 0) {
      const empty = document.createElement("span");
      empty.style.color = "#64748b";
      empty.textContent = lines && lines.length ? "(no lines match filter)" : "(log is empty)";
      frag.appendChild(empty);
    }
    preEl.innerHTML = "";
    preEl.appendChild(frag);
    if (autoScroll) preEl.scrollTop = preEl.scrollHeight;
  }

  // ===================================================================== theme & navigation

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    $("btn-theme").textContent = theme === "dark" ? "Light" : "Dark";
    localStorage.setItem("spire-dash-theme", theme);
  }

  function switchView(viewName) {
    if (!VIEW_TITLES[viewName]) return;
    STATE.view = viewName;
    $("page-title").textContent = VIEW_TITLES[viewName];
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((v) => {
      v.classList.toggle("active", v.id === "view-" + viewName);
    });
    localStorage.setItem("spire-dash-view", viewName);
    refreshCurrentView(true);
  }

  function switchSubtab(tabId) {
    STATE.subtab = tabId;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.subtab === tabId);
    });
    document.querySelectorAll(".subpanel").forEach((p) => {
      p.classList.toggle("active", p.id === "subtab-" + tabId);
    });
    if (tabId === "cfg-controls" && STATE.ctrlRun) {
      loadSampling(STATE.ctrlRun);
    }
  }

  // ===================================================================== top bar & overview

  function renderTopBar(ov) {
    const sys = ov.system || {};
    const pill = $("global-status");
    const txt = $("global-status-text");
    pill.className = "status-pill";
    if (sys.state === "distilling") {
      pill.classList.add("ok");
      txt.textContent = "Distilling";
    } else if (sys.state === "training_ppo") {
      pill.classList.add("ok");
      txt.textContent = "Training PPO";
    } else if (sys.state === "watchdog_waiting") {
      pill.classList.add("warn");
      txt.textContent = "Watchdog";
    } else {
      txt.textContent = "Idle";
    }

    const hosts = (sys.processes && sys.processes.hosts) || 0;
    $("chip-hosts").textContent = `Hosts: ${hosts}`;
    if (sys.memory) {
      const u = (sys.memory.used_mb / 1024).toFixed(1);
      const t = (sys.memory.total_mb / 1024).toFixed(1);
      $("chip-ram").textContent = `RAM: ${u}/${t}G`;
    } else {
      $("chip-ram").textContent = "RAM: –";
    }
    if (sys.disk) {
      $("chip-disk").textContent = `Disk: ${sys.disk.free_gb}G free`;
    }
    $("sidebar-mode").textContent = (sys.execution_mode || "–").toUpperCase();
    $("sidebar-repo").textContent = ov.repo || "–";
    $("last-updated").textContent = new Date().toLocaleTimeString();
  }

  function renderProcesses(sys) {
    const procs = sys.processes || {};
    const list = [];
    for (const p of procs.distill || []) list.push({ kind: "Distill", badge: "ok", ...p });
    for (const p of procs.ppo || []) list.push({ kind: "PPO Train", badge: "ok", ...p });
    for (const p of procs.watchdog || []) list.push({ kind: "Watchdog", badge: "warn", ...p });

    $("ov-proc-sub").textContent = sys.probe_error
      ? sys.probe_error
      : `${list.length} controller process(es), ${procs.hosts || 0} SpireHost worker(s) running (${sys.execution_mode})`;

    const box = $("ov-proc-list");
    if (!list.length) {
      box.innerHTML = `<p class="empty" style="padding:8px 0">No active training processes detected. Use Configure &amp; Launch to start a run.</p>`;
      return;
    }
    box.innerHTML = list
      .map(
        (p) => `
      <div class="proc-row">
        <div class="proc-info">
          <span class="badge ${p.badge}">${esc(p.kind)}</span>
          <span class="mono" style="font-weight:600">PID ${p.pid}</span>
          <span class="mono" style="color:var(--ink-muted)">CPU ${p.cpu_pct ?? "–"}% · MEM ${p.mem_pct ?? "–"}% · up ${esc(p.etime)}</span>
          <span class="proc-args" title="${esc(p.args)}">${esc(p.args)}</span>
        </div>
        <button class="btn sm danger" data-kill-pid="${p.pid}" data-kill-kind="${esc(p.kind)}">Stop (SIGTERM)</button>
      </div>`
      )
      .join("");

    box.querySelectorAll("[data-kill-pid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = Number(btn.dataset.killPid);
        const kind = btn.dataset.killKind;
        confirmModal(
          `Stop ${kind} (PID ${pid})?`,
          `This sends SIGTERM to PID ${pid}. For PPO runs, creating the STOP file first is safer so a final checkpoint is saved.`,
          "Send SIGTERM",
          async () => {
            try {
              await apiPost("/api/control/kill", { pid });
              toast(`Sent SIGTERM to PID ${pid}`, "ok");
              refreshOverview(true);
            } catch (err) {
              toast("Failed to stop process: " + err.message, "bad");
            }
          }
        );
      });
    });
  }

  function renderAlarms(wrapId, listId, alarms) {
    const wrap = $(wrapId);
    const box = $(listId);
    if (!alarms || !alarms.length) {
      wrap.style.display = "none";
      return;
    }
    wrap.style.display = "block";
    box.innerHTML = alarms
      .map(
        (a) =>
          `<div class="alarm ${esc(a.level)}">` +
          `<span class="alarm-badge">${esc(a.level)}</span>` +
          `<div><strong>${esc(a.title)}</strong><div style="color:var(--ink-2);font-size:12.5px">${esc(a.detail)}</div></div>` +
          `</div>`
      )
      .join("");
  }

  function renderDistillOverview(d, logs) {
    const sec = $("ov-distill-section");
    if (!d || !d.summary) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "flex";

    // Populate dropdown without resetting user selection
    const sel = $("ov-distill-select");
    const desired = STATE.selectedDistillFile || d.file;
    sel.innerHTML = (logs || [])
      .map(
        (l) =>
          `<option value="${esc(l.file)}" ${l.file === desired ? "selected" : ""}>` +
          `${esc(l.display_name)} (${fmtAge(l.age_s)})</option>`
      )
      .join("");

    const s = d.summary;
    const pct = s.progress_pct || 0;
    $("distill-prog-label").textContent = s.total_iters
      ? `Iteration ${s.iter} / ${s.total_iters} (${pct.toFixed(1)}%) · Status: ${s.status.toUpperCase()}`
      : `Status: ${s.status.toUpperCase()} (${s.records} logged points)`;
    $("distill-eta-label").textContent =
      s.eta_s != null
        ? `ETA: ~${fmtDur(s.eta_s)} · Last update ${fmtAge(s.age_s)}`
        : `Last update ${fmtAge(s.age_s)}`;
    $("distill-prog-fill").style.width = `${Math.min(100, Math.max(0, pct))}%`;

    $("ov-distill-tiles").innerHTML = [
      makeTile("Total Loss", s.loss != null ? s.loss.toFixed(4) : "–", `KL ${s.kl != null ? s.kl.toFixed(4) : "–"} · HL ${s.hl != null ? s.hl.toFixed(4) : "–"}`, "accent"),
      makeTile("Teacher Agreement", s.agree != null ? (s.agree * 100).toFixed(1) + "%" : "–", "Argmax match (last batch)", s.agree >= 0.8 ? "ok" : ""),
      makeTile("Throughput", s.sps != null ? `${s.sps.toFixed(0)} samp/s` : "–", `Replay buffer: ${s.rb.toLocaleString()}`),
      makeTile("Value MSE", s.vmse != null ? s.vmse.toFixed(5) : "–", `Teacher prob: ${s.pT != null ? s.pT.toFixed(2) : "–"}`),
      makeTile("Learning Rate", s.lr != null ? s.lr.toExponential(2) : "–", s.resumed ? `Resumed @ iter ${s.resumed.iter}` : "Fresh run"),
      makeTile("Episodes Done", String(s.ep_done), s.ep_done ? `Wins: ${s.ep_wins} · Mean floor: ${s.ep_floor != null ? s.ep_floor.toFixed(1) : "–"}` : "In progress"),
    ].join("");

    // Teacher agreement cards
    const charBox = $("ov-distill-chars");
    const pca = s.per_char_agree || {};
    const cKeys = Object.keys(pca).sort();
    if (cKeys.length) {
      charBox.innerHTML = cKeys
        .map((ck) => {
          const v = pca[ck] * 100;
          const color = v >= 85 ? "var(--ok)" : v >= 75 ? "var(--accent-hover)" : "var(--warn)";
          return (
            `<div class="char-card">` +
            `<div class="char-name">${esc(ck)}</div>` +
            `<div class="char-val" style="color:${color}">${v.toFixed(0)}%</div>` +
            `</div>`
          );
        })
        .join("");
    } else {
      charBox.innerHTML = `<p class="empty" style="padding:8px">No per-character readings yet.</p>`;
    }
    if (s.teachers && s.teachers.length) {
      $("distill-teachers-sub").textContent =
        "Teachers: " + s.teachers.map((t) => `${t.char} (v${t.version})`).join(" · ");
    }

    const ser = d.series || {};
    const xs = ser.iters || [];
    C.renderLineChart($("chart-distill-losses"), {
      key: "distill-losses",
      title: "Distillation Losses",
      subtitle: "Total loss, policy KL, HL-Gauss value KL",
      xLabel: "Iteration",
      series: [
        { name: "Total Loss", x: xs, y: ser.loss || [] },
        { name: "Policy KL", x: xs, y: ser.kl || [] },
        { name: "HL KL", x: xs, y: ser.hl || [] },
      ],
    });
    C.renderLineChart($("chart-distill-agree"), {
      key: "distill-agree",
      title: "Overall Teacher Agreement",
      subtitle: "Student vs specialist argmax action",
      xLabel: "Iteration",
      yFmt: C.pct,
      yRange: [0, 1],
      series: [{ name: "Agreement", x: xs, y: ser.agree || [], color: "var(--ok)" }],
    });
    C.renderLineChart($("chart-distill-char-agree"), {
      key: "distill-char-agree",
      title: "Per-Character Agreement",
      subtitle: "Click legend items to isolate a character",
      xLabel: "Iteration",
      yFmt: C.pct,
      yRange: [0, 1],
      series: (d.char_keys || []).map((ck) => ({
        name: ck,
        x: xs,
        y: (ser.per_char && ser.per_char[ck]) || [],
      })),
    });
    C.renderLineChart($("chart-distill-sched"), {
      key: "distill-sched",
      title: "Throughput & Teacher Prob",
      subtitle: "Sample collection/training speed vs DAgger schedule",
      xLabel: "Iteration",
      series: [
        { name: "Samples/s", x: xs, y: ser.sps || [] },
      ],
    });

    $("ov-distill-log-name").textContent = d.display_name || d.file;
    renderLogLines($("ov-distill-tail"), d.tail || [], "", true);
  }

  function renderPpoOverviewSummary(ppo) {
    const sec = $("ov-ppo-section");
    if (!ppo || !ppo.summary) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "flex";
    const s = ppo.summary;
    const bt = s.best_train;
    $("ov-ppo-tiles").innerHTML = [
      makeTile("Run", ppo.name, s.config_summary?.model_preset ? `Model: ${s.config_summary.model_preset}` : ""),
      makeTile("Decisions", C.fmt(s.decisions), `v${s.version} · ${s.updates} updates`, "accent"),
      makeTile("Throughput", C.fmt(s.decisions_per_s), `Games/hr: ${C.fmt(s.games_per_hour)}`),
      makeTile("Finished Games", C.fmt(s.games), `Elapsed: ${(s.elapsed_s / 3600).toFixed(2)}h`),
      makeTile("Best Win Rate", bt ? C.pct(bt.win_rate) : "–", bt ? `${bt.key} (N=${bt.n})` : "No finished games yet", bt && bt.win_rate > 0.5 ? "ok" : ""),
      makeTile("Hosts Alive", s.envs_alive != null ? `${s.envs_alive}/${s.expected_hosts || "?"}` : "–", `Last tick ${fmtAge(s.age_s)}`),
    ].join("");

    C.renderLineChart($("chart-ov-ppo-wr"), {
      key: "ov-ppo-wr",
      title: "Training Win Rate vs Decisions",
      xLabel: "Decisions",
      yFmt: C.pct,
      yRange: [0, 1],
      series: (ppo.series && ppo.series.win_rate_by_decisions) || [],
    });
    const L = (ppo.series && ppo.series.learner) || {};
    C.renderLineChart($("chart-ov-ppo-loss"), {
      key: "ov-ppo-loss",
      title: "Learner Losses",
      xLabel: "Updates",
      series: [
        { name: "loss_pi", x: L.updates || [], y: L.loss_pi || [] },
        { name: "loss_v", x: L.updates || [], y: L.loss_v || [] },
        { name: "loss_win", x: L.updates || [], y: L.loss_win || [] },
      ],
    });
  }

  async function refreshOverview(force = false) {
    const ov = await apiGet(`/api/overview${force ? "?force=1" : ""}`);
    STATE.overview = ov;
    renderTopBar(ov);
    renderProcesses(ov.system);

    if (ov.settings && ov.settings.poll_interval_ms && ov.settings.poll_interval_ms !== STATE.pollMs) {
      STATE.pollMs = ov.settings.poll_interval_ms;
      restartPollTimer();
    }

    // Sync selectors on first load
    if (!STATE.initializedSelections) {
      if (ov.distill_logs && ov.distill_logs.length) STATE.selectedDistillFile = ov.distill_logs[0].file;
      if (ov.ppo_runs && ov.ppo_runs.length) {
        STATE.selectedPpoRun = ov.ppo_runs[0].name;
        STATE.ctrlRun = ov.ppo_runs[0].name;
      }
      STATE.initializedSelections = true;
    }

    // Alarms from active PPO run if any
    const ppoAlarms = (ov.active_ppo && ov.active_ppo.alarms) || [];
    renderAlarms("ov-alarms-wrap", "ov-alarms", ov.focus === "ppo" ? ppoAlarms : []);

    // If user picked a non-default distill file, fetch it
    let distillData = ov.active_distill;
    if (STATE.selectedDistillFile && (!distillData || distillData.file !== STATE.selectedDistillFile)) {
      try {
        distillData = await apiGet(`/api/distill?file=${encodeURIComponent(STATE.selectedDistillFile)}`);
      } catch {
        // Keep latest
      }
    }

    if (ov.focus === "distill") {
      renderDistillOverview(distillData, ov.distill_logs);
      renderPpoOverviewSummary(ov.active_ppo);
    } else {
      renderPpoOverviewSummary(ov.active_ppo);
      renderDistillOverview(distillData, ov.distill_logs);
    }
  }

  // ===================================================================== PPO diagnostics view

  async function refreshPpoView() {
    const runsData = await apiGet("/api/runs");
    const runs = runsData.ppo_runs || [];
    const sel = $("ppo-run-select");
    if (!runs.length) {
      sel.innerHTML = `<option value="">(no runs found)</option>`;
      $("ppo-tiles").innerHTML = `<p class="empty">No PPO runs found in runs/</p>`;
      return;
    }
    if (!STATE.selectedPpoRun || !runs.some((r) => r.name === STATE.selectedPpoRun)) {
      STATE.selectedPpoRun = runs[0].name;
    }
    sel.innerHTML = runs
      .map(
        (r) =>
          `<option value="${esc(r.name)}" ${r.name === STATE.selectedPpoRun ? "selected" : ""}>` +
          `${esc(r.name)}${r.stop_file ? " [STOP]" : ""}${r.failed ? " [FAILED]" : ""}</option>`
      )
      .join("");

    const d = await apiGet(`/api/ppo/${encodeURIComponent(STATE.selectedPpoRun)}`);
    const s = d.summary;
    const bt = s.best_train;

    // Control buttons
    const stopBtn = $("ppo-btn-stop");
    stopBtn.textContent = s.stop_file ? "Remove STOP File" : "Create STOP File";
    stopBtn.className = s.stop_file ? "btn sm active-toggle" : "btn sm danger";
    stopBtn.dataset.present = s.stop_file ? "1" : "0";

    renderAlarms("ppo-alarms-wrap", "ppo-alarms", d.alarms || []);

    const c = s.counts || {};
    $("ppo-tiles").innerHTML = [
      makeTile("Decisions", C.fmt(s.decisions), `v${s.version} · ${s.updates} updates`, "accent"),
      makeTile("Throughput", C.fmt(s.decisions_per_s), `Games/hr: ${C.fmt(s.games_per_hour)}`),
      makeTile("Games Finished", C.fmt(s.games), `Elapsed: ${(s.elapsed_s / 3600).toFixed(2)}h`),
      makeTile("Best Train Win Rate", bt ? C.pct(bt.win_rate) : "–", bt ? `${bt.key} [${C.pct(bt.lo)}, ${C.pct(bt.hi)}] N=${bt.n}` : "No wins recorded yet", bt && bt.lo > 0.5 ? "ok" : ""),
      makeTile("Checkpoint", s.checkpoint ? `${s.checkpoint.size_mb} MB` : "Missing", s.checkpoint ? `Saved ${fmtAge(s.checkpoint.age_s)}` : "Not saved yet"),
      makeTile("Abnormal (A/L/E/O)", `${c.aborted || 0}/${c.lost || 0}/${c.error || 0}/${c.overflow || 0}`, `timeouts:${c.timeouts || 0} crashes:${c.crashes || 0} errors:${s.error_count}`, (c.error || c.overflow || s.error_count) ? "warn" : ""),
    ].join("");

    const ser = d.series || {};
    const hFmt = (h) => h.toFixed(h < 10 ? 2 : 1) + "h";
    const refs = [{ y: 0.8, label: "Solo A0 80%" }, { y: 0.95, label: "Target 95%" }];

    C.renderLineChart($("chart-ppo-wr-dec"), {
      key: "ppo-wr-dec",
      title: "Training Win Rate vs Decisions",
      subtitle: "Rolling window with Wilson 95% bands",
      xLabel: "Decisions",
      yFmt: C.pct,
      yRange: [0, 1],
      refs,
      series: ser.win_rate_by_decisions || [],
    });
    C.renderLineChart($("chart-ppo-wr-hr"), {
      key: "ppo-wr-hr",
      title: "Training Win Rate vs Wall-Clock Time",
      xLabel: "Hours",
      xFmt: hFmt,
      yFmt: C.pct,
      yRange: [0, 1],
      refs,
      series: ser.win_rate_by_hours || [],
    });
    C.renderLineChart($("chart-ppo-floor"), {
      key: "ppo-floor",
      title: "Mean Final Floor vs Decisions",
      xLabel: "Decisions",
      yLabel: "Floor",
      series: ser.mean_floor_by_decisions || [],
    });
    C.renderLineChart($("chart-ppo-seat-groups"), {
      key: "ppo-seat-groups",
      title: "Training Win Rate by Seat Count (1p–4p)",
      xLabel: "Decisions",
      yFmt: C.pct,
      yRange: [0, 1],
      refs,
      series: ser.seat_group_win_rate || [],
    });
    C.renderLineChart($("chart-ppo-eval"), {
      key: "ppo-eval",
      title: "Periodic Panel Evaluation (EMA Greedy)",
      xLabel: "Version",
      yFmt: C.pct,
      yRange: [0, 1],
      refs,
      series: ser.eval_win_rate || [],
    });

    const L = ser.learner || {};
    const u = L.updates || [];
    C.renderLineChart($("chart-ppo-loss-pi"), { key: "l-pi", title: "Policy Loss", xLabel: "Updates", series: [{ name: "loss_pi", x: u, y: L.loss_pi || [] }] });
    C.renderLineChart($("chart-ppo-loss-v"), {
      key: "l-v",
      title: "Value & Win Aux Loss",
      xLabel: "Updates",
      series: [
        { name: "loss_v", x: u, y: L.loss_v || [] },
        { name: "loss_win", x: u, y: L.loss_win || [] },
      ],
    });
    C.renderLineChart($("chart-ppo-entropy"), {
      key: "l-ent",
      title: "Entropy",
      xLabel: "Updates",
      series: [
        { name: "entropy", x: u, y: L.entropy || [] },
        { name: "entropy_norm", x: u, y: L.entropy_norm || [] },
      ],
    });
    C.renderLineChart($("chart-ppo-kl"), { key: "l-kl", title: "Approx KL", xLabel: "Updates", series: [{ name: "approx_kl", x: u, y: L.approx_kl || [] }] });
    C.renderLineChart($("chart-ppo-clip"), {
      key: "l-clip",
      title: "Clip Fraction",
      xLabel: "Updates",
      yFmt: C.pct,
      refs: [{ y: 0.02, label: "2% threshold" }],
      series: [
        { name: "all epochs", x: u, y: L.clipfrac || [] },
        { name: "epoch 0 (staleness)", x: u, y: L.clipfrac_epoch0 || [] },
      ],
    });
    C.renderLineChart($("chart-ppo-ev"), { key: "l-ev", title: "Explained Variance", xLabel: "Updates", series: [{ name: "EV", x: u, y: L.explained_variance || [] }] });
    C.renderLineChart($("chart-ppo-stale"), {
      key: "l-stale",
      title: "Policy Staleness (Versions)",
      xLabel: "Updates",
      series: [
        { name: "mean", x: u, y: L.staleness_mean || [] },
        { name: "max", x: u, y: L.staleness_max || [] },
      ],
    });
    C.renderLineChart($("chart-ppo-time"), {
      key: "l-time",
      title: "Learner Step Time (s)",
      xLabel: "Updates",
      series: [
        { name: "train", x: u, y: L.time_train || [] },
        { name: "wait_s", x: u, y: L.wait_s || [] },
      ],
    });
    C.renderLineChart($("chart-ppo-lag"), {
      key: "l-lag",
      title: "Policy Lag (s)",
      xLabel: "Updates",
      series: [
        { name: "p50", x: u, y: L.lag_p50 || [] },
        { name: "p90", x: u, y: L.lag_p90 || [] },
      ],
    });
    C.renderLineChart($("chart-ppo-sps"), {
      key: "l-sps",
      title: "Learner Throughput (samples·epoch/s)",
      xLabel: "Updates",
      series: [{ name: "SPS", x: u, y: L.samples_per_s || [] }],
    });
    if ($("chart-ppo-anchor")) {
      const hasAnchor = (L.anchor_kl || []).some((v) => v != null) || (L.anchor_agree || []).some((v) => v != null);
      $("chart-ppo-anchor").style.display = hasAnchor ? "" : "none";
      if (hasAnchor) {
        C.renderLineChart($("chart-ppo-anchor"), {
          key: "l-anchor",
          title: "Solo Anchor KL & Agreement",
          xLabel: "Updates",
          series: [
            { name: "anchor_kl", x: u, y: L.anchor_kl || [] },
            { name: "anchor_agree", x: u, y: L.anchor_agree || [] },
          ],
        });
      }
    }
    if ($("chart-ppo-fight-win")) {
      const hasFw = (L.loss_fight_win || []).some((v) => v != null) || (L.fight_win_acc || []).some((v) => v != null);
      $("chart-ppo-fight-win").style.display = hasFw ? "" : "none";
      if (hasFw) {
        C.renderLineChart($("chart-ppo-fight-win"), {
          key: "l-fw",
          title: "Combat Win Aux Head",
          xLabel: "Updates",
          series: [
            { name: "loss_fight_win", x: u, y: L.loss_fight_win || [] },
            { name: "fight_win_acc", x: u, y: L.fight_win_acc || [] },
          ],
        });
      }
    }

    // Entropy by kind table
    const ebk = (d.tables && d.tables.entropy_by_kind) || [];
    $("ppo-entropy-table").innerHTML = ebk.length
      ? `<div class="table-wrap"><table><thead><tr><th>Kind</th><th class="num">Entropy</th><th class="num">Normalized</th><th class="num">Samples</th></tr></thead><tbody>` +
        ebk
          .map(
            (r) =>
              `<tr><td>${esc(r.kind)}</td><td class="num">${r.entropy != null ? r.entropy.toFixed(3) : "–"}</td>` +
              `<td class="num">${r.entropy_norm != null ? r.entropy_norm.toFixed(3) : "–"}</td><td class="num">${r.samples ?? "–"}</td></tr>`
          )
          .join("") +
        `</tbody></table></div>`
      : `<p class="empty">No learner updates recorded yet.</p>`;

    const T = ser.throughput || {};
    const th = T.hours || [];
    C.renderLineChart($("chart-ppo-dps"), { key: "t-dps", title: "Decisions / Second", xLabel: "Hours", xFmt: hFmt, series: [{ name: "dec/s", x: th, y: T.decisions_per_s || [] }] });
    C.renderLineChart($("chart-ppo-gph"), { key: "t-gph", title: "Games / Hour", xLabel: "Hours", xFmt: hFmt, series: [{ name: "games/hr", x: th, y: T.games_per_hour || [] }] });
    C.renderLineChart($("chart-ppo-bp"), {
      key: "t-bp",
      title: "Backpressure & Backlog",
      xLabel: "Hours",
      xFmt: hFmt,
      series: [
        { name: "throttled_frac", x: th, y: T.throttled_frac || [] },
        { name: "backlog / (10s prod)", x: th, y: T.backlog_ratio || [] },
      ],
    });
    const lat = ser.latency || {};
    const lh = lat.hours || [];
    C.renderLineChart($("chart-ppo-lat"), {
      key: "t-lat",
      title: "Actor & Host Latency (ms)",
      xLabel: "Hours",
      xFmt: hFmt,
      series: [
        { name: "infer p50", x: lh, y: lat.infer_ms_p50 || [] },
        { name: "infer p99", x: lh, y: lat.infer_ms_p99 || [] },
        { name: "host p50", x: lh, y: lat.host_latency_ms_p50 || [] },
        { name: "host p99", x: lh, y: lat.host_latency_ms_p99 || [] },
        { name: "actor p99", x: lh, y: lat.actor_latency_ms_p99 || [] },
      ],
    });
    const st = ser.stage_us || [];
    C.renderBarChart($("chart-ppo-stage"), {
      title: "Actor Per-Decision Stage Cost (latest)",
      subtitle: `Python total: ${(ser.stage_python_us || 0).toFixed(1)} µs/decision`,
      labels: st.map((i) => i.stage),
      values: st.map((i) => i.us),
      horizontal: true,
      unit: " µs",
      fmt: (v) => v.toFixed(1),
    });
    const G = ser.gpu || {};
    C.renderLineChart($("chart-ppo-gpu"), {
      key: "t-gpu",
      title: "GPU Utilization",
      xLabel: "Hours",
      xFmt: hFmt,
      yFmt: C.pct,
      yRange: [0, 1],
      series: [{ name: "GPU Util", x: G.hours || [], y: G.util || [] }],
    });

    // Outcomes table
    const outs = (d.tables && d.tables.outcomes) || [];
    $("ppo-outcomes-table").innerHTML = outs.length
      ? `<div class="table-wrap"><table><thead><tr><th>Lineup|Asc</th><th class="num">Window N</th><th class="num">Wins</th><th class="num">Win Rate</th><th>Wilson 95%</th><th class="num">Mean Floor</th><th class="num">Total Finished</th><th>Failures</th></tr></thead><tbody>` +
        outs
          .map(
            (r) =>
              `<tr><td class="mono">${esc(r.key)}</td><td class="num">${r.n}</td><td class="num">${r.wins}</td>` +
              `<td class="num">${C.pct(r.win_rate)}</td><td class="mono">[${C.pct(r.lo)}, ${C.pct(r.hi)}]</td>` +
              `<td class="num">${r.mean_floor != null ? r.mean_floor.toFixed(1) : "–"}</td><td class="num">${r.total_finished}</td>` +
              `<td class="mono">${esc(Object.entries(r.failures || {}).map(([k, v]) => `${k}:${v}`).join(", ") || "0")}</td></tr>`
          )
          .join("") +
        `</tbody></table></div>`
      : `<p class="empty">No outcomes yet.</p>`;

    // Sampling table
    const smeta = (d.tables && d.tables.sampling_meta) || {};
    $("ppo-sampling-meta").textContent = smeta.version != null
      ? `Active sampling version v${smeta.version} (${smeta.source || ""})`
      : "No active sampling metadata reported yet.";
    const srows = (d.tables && d.tables.sampling) || [];
    $("ppo-sampling-table").innerHTML = srows.length
      ? `<div class="table-wrap"><table><thead><tr><th>Lineup|Asc</th><th class="num">Target Weight</th><th class="num">Decision Share</th><th class="num">Win Rate</th><th class="num">Finished</th></tr></thead><tbody>` +
        srows
          .map(
            (r) =>
              `<tr><td class="mono">${esc(r.key)}</td><td class="num">${r.target_weight != null ? C.pct(r.target_weight) : "removed"}</td>` +
              `<td class="num">${C.pct(r.decision_share)}</td><td class="num">${C.pct(r.win_rate)}</td><td class="num">${r.total_finished}</td></tr>`
          )
          .join("") +
        `</tbody></table></div>`
      : `<p class="empty">No sampling rows yet.</p>`;

    // Death analysis
    const deaths = (d.tables && d.tables.deaths) || [];
    const dg = $("ppo-deaths-grid");
    dg.innerHTML = "";
    if (!deaths.length) {
      dg.innerHTML = `<div class="card"><p class="empty">No death floor data yet.</p></div>`;
    } else {
      deaths.slice(0, 6).forEach((item) => {
        const card = document.createElement("div");
        card.className = "card";
        const lo = item.floors[0].floor;
        const hi = item.floors[item.floors.length - 1].floor;
        const fmap = Object.fromEntries(item.floors.map((f) => [f.floor, f.count]));
        const labels = [], vals = [];
        for (let f = lo; f <= hi; f++) {
          labels.push(String(f));
          vals.push(fmap[f] || 0);
        }
        C.renderBarChart(card, {
          title: `Death Floors: ${item.key}`,
          subtitle: `${item.total} losses in window`,
          labels,
          values: vals,
          fmt: (v) => String(Math.round(v)),
        });
        if (item.top_killers && item.top_killers.length) {
          const tbl = document.createElement("div");
          tbl.style.marginTop = "10px";
          tbl.innerHTML =
            `<div class="table-wrap"><table><thead><tr><th>Top Killer</th><th class="num">Losses</th></tr></thead><tbody>` +
            item.top_killers
              .slice(0, 6)
              .map((k) => `<tr><td>${esc(k.enemy)}</td><td class="num">${k.count}</td></tr>`)
              .join("") +
            `</tbody></table></div>`;
          card.appendChild(tbl);
        }
        dg.appendChild(card);
      });
    }

    // Events table
    const evs = (d.tables && d.tables.events) || [];
    $("ppo-events-table").innerHTML = evs.length
      ? `<div class="table-wrap" style="max-height:260px;overflow-y:auto"><table><thead><tr><th>Elapsed</th><th>Event</th><th>Details</th></tr></thead><tbody>` +
        evs
          .map(
            (e) =>
              `<tr><td class="mono">${e.elapsed_h.toFixed(3)}h</td><td><span class="badge">${esc(e.what)}</span></td>` +
              `<td class="mono" style="font-size:11px;max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(JSON.stringify(e.detail))}">${esc(JSON.stringify(e.detail))}</td></tr>`
          )
          .join("") +
        `</tbody></table></div>`
      : `<p class="empty">No events recorded.</p>`;

    // Errors box
    const errs = (d.tables && d.tables.errors) || [];
    const ebox = $("ppo-errors-box");
    if (!errs.length) {
      ebox.textContent = "(no errors in errors.jsonl)";
    } else {
      renderLogLines(
        ebox,
        errs.map((e) => (typeof e === "string" ? e : JSON.stringify(e))),
        "",
        false
      );
    }
  }

  // ===================================================================== logs view

  async function refreshLogsView() {
    const data = await apiGet("/api/logs");
    const logs = data.logs || [];
    const sel = $("log-file-select");
    if (!logs.length) {
      sel.innerHTML = `<option value="">(no logs found)</option>`;
      $("log-viewer").textContent = "No log files found under runs/.";
      return;
    }
    if (!STATE.selectedLogFile || !logs.some((l) => l.file === STATE.selectedLogFile)) {
      STATE.selectedLogFile = logs[0].file;
    }
    sel.innerHTML = logs
      .map(
        (l) =>
          `<option value="${esc(l.file)}" ${l.file === STATE.selectedLogFile ? "selected" : ""}>` +
          `[${l.category.toUpperCase()}] ${esc(l.display_name)} (${fmtBytes(l.size_bytes)}, ${fmtAge(l.age_s)})</option>`
      )
      .join("");

    const nLines = Number($("log-lines-select").value) || 250;
    const tail = await apiGet(`/api/logs/tail?file=${encodeURIComponent(STATE.selectedLogFile)}&lines=${nLines}`);
    STATE._lastLogLines = tail.lines || [];
    $("log-meta").textContent = `${tail.display_name} · ${fmtBytes(tail.size_bytes)} · updated ${fmtAge(tail.age_s)} · showing last ${tail.lines.length} lines`;
    renderLogLines($("log-viewer"), tail.lines || [], $("log-filter").value, $("log-autoscroll").checked);
    STATE.logLoadedOnce = true;
  }

  // ===================================================================== config & launch view

  function fieldInput(id, label, val, type = "text", step = "", path = "") {
    const v = val === null || val === undefined ? "" : val;
    const stepAttr = step ? `step="${step}"` : "";
    return (
      `<div class="field"><label for="${id}">${esc(label)}</label>` +
      `<input id="${id}" data-cfg-path="${esc(path)}" type="${type}" ${stepAttr} value="${esc(v)}"></div>`
    );
  }

  function fieldSelect(id, label, val, options, path) {
    const opts = options
      .map((o) => `<option value="${esc(o)}" ${String(val) === String(o) ? "selected" : ""}>${esc(o)}</option>`)
      .join("");
    return `<div class="field"><label for="${id}">${esc(label)}</label><select id="${id}" data-cfg-path="${esc(path)}">${opts}</select></div>`;
  }

  function getPath(obj, path) {
    return path.split(".").reduce((acc, k) => (acc && typeof acc === "object" ? acc[k] : undefined), obj);
  }

  function setPath(obj, path, value) {
    const parts = path.split(".");
    let cur = obj;
    for (let i = 0; i < parts.length - 1; i++) {
      const k = parts[i];
      if (!cur[k] || typeof cur[k] !== "object") cur[k] = {};
      cur = cur[k];
    }
    cur[parts[parts.length - 1]] = value;
  }

  function renderCfgVisualForm() {
    const d = STATE.cfgData;
    if (!d) return;

    $("cfg-sec-run").innerHTML = [
      fieldInput("cf-run-name", "run_name", d.run_name, "text", "", "run_name"),
      fieldSelect("cf-topo", "topology", d.topology, ["threads", "processes"], "topology"),
      fieldInput("cf-seed", "seed", d.seed, "number", "1", "seed"),
      fieldInput("cf-dur", "duration_s (blank=none)", d.duration_s, "number", "1", "duration_s"),
      fieldInput("cf-maxu", "max_updates (blank=none)", d.max_updates, "number", "1", "max_updates"),
      fieldInput("cf-metrics-i", "metrics_interval_s", d.metrics_interval_s, "number", "1", "metrics_interval_s"),
    ].join("");

    $("cfg-sec-model").innerHTML = [
      fieldSelect("cf-preset", "model.preset", getPath(d, "model.preset"), ["2.5m", "4m", "19m"], "model.preset"),
      fieldInput("cf-vbins", "value_bins", getPath(d, "model.value_bins"), "number", "1", "model.value_bins"),
      fieldInput("cf-vmin", "value_vmin", getPath(d, "model.value_vmin"), "number", "any", "model.value_vmin"),
      fieldInput("cf-vmax", "value_vmax", getPath(d, "model.value_vmax"), "number", "any", "model.value_vmax"),
      fieldInput("cf-vsigma", "value_sigma", getPath(d, "model.value_sigma"), "number", "any", "model.value_sigma"),
      fieldInput("cf-planslots", "plan_slots", getPath(d, "model.plan_slots") ?? 0, "number", "1", "model.plan_slots"),
    ].join("");

    $("cfg-sec-model-toggles").innerHTML = MODEL_TOGGLES.map(
      ([k, lbl]) =>
        `<label class="toggle-item"><input type="checkbox" data-cfg-bool="model.${k}" ${getPath(d, "model." + k) ? "checked" : ""}> ${esc(lbl)}</label>`
    ).join("");

    $("cfg-sec-ppo").innerHTML = [
      fieldInput("cf-lr", "lr", getPath(d, "ppo.lr"), "number", "any", "ppo.lr"),
      fieldSelect("cf-lrsch", "lr_schedule", getPath(d, "ppo.lr_schedule") || "constant", ["constant", "linear", "cosine"], "ppo.lr_schedule"),
      fieldInput("cf-mb", "minibatch", getPath(d, "ppo.minibatch"), "number", "1", "ppo.minibatch"),
      fieldInput("cf-microb", "micro_batch", getPath(d, "ppo.micro_batch"), "number", "1", "ppo.micro_batch"),
      fieldInput("cf-microt", "micro_tokens", getPath(d, "ppo.micro_tokens"), "number", "1", "ppo.micro_tokens"),
      fieldInput("cf-clip", "clip", getPath(d, "ppo.clip"), "number", "any", "ppo.clip"),
      fieldInput("cf-ent", "ent_coef", getPath(d, "ppo.ent_coef"), "number", "any", "ppo.ent_coef"),
      fieldInput("cf-vf", "vf_coef", getPath(d, "ppo.vf_coef"), "number", "any", "ppo.vf_coef"),
      fieldInput("cf-kl-tgt", "kl_lr_target", getPath(d, "ppo.kl_lr_target"), "number", "any", "ppo.kl_lr_target"),
      fieldInput("cf-tkl", "target_kl", getPath(d, "ppo.target_kl"), "number", "any", "ppo.target_kl"),
      fieldInput("cf-ema", "ema_decay", getPath(d, "ppo.ema_decay"), "number", "any", "ppo.ema_decay"),
      fieldInput("cf-ctemp", "combat_temperature", getPath(d, "ppo.combat_temperature"), "number", "any", "ppo.combat_temperature"),
      fieldInput("cf-wd", "weight_decay", getPath(d, "ppo.weight_decay"), "number", "any", "ppo.weight_decay"),
      fieldInput("cf-gclip", "grad_clip", getPath(d, "ppo.grad_clip"), "number", "any", "ppo.grad_clip"),
      fieldInput("cf-sfade", "shaping_fade_updates", getPath(d, "ppo.shaping_fade_updates"), "number", "1", "ppo.shaping_fade_updates"),
      fieldInput("cf-send", "shaping_end_scale", getPath(d, "ppo.shaping_end_scale"), "number", "any", "ppo.shaping_end_scale"),
    ].join("");

    $("cfg-sec-rewards").innerHTML = [
      fieldInput("cf-rw-fl", "floor", getPath(d, "rewards.floor"), "number", "any", "rewards.floor"),
      fieldInput("cf-rw-el", "elite", getPath(d, "rewards.elite"), "number", "any", "rewards.elite"),
      fieldInput("cf-rw-bo", "boss", getPath(d, "rewards.boss"), "number", "any", "rewards.boss"),
      fieldInput("cf-rw-win", "win", getPath(d, "rewards.win"), "number", "any", "rewards.win"),
      fieldInput("cf-rw-dth", "death", getPath(d, "rewards.death"), "number", "any", "rewards.death"),
      fieldInput("cf-rw-hp", "hp_coef", getPath(d, "rewards.hp_coef"), "number", "any", "rewards.hp_coef"),
    ].join("");

    $("cfg-sec-actor").innerHTML = [
      fieldInput("cf-act-n", "actor.actors", getPath(d, "actor.actors"), "number", "1", "actor.actors"),
      fieldInput("cf-act-rf", "actor.reset_flags", getPath(d, "actor.reset_flags"), "number", "1", "actor.reset_flags"),
      fieldInput("cf-act-mb", "actor.max_batch", getPath(d, "actor.max_batch"), "number", "1", "actor.max_batch"),
      fieldInput("cf-act-mw", "actor.max_wait_ms", getPath(d, "actor.max_wait_ms"), "number", "any", "actor.max_wait_ms"),
      fieldInput("cf-act-temp", "actor.temperature", getPath(d, "actor.temperature"), "number", "any", "actor.temperature"),
      fieldInput("cf-hst-env", "hosts.envs_per_actor", getPath(d, "hosts.envs_per_actor"), "number", "1", "hosts.envs_per_actor"),
      fieldInput("cf-hst-rc", "hosts.real_config", getPath(d, "hosts.real_config"), "text", "", "hosts.real_config"),
      fieldSelect("cf-hst-tr", "hosts.transport", getPath(d, "hosts.transport") || "stdio", ["stdio", "pipe"], "hosts.transport"),
    ].join("");

    $("cfg-sec-learner").innerHTML = [
      fieldInput("cf-lrn-dev", "learner.device", getPath(d, "learner.device"), "text", "", "learner.device"),
      fieldInput("cf-lrn-it", "iteration_samples", getPath(d, "learner.iteration_samples"), "number", "1", "learner.iteration_samples"),
      fieldInput("cf-lrn-st", "max_staleness", getPath(d, "learner.max_staleness"), "number", "1", "learner.max_staleness"),
      fieldInput("cf-lrn-ck", "checkpoint_interval_s", getPath(d, "learner.checkpoint_interval_s"), "number", "1", "learner.checkpoint_interval_s"),
      fieldInput("cf-lrn-ms", "milestone_every_updates", getPath(d, "learner.milestone_every_updates"), "number", "1", "learner.milestone_every_updates"),
      fieldSelect("cf-lrn-bp", "backpressure", getPath(d, "learner.backpressure") || "throttle", ["throttle", "drop_oldest", "none"], "learner.backpressure"),
      fieldSelect("cf-lrn-aw", "acting_weights", getPath(d, "learner.acting_weights") || "online", ["online", "ema"], "learner.acting_weights"),
      fieldInput("cf-lrn-ckp", "confident_keep", getPath(d, "learner.confident_keep"), "number", "any", "learner.confident_keep"),
    ].join("");

    $("cfg-sec-learner-toggles").innerHTML = LEARNER_TOGGLES.map(
      ([k, lbl]) =>
        `<label class="toggle-item"><input type="checkbox" data-cfg-bool="learner.${k}" ${getPath(d, "learner." + k) ? "checked" : ""}> ${esc(lbl)}</label>`
    ).join("");
  }

  function collectCfgFromVisual() {
    if (!STATE.cfgData) return null;
    const d = JSON.parse(JSON.stringify(STATE.cfgData));
    document.querySelectorAll("[data-cfg-path]").forEach((el) => {
      const path = el.dataset.cfgPath;
      if (el.tagName === "SELECT") {
        setPath(d, path, el.value);
      } else if (el.type === "number") {
        if (el.value === "") setPath(d, path, null);
        else setPath(d, path, Number(el.value));
      } else {
        setPath(d, path, el.value);
      }
    });
    document.querySelectorAll("[data-cfg-bool]").forEach((el) => {
      setPath(d, el.dataset.cfgBool, Boolean(el.checked));
    });
    STATE.cfgData = d;
    return d;
  }

  async function initConfigView() {
    const cfgs = await apiGet("/api/configs");
    const runs = cfgs.run_configs || [];
    const sel = $("cfg-file-select");
    const dlSel = $("dl-config");

    sel.innerHTML = runs.map((c) => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join("");
    dlSel.innerHTML =
      `<option value="">(none - default)</option>` +
      runs.map((c) => `<option value="${esc(c.name)}" ${c.name === "coop_multichar_v2.json" ? "selected" : ""}>${esc(c.name)}</option>`).join("");

    if (!STATE.selectedCfgName && runs.length) {
      const preferred = runs.find((r) => r.name === "coop_multichar_v2.json") || runs[0];
      STATE.selectedCfgName = preferred.name;
    }
    if (STATE.selectedCfgName) {
      sel.value = STATE.selectedCfgName;
      await loadConfigFile(STATE.selectedCfgName);
    }

    // Populate control run dropdown
    const rd = await apiGet("/api/runs");
    const ppoRuns = rd.ppo_runs || [];
    const ctrlSel = $("ctrl-run-select");
    ctrlSel.innerHTML = ppoRuns.map((r) => `<option value="${esc(r.name)}">${esc(r.name)}</option>`).join("");
    if (ppoRuns.length) {
      if (!STATE.ctrlRun || !ppoRuns.some((r) => r.name === STATE.ctrlRun)) STATE.ctrlRun = ppoRuns[0].name;
      ctrlSel.value = STATE.ctrlRun;
      await loadSampling(STATE.ctrlRun);
    }

    updateDistillCmdPreview();
    STATE.cfgLoadedOnce = true;
  }

  async function loadConfigFile(name) {
    if (!name) return;
    const res = await apiGet(`/api/configs/read?name=${encodeURIComponent(name)}`);
    STATE.selectedCfgName = res.name;
    STATE.cfgData = res.data;
    $("cfg-save-as").value = res.name;
    renderCfgVisualForm();
    $("cfg-raw-textarea").value = JSON.stringify(res.data, null, 2);
  }

  function updateDistillCmdPreview() {
    const parts = ["python -u scripts/distill_multichar.py"];
    const out = $("dl-out").value.trim();
    if (out) parts.push(`--out ${out}`);
    const cfg = $("dl-config").value.trim();
    if (cfg) parts.push(`--config configs/runs/${cfg}`);
    const map = [
      ["dl-chars", "--chars"],
      ["dl-asc", "--ascension"],
      ["dl-hosts", "--hosts"],
      ["dl-iters", "--iters"],
      ["dl-batch", "--batch-size"],
      ["dl-collect", "--collect-size"],
      ["dl-grad-steps", "--grad-steps"],
      ["dl-replay", "--replay-per-char"],
      ["dl-lr", "--lr"],
      ["dl-min-lr", "--min-lr"],
      ["dl-warmup", "--warmup"],
      ["dl-ema", "--ema-decay"],
      ["dl-pt", "--teacher-prob"],
      ["dl-pt-end", "--teacher-prob-end"],
      ["dl-log-every", "--log-every"],
      ["dl-save-every", "--save-every"],
    ];
    for (const [id, flag] of map) {
      const v = $(id).value.trim();
      if (v !== "") parts.push(`${flag} ${v}`);
    }
    if ($("dl-resume").checked) parts.push("--resume");
    const prefix = $("dl-gpulock").checked ? "SPIRE_GPU_LOCK=1 " : "";
    $("dl-cmd-preview").textContent = prefix + parts.join(" ");
  }

  // ===================================================================== sampling editor

  async function loadSampling(runName) {
    if (!runName) return;
    const res = await apiGet(`/api/sampling?run=${encodeURIComponent(runName)}`);
    STATE.samplingData = JSON.parse(JSON.stringify(res.data || { lineups: [], ascensions: [[10, 1.0]] }));
    renderSamplingTables();

    const ppo = await apiGet(`/api/ppo/${encodeURIComponent(runName)}`).catch(() => null);
    if (ppo && ppo.summary) {
      const s = ppo.summary;
      $("ctrl-flags-info").innerHTML =
        `STOP file: <span class="badge ${s.stop_file ? "bad" : "ok"}">${s.stop_file ? "PRESENT" : "absent"}</span> &nbsp; ` +
        `KICK_RELEASE: <span class="badge ${s.kick_release_file ? "warn" : ""}">${s.kick_release_file ? "PRESENT" : "absent"}</span>`;
      $("ctrl-btn-stop").textContent = s.stop_file ? "Remove STOP" : "Create STOP";
      $("ctrl-btn-stop").dataset.present = s.stop_file ? "1" : "0";
      $("ctrl-btn-kick").textContent = s.kick_release_file ? "Remove KICK_RELEASE" : "Create KICK_RELEASE";
      $("ctrl-btn-kick").dataset.present = s.kick_release_file ? "1" : "0";
    }
  }

  function renderSamplingTables() {
    const d = STATE.samplingData;
    if (!d) return;
    const lineups = d.lineups || [];
    const lSum = lineups.reduce((a, r) => a + (Number(r[1]) || 0), 0) || 1;
    $("samp-lineups-body").innerHTML = lineups
      .map((r, i) => {
        const share = ((Number(r[1]) || 0) / lSum) * 100;
        return (
          `<tr>` +
          `<td><input type="text" data-sl-name="${i}" value="${esc(r[0])}" style="width:100%;min-width:140px"></td>` +
          `<td class="num"><input type="number" step="any" min="0.0001" data-sl-w="${i}" value="${esc(r[1])}" style="width:82px;text-align:right"></td>` +
          `<td class="mono"><span class="share-bar" style="width:${Math.min(70, share * 1.6)}px"></span>${share.toFixed(1)}%</td>` +
          `<td><button class="btn sm danger" data-sl-del="${i}">×</button></td>` +
          `</tr>`
        );
      })
      .join("");

    const ascs = d.ascensions || [];
    const aSum = ascs.reduce((a, r) => a + (Number(r[1]) || 0), 0) || 1;
    $("samp-asc-body").innerHTML = ascs
      .map((r, i) => {
        const share = ((Number(r[1]) || 0) / aSum) * 100;
        return (
          `<tr>` +
          `<td><input type="number" min="0" max="20" data-sa-asc="${i}" value="${esc(r[0])}" style="width:72px"></td>` +
          `<td class="num"><input type="number" step="any" min="0.0001" data-sa-w="${i}" value="${esc(r[1])}" style="width:82px;text-align:right"></td>` +
          `<td class="mono"><span class="share-bar" style="width:${Math.min(70, share * 0.8)}px"></span>${share.toFixed(1)}%</td>` +
          `<td><button class="btn sm danger" data-sa-del="${i}">×</button></td>` +
          `</tr>`
        );
      })
      .join("");

    document.querySelectorAll("[data-sl-name]").forEach((el) =>
      el.addEventListener("input", () => {
        STATE.samplingData.lineups[Number(el.dataset.slName)][0] = el.value;
      })
    );
    document.querySelectorAll("[data-sl-w]").forEach((el) =>
      el.addEventListener("input", () => {
        STATE.samplingData.lineups[Number(el.dataset.slW)][1] = Number(el.value);
      })
    );
    document.querySelectorAll("[data-sl-del]").forEach((btn) =>
      btn.addEventListener("click", () => {
        STATE.samplingData.lineups.splice(Number(btn.dataset.slDel), 1);
        renderSamplingTables();
      })
    );
    document.querySelectorAll("[data-sa-asc]").forEach((el) =>
      el.addEventListener("input", () => {
        STATE.samplingData.ascensions[Number(el.dataset.saAsc)][0] = Number(el.value);
      })
    );
    document.querySelectorAll("[data-sa-w]").forEach((el) =>
      el.addEventListener("input", () => {
        STATE.samplingData.ascensions[Number(el.dataset.saW)][1] = Number(el.value);
      })
    );
    document.querySelectorAll("[data-sa-del]").forEach((btn) =>
      btn.addEventListener("click", () => {
        STATE.samplingData.ascensions.splice(Number(btn.dataset.saDel), 1);
        renderSamplingTables();
      })
    );
  }

  // ===================================================================== artifacts view

  function renderCheckpointsTable() {
    const q = $("ckpt-search").value.trim().toLowerCase();
    const rows = STATE.checkpointsCache.filter((r) => !q || r.path.toLowerCase().includes(q));
    $("ckpt-count-sub").textContent = `${rows.length} of ${STATE.checkpointsCache.length} checkpoint(s)`;
    $("ckpt-table").innerHTML = rows.length
      ? `<div class="table-wrap"><table><thead><tr><th>Path</th><th class="num">Size</th><th>Modified</th><th>Age</th></tr></thead><tbody>` +
        rows
          .map(
            (r) =>
              `<tr><td class="mono">${esc(r.path)}</td><td class="num">${r.size_mb.toFixed(1)} MB</td>` +
              `<td class="mono">${esc(fmtTime(r.mtime))}</td><td class="mono">${fmtAge(r.age_s)}</td></tr>`
          )
          .join("") +
        `</tbody></table></div>`
      : `<p class="empty">No matching checkpoints.</p>`;
  }

  async function refreshArtifactsView() {
    const data = await apiGet("/api/checkpoints");
    STATE.checkpointsCache = data.checkpoints || [];
    STATE.evaluationsCache = data.evaluations || [];
    renderCheckpointsTable();

    const ec = $("evals-container");
    if (!STATE.evaluationsCache.length) {
      ec.innerHTML = `<p class="empty">No evaluation result JSON files found.</p>`;
      return;
    }
    const baseEval = STATE.evaluationsCache.find(
      (ev) => ev.format === "coop_baseline" && String(ev.label || "").includes("baseline")
    );
    ec.innerHTML = STATE.evaluationsCache
      .map((ev) => {
        const isBase = baseEval && ev.file === baseEval.file;
        const grpBadges = ev.groups
          ? Object.entries(ev.groups)
              .map(([g, wr]) => {
                let dTxt = "";
                if (baseEval && !isBase && baseEval.groups && baseEval.groups[g] != null) {
                  const dpp = (Number(wr) - Number(baseEval.groups[g])) * 100;
                  dTxt = ` (${dpp >= 0 ? "+" : ""}${dpp.toFixed(1)} pp)`;
                }
                return `<span class="badge">${esc(g)} ${C.pct(wr)}${esc(dTxt)}</span>`;
              })
              .join(" ")
          : "";
        const dbBadge =
          ev.act3_double_boss_losses != null && ev.act3_double_boss_losses > 0
            ? `<span class="badge">A3 f45-46: ${ev.act3_double_boss_losses}</span>`
            : "";
        const fwBadge =
          ev.fight_win_calibration && ev.fight_win_calibration.delta != null
            ? `<span class="badge">FW cal: ${(ev.fight_win_calibration.delta * 100 >= 0 ? "+" : "")}${(ev.fight_win_calibration.delta * 100).toFixed(1)} pp</span>`
            : "";
        return `
      <div style="border:1px solid var(--border);border-radius:8px;padding:12px;background:var(--bg-well)">
        <div class="card-header" style="margin-bottom:8px">
          <div>
            <h3 style="font-size:13.5px">${esc(ev.label)}${ev.version != null ? " (v" + ev.version + ")" : ""}</h3>
            <p class="sub">${esc(ev.file)}${ev.model ? " · " + esc(ev.model) : ""}${ev.ascension != null ? " · A" + ev.ascension : ""}</p>
          </div>
          <span class="badge">${esc(ev.format)}</span>
        </div>
        ${grpBadges || dbBadge || fwBadge ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px">${grpBadges} ${dbBadge} ${fwBadge}</div>` : ""}
        <div class="table-wrap"><table>
          <thead><tr><th>Party</th><th class="num">Games</th><th class="num">Wins</th><th class="num">Win Rate</th><th>Wilson 95%</th><th class="num">Avg Floor</th><th class="num">Dec/s</th></tr></thead>
          <tbody>
            ${(ev.rows || [])
              .map(
                (r) =>
                  `<tr><td class="mono">${esc(r.party)}</td><td class="num">${r.games}</td><td class="num">${r.wins}</td>` +
                  `<td class="num">${C.pct(r.win_rate)}</td><td class="mono">[${C.pct(r.lo)}, ${C.pct(r.hi)}]</td>` +
                  `<td class="num">${r.avg_floor != null ? Number(r.avg_floor).toFixed(1) : "–"}</td>` +
                  `<td class="num">${r.dec_per_s != null ? Number(r.dec_per_s).toFixed(1) : "–"}</td></tr>`
              )
              .join("")}
          </tbody>
        </table></div>
      </div>`;
      })
      .join("");
    STATE.artifactsLoadedOnce = true;
  }

  // ===================================================================== settings view

  async function refreshSettingsView() {
    const s = await apiGet("/api/settings");
    $("set-exec-mode").value = s.execution_mode || "wsl";
    $("set-poll-ms").value = s.poll_interval_ms || 3000;
    $("set-wsl-python").value = s.wsl_python || "";
    $("set-wsl-distro").value = s.wsl_distro || "";
    STATE.pollMs = s.poll_interval_ms || 3000;
    STATE.settingsLoadedOnce = true;
  }

  // ===================================================================== polling

  async function refreshCurrentView(force = false) {
    try {
      // Always keep top status bar fresh on overview or force
      if (STATE.view === "overview" || force || !STATE.overview) {
        await refreshOverview(force);
      }
      if (STATE.view === "ppo") await refreshPpoView();
      else if (STATE.view === "logs") await refreshLogsView();
      else if (STATE.view === "config" && !STATE.cfgLoadedOnce) await initConfigView();
      else if (STATE.view === "artifacts" && (force || !STATE.artifactsLoadedOnce)) await refreshArtifactsView();
      else if (STATE.view === "settings" && !STATE.settingsLoadedOnce) await refreshSettingsView();
    } catch (err) {
      $("global-status").className = "status-pill bad";
      $("global-status-text").textContent = "Error";
      console.error("Dashboard refresh error:", err);
    }
  }

  function restartPollTimer() {
    if (STATE.timer) clearInterval(STATE.timer);
    if (!STATE.autoRefresh) return;
    STATE.timer = setInterval(() => {
      if (document.hidden) return;
      if (STATE.view === "config" || STATE.view === "settings" || STATE.view === "artifacts") return;
      refreshCurrentView(false);
    }, STATE.pollMs);
  }

  // ===================================================================== event bindings

  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.view))
    );
    document.querySelectorAll("[data-jump]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.jump))
    );
    document.querySelectorAll(".tab-btn").forEach((b) =>
      b.addEventListener("click", () => switchSubtab(b.dataset.subtab))
    );

    $("btn-refresh").addEventListener("click", () => refreshCurrentView(true));
    $("btn-autorefresh").addEventListener("click", () => {
      STATE.autoRefresh = !STATE.autoRefresh;
      const btn = $("btn-autorefresh");
      btn.textContent = STATE.autoRefresh ? "Auto: ON" : "Auto: OFF";
      btn.classList.toggle("active-toggle", STATE.autoRefresh);
      restartPollTimer();
    });
    $("btn-theme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });

    $("ov-distill-select").addEventListener("change", (e) => {
      STATE.selectedDistillFile = e.target.value;
      refreshOverview(false);
    });
    $("ppo-run-select").addEventListener("change", (e) => {
      STATE.selectedPpoRun = e.target.value;
      refreshPpoView();
    });
    $("ppo-btn-stop").addEventListener("click", () => {
      const run = STATE.selectedPpoRun;
      if (!run) return;
      const isPresent = $("ppo-btn-stop").dataset.present === "1";
      const action = isPresent ? "Remove STOP file from" : "Create STOP file for";
      confirmModal(`${action} ${run}?`, isPresent ? "Removes the STOP flag so the run can start again." : "Signals spire.train to save a final checkpoint and exit cleanly.", isPresent ? "Remove STOP" : "Create STOP", async () => {
        await apiPost("/api/control/stop-file", { run, present: !isPresent });
        toast(`${isPresent ? "Removed" : "Created"} STOP file for ${run}`, "ok");
        refreshPpoView();
      });
    });

    // Logs
    $("log-file-select").addEventListener("change", (e) => {
      STATE.selectedLogFile = e.target.value;
      refreshLogsView();
    });
    $("log-lines-select").addEventListener("change", () => refreshLogsView());
    $("log-filter").addEventListener("input", () => {
      renderLogLines($("log-viewer"), STATE._lastLogLines || [], $("log-filter").value, false);
    });
    $("log-btn-reload").addEventListener("click", () => refreshLogsView());
    $("log-btn-copy").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(($("log-viewer").textContent || "").trim());
        toast("Copied log output to clipboard.", "ok");
      } catch {
        toast("Clipboard copy unavailable.", "warn");
      }
    });

    // Config editor
    $("cfg-btn-load").addEventListener("click", async () => {
      const name = $("cfg-file-select").value;
      try {
        await loadConfigFile(name);
        toast(`Loaded ${name}`, "ok");
      } catch (err) {
        toast(err.message, "bad");
      }
    });
    $("cfg-btn-mode").addEventListener("click", () => {
      if (!STATE.cfgRawMode) {
        const d = collectCfgFromVisual();
        $("cfg-raw-textarea").value = JSON.stringify(d, null, 2);
        $("cfg-visual-editor").style.display = "none";
        $("cfg-raw-editor").style.display = "block";
        $("cfg-btn-mode").textContent = "Visual Form";
        STATE.cfgRawMode = true;
      } else {
        try {
          STATE.cfgData = JSON.parse($("cfg-raw-textarea").value);
          renderCfgVisualForm();
          $("cfg-raw-editor").style.display = "none";
          $("cfg-visual-editor").style.display = "flex";
          $("cfg-btn-mode").textContent = "Raw JSON";
          STATE.cfgRawMode = false;
        } catch (err) {
          toast("Invalid JSON: " + err.message, "bad");
        }
      }
    });
    $("cfg-btn-save").addEventListener("click", async () => {
      const name = $("cfg-save-as").value.trim();
      let payload;
      try {
        payload = STATE.cfgRawMode ? JSON.parse($("cfg-raw-textarea").value) : collectCfgFromVisual();
      } catch (err) {
        toast("Invalid JSON: " + err.message, "bad");
        return;
      }
      try {
        await apiPost("/api/configs/save", { name, data: payload });
        STATE.selectedCfgName = name;
        toast(`Saved config ${name}`, "ok");
        STATE.cfgLoadedOnce = false;
        await initConfigView();
      } catch (err) {
        toast("Save failed: " + err.message, "bad");
      }
    });

    // Launch PPO
    $("btn-launch-ppo").addEventListener("click", () => {
      const config = $("cfg-file-select").value;
      if (!config) return;
      confirmModal(
        `Launch PPO with ${config}?`,
        "Starts a detached spire.train process writing stdout/stderr to runs/ppo_*.log.",
        "Launch PPO",
        async () => {
          try {
            const res = await apiPost("/api/control/launch-ppo", {
              config,
              resume: $("launch-ppo-resume").checked,
              resume_from: $("launch-ppo-resume-from").value.trim(),
              duration: $("launch-ppo-duration").value.trim() || null,
              max_updates: $("launch-ppo-max-updates").value.trim() || null,
              gpu_lock: $("launch-ppo-gpulock").checked,
            });
            $("launch-ppo-status").textContent = `Launched PID ${res.pid} -> runs/${res.log_file}`;
            toast(`Launched PPO PID ${res.pid}`, "ok");
            refreshOverview(true);
          } catch (err) {
            $("launch-ppo-status").textContent = "Error: " + err.message;
            toast("Launch failed: " + err.message, "bad");
          }
        }
      );
    });

    // Distill command preview & launch
    [
      "dl-out", "dl-config", "dl-chars", "dl-asc", "dl-hosts", "dl-iters",
      "dl-batch", "dl-collect", "dl-grad-steps", "dl-replay", "dl-lr", "dl-min-lr",
      "dl-warmup", "dl-ema", "dl-pt", "dl-pt-end", "dl-log-every", "dl-save-every",
      "dl-resume", "dl-gpulock",
    ].forEach((id) => {
      $(id).addEventListener("input", updateDistillCmdPreview);
      $(id).addEventListener("change", updateDistillCmdPreview);
    });
    $("btn-launch-distill").addEventListener("click", () => {
      confirmModal(
        "Launch Multi-Character Distillation?",
        "Starts a detached distill_multichar.py process writing stdout/stderr to runs/distill_*.log.",
        "Launch Distillation",
        async () => {
          try {
            const res = await apiPost("/api/control/launch-distill", {
              out: $("dl-out").value.trim(),
              config: $("dl-config").value.trim(),
              chars: $("dl-chars").value.trim(),
              ascension: Number($("dl-asc").value),
              hosts: Number($("dl-hosts").value),
              iters: Number($("dl-iters").value),
              batch_size: Number($("dl-batch").value),
              collect_size: Number($("dl-collect").value),
              grad_steps: Number($("dl-grad-steps").value),
              replay_per_char: Number($("dl-replay").value),
              lr: Number($("dl-lr").value),
              min_lr: $("dl-min-lr").value.trim() === "" ? null : Number($("dl-min-lr").value),
              warmup: Number($("dl-warmup").value),
              ema_decay: Number($("dl-ema").value),
              teacher_prob: Number($("dl-pt").value),
              teacher_prob_end: Number($("dl-pt-end").value),
              log_every: Number($("dl-log-every").value),
              save_every: Number($("dl-save-every").value),
              resume: $("dl-resume").checked,
              gpu_lock: $("dl-gpulock").checked,
            });
            $("launch-distill-status").textContent = `Launched PID ${res.pid} -> runs/${res.log_file}`;
            STATE.selectedDistillFile = res.log_file;
            toast(`Launched distillation PID ${res.pid}`, "ok");
            refreshOverview(true);
          } catch (err) {
            $("launch-distill-status").textContent = "Error: " + err.message;
            toast("Launch failed: " + err.message, "bad");
          }
        }
      );
    });

    // Live controls & sampling
    $("ctrl-run-select").addEventListener("change", (e) => {
      STATE.ctrlRun = e.target.value;
      loadSampling(STATE.ctrlRun);
    });
    $("ctrl-btn-reload").addEventListener("click", () => loadSampling(STATE.ctrlRun));
    $("ctrl-btn-stop").addEventListener("click", async () => {
      const isPresent = $("ctrl-btn-stop").dataset.present === "1";
      await apiPost("/api/control/stop-file", { run: STATE.ctrlRun, present: !isPresent });
      toast(`${isPresent ? "Removed" : "Created"} STOP file`, "ok");
      loadSampling(STATE.ctrlRun);
    });
    $("ctrl-btn-kick").addEventListener("click", async () => {
      const isPresent = $("ctrl-btn-kick").dataset.present === "1";
      await apiPost("/api/control/kick-release", { run: STATE.ctrlRun, present: !isPresent });
      toast(`${isPresent ? "Removed" : "Created"} KICK_RELEASE file`, "ok");
      loadSampling(STATE.ctrlRun);
    });
    $("samp-btn-add-lineup").addEventListener("click", () => {
      if (!STATE.samplingData) return;
      STATE.samplingData.lineups.push(["IRONCLAD", 0.05]);
      renderSamplingTables();
    });
    $("samp-btn-add-asc").addEventListener("click", () => {
      if (!STATE.samplingData) return;
      STATE.samplingData.ascensions.push([10, 1.0]);
      renderSamplingTables();
    });
    $("samp-btn-save").addEventListener("click", async () => {
      if (!STATE.ctrlRun || !STATE.samplingData) return;
      try {
        await apiPost("/api/sampling", { run: STATE.ctrlRun, data: STATE.samplingData });
        toast(`Saved sampling.json for ${STATE.ctrlRun}`, "ok");
        renderSamplingTables();
      } catch (err) {
        toast("Save failed: " + err.message, "bad");
      }
    });

    // Checkpoints filter
    $("ckpt-search").addEventListener("input", renderCheckpointsTable);

    // Settings
    $("set-btn-save").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/settings", {
          execution_mode: $("set-exec-mode").value,
          poll_interval_ms: Number($("set-poll-ms").value),
          wsl_python: $("set-wsl-python").value.trim(),
          wsl_distro: $("set-wsl-distro").value.trim(),
        });
        STATE.pollMs = res.poll_interval_ms;
        restartPollTimer();
        $("set-status").textContent = "Saved.";
        toast("Settings saved.", "ok");
        refreshOverview(true);
      } catch (err) {
        $("set-status").textContent = "Error: " + err.message;
        toast("Save failed: " + err.message, "bad");
      }
    });

    // Modal
    $("modal-cancel").addEventListener("click", closeModal);
    $("modal-confirm").addEventListener("click", () => {
      const cb = STATE.modalCallback;
      closeModal();
      if (cb) cb();
    });
    $("confirm-modal").addEventListener("click", (e) => {
      if (e.target === $("confirm-modal")) closeModal();
    });
  }

  // ===================================================================== boot

  function init() {
    applyTheme(localStorage.getItem("spire-dash-theme") || "dark");
    bindEvents();
    const savedView = localStorage.getItem("spire-dash-view");
    if (savedView && VIEW_TITLES[savedView]) {
      switchView(savedView);
    } else {
      refreshCurrentView(true);
    }
    restartPollTimer();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
