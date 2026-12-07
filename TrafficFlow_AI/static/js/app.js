(() => {
  "use strict";

  const state = {
    overview: null,
    mainSeries: [],
    seriesVisible: { actual: true, rnn: true, baseline: true },
    explorer: {
      offset: 0,
      limit: 25,
      total: 0,
      start: "",
      end: "",
      minErr: "",
      sort: "date_asc",
    },
    simulator: {
      mode: "synthetic", // "synthetic" | "real"
      sequence: null,
      actualNextHour: null,
      lastPrediction: null,
    },
  };

  const PRESETS = {
    morning_rush: {
      hour: 8, dow: 2, weather: "Clear", temp: 12,
      lastVol: 5350, clouds: 15, rain: 0, snow: 0, holiday: false,
    },
    evening_rain: {
      hour: 17, dow: 3, weather: "Rain", temp: 9,
      lastVol: 5600, clouds: 90, rain: 6.5, snow: 0, holiday: false,
    },
    weekend_noon: {
      hour: 13, dow: 6, weather: "Clouds", temp: 18,
      lastVol: 3450, clouds: 45, rain: 0, snow: 0, holiday: false,
    },
    winter_snow: {
      hour: 7, dow: 0, weather: "Snow", temp: -8,
      lastVol: 3800, clouds: 95, rain: 0, snow: 4.5, holiday: false,
    },
    late_night: {
      hour: 2, dow: 1, weather: "Clear", temp: 6,
      lastVol: 420, clouds: 5, rain: 0, snow: 0, holiday: false,
    },
    holiday: {
      hour: 10, dow: 3, weather: "Clear", temp: 15,
      lastVol: 2150, clouds: 20, rain: 0, snow: 0, holiday: true,
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function fmtNum(val, decimals = 0) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function showToast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  function getThemeColors() {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    return {
      grid: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.12)",
      axisText: isLight ? "#475569" : "#94a3b8",
      crosshair: isLight ? "rgba(15, 23, 42, 0.25)" : "rgba(226, 232, 240, 0.3)",
      actual: "#38bdf8",
      rnn: "#10b981",
      baseline: "#f59e0b",
      forecast: "#a78bfa",
    };
  }

  function setupCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(300, Math.floor(rect.width));
    const height = Math.max(180, Math.floor(rect.height));
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  // ==================== TAB & THEME NAVIGATION ====================
  function switchTab(tabName) {
    $$(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    requestAnimationFrame(redrawAllVisibleCharts);
  }

  function initNavigation() {
    $$(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $$("[data-jump-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.jumpTab));
    });

    $("#theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      $("#theme-icon-sun").classList.toggle("hidden", next === "light");
      $("#theme-icon-moon").classList.toggle("hidden", next === "dark");
      redrawAllVisibleCharts();
    });

    // Lightbox for diagnostic plots
    $$(".zoomable").forEach((img) => {
      img.addEventListener("click", () => {
        $("#lightbox-img").src = img.src;
        $("#lightbox").classList.remove("hidden");
      });
    });
    $("#lightbox-close").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
    $("#lightbox").addEventListener("click", (e) => {
      if (e.target.id === "lightbox") $("#lightbox").classList.add("hidden");
    });
  }

  // ==================== GENERIC LINE CHART RENDERER ====================
  function drawMultiLineChart({
    canvas,
    tooltipEl,
    data,
    xLabelFn,
    seriesList,
    hoverIndex = null,
    splitIndex = null,
    extraMarker = null,
  }) {
    if (!canvas || !data || data.length === 0) return;
    const { ctx, width, height } = setupCanvas(canvas);
    const colors = getThemeColors();
    const pad = { top: 20, right: 20, bottom: 34, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    let minY = Infinity;
    let maxY = -Infinity;
    data.forEach((d) => {
      seriesList.forEach((s) => {
        if (!s.visible) return;
        const v = s.accessor(d);
        if (v !== null && v !== undefined && !Number.isNaN(v)) {
          minY = Math.min(minY, v);
          maxY = Math.max(maxY, v);
        }
      });
    });
    if (extraMarker && extraMarker.value !== null && extraMarker.value !== undefined) {
      minY = Math.min(minY, extraMarker.value);
      maxY = Math.max(maxY, extraMarker.value);
    }
    if (!Number.isFinite(minY)) {
      minY = 0;
      maxY = 7000;
    }
    minY = Math.max(0, Math.floor((minY * 0.9) / 200) * 200);
    maxY = Math.ceil((maxY * 1.08) / 500) * 500;
    if (maxY <= minY) maxY = minY + 1000;

    const xOf = (i) => pad.left + (data.length === 1 ? plotW / 2 : (i / (data.length - 1)) * plotW);
    const yOf = (v) => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

    // Grid & Y labels
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const ticks = 5;
    for (let t = 0; t <= ticks; t++) {
      const val = minY + ((maxY - minY) * t) / ticks;
      const y = yOf(val);
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();

      ctx.fillStyle = colors.axisText;
      ctx.fillText(fmtNum(val, 0), pad.left - 8, y);
    }

    // X labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xStep = Math.max(1, Math.floor(data.length / 6));
    for (let i = 0; i < data.length; i += xStep) {
      ctx.fillStyle = colors.axisText;
      ctx.fillText(xLabelFn(data[i], i), xOf(i), height - pad.bottom + 10);
    }

    // Optional forecast split line
    if (splitIndex !== null && splitIndex > 0 && splitIndex < data.length) {
      const sx = xOf(splitIndex - 0.5);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = colors.forecast;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(sx, pad.top);
      ctx.lineTo(sx, pad.top + plotH);
      ctx.stroke();
      ctx.restore();
    }

    // Draw series
    seriesList.forEach((s) => {
      if (!s.visible) return;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.lineWidth || 2.1;
      if (s.dashed) ctx.setLineDash([6, 4]);
      ctx.beginPath();
      let started = false;
      data.forEach((d, i) => {
        const v = s.accessor(d);
        if (v === null || v === undefined || Number.isNaN(v)) {
          started = false;
          return;
        }
        const x = xOf(i);
        const y = yOf(v);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();

      // Optional area fill for primary series
      if (s.fillGradient) {
        const validPoints = data
          .map((d, i) => ({ x: xOf(i), v: s.accessor(d) }))
          .filter((p) => p.v !== null && p.v !== undefined);
        if (validPoints.length > 1) {
          const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
          grad.addColorStop(0, "rgba(56, 189, 248, 0.22)");
          grad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.moveTo(validPoints[0].x, pad.top + plotH);
          validPoints.forEach((p) => ctx.lineTo(p.x, yOf(p.v)));
          ctx.lineTo(validPoints[validPoints.length - 1].x, pad.top + plotH);
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();
    });

    // Optional single ground-truth marker (e.g. simulator real timestamp actual)
    if (extraMarker && extraMarker.value !== null && extraMarker.value !== undefined) {
      const mx = xOf(extraMarker.index);
      const my = yOf(extraMarker.value);
      ctx.save();
      ctx.fillStyle = "#10b981";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(mx, my, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Hover crosshair & dots
    if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < data.length) {
      const hx = xOf(hoverIndex);
      ctx.save();
      ctx.strokeStyle = colors.crosshair;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.stroke();

      const item = data[hoverIndex];
      seriesList.forEach((s) => {
        if (!s.visible) return;
        const v = s.accessor(item);
        if (v === null || v === undefined || Number.isNaN(v)) return;
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(hx, yOf(v), 4, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();
    }

    // Bind mouse hover once
    if (!canvas._hoverBound) {
      canvas._hoverBound = true;
      canvas.addEventListener("mousemove", (ev) => {
        const cfg = canvas._chartConfig;
        if (!cfg || !cfg.data.length) return;
        const rect = canvas.getBoundingClientRect();
        const relX = ev.clientX - rect.left;
        const pW = rect.width - 56 - 20;
        const ratio = Math.max(0, Math.min(1, (relX - 56) / pW));
        const idx = Math.round(ratio * (cfg.data.length - 1));
        drawMultiLineChart({ ...cfg, hoverIndex: idx });

        if (cfg.tooltipEl && cfg.tooltipHtml) {
          const item = cfg.data[idx];
          cfg.tooltipEl.innerHTML = cfg.tooltipHtml(item, idx);
          cfg.tooltipEl.classList.remove("hidden");
          const tipW = cfg.tooltipEl.offsetWidth || 190;
          const leftPos = relX + tipW + 24 > rect.width ? relX - tipW - 14 : relX + 14;
          cfg.tooltipEl.style.left = `${Math.max(8, leftPos)}px`;
          cfg.tooltipEl.style.top = "14px";
        }
      });
      canvas.addEventListener("mouseleave", () => {
        const cfg = canvas._chartConfig;
        if (!cfg) return;
        drawMultiLineChart({ ...cfg, hoverIndex: null });
        if (cfg.tooltipEl) cfg.tooltipEl.classList.add("hidden");
      });
    }
    canvas._chartConfig = {
      canvas, tooltipEl, data, xLabelFn, seriesList, splitIndex, extraMarker,
      tooltipHtml: canvas._tooltipHtml || null,
    };
  }

  // ==================== BAR / HISTOGRAM CHART RENDERER ====================
  function drawBarComparisonChart({ canvas, tooltipEl, data, xKey, seriesA, seriesB, hoverIndex = null }) {
    if (!canvas || !data || !data.length) return;
    const { ctx, width, height } = setupCanvas(canvas);
    const colors = getThemeColors();
    const pad = { top: 20, right: 16, bottom: 34, left: 52 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    let maxY = 0;
    data.forEach((d) => {
      maxY = Math.max(maxY, seriesA.accessor(d), seriesB ? seriesB.accessor(d) : 0);
    });
    maxY = Math.ceil((maxY * 1.12) / 100) * 100 || 100;

    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let t = 0; t <= 4; t++) {
      const val = (maxY * t) / 4;
      const y = pad.top + plotH - (val / maxY) * plotH;
      ctx.strokeStyle = colors.grid;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillStyle = colors.axisText;
      ctx.fillText(fmtNum(val, 0), pad.left - 8, y);
    }

    const groupW = plotW / data.length;
    const barW = seriesB ? Math.max(4, groupW * 0.34) : Math.max(8, groupW * 0.58);

    data.forEach((d, i) => {
      const cx = pad.left + i * groupW + groupW / 2;
      const valA = seriesA.accessor(d);
      const hA = (valA / maxY) * plotH;
      const xA = seriesB ? cx - barW - 1 : cx - barW / 2;
      ctx.fillStyle = i === hoverIndex ? "#38bdf8" : seriesA.color;
      ctx.fillRect(xA, pad.top + plotH - hA, barW, hA);

      if (seriesB) {
        const valB = seriesB.accessor(d);
        const hB = (valB / maxY) * plotH;
        ctx.fillStyle = i === hoverIndex ? "#fbbf24" : seriesB.color;
        ctx.fillRect(cx + 1, pad.top + plotH - hB, barW, hB);
      }

      if (data.length <= 10 || i % Math.ceil(data.length / 7) === 0) {
        ctx.fillStyle = colors.axisText;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(String(d[xKey]), cx, height - pad.bottom + 10);
      }
    });

    if (!canvas._barBound) {
      canvas._barBound = true;
      canvas.addEventListener("mousemove", (ev) => {
        const cfg = canvas._barConfig;
        if (!cfg) return;
        const rect = canvas.getBoundingClientRect();
        const relX = ev.clientX - rect.left;
        const gW = (rect.width - 52 - 16) / cfg.data.length;
        const idx = Math.max(0, Math.min(cfg.data.length - 1, Math.floor((relX - 52) / gW)));
        drawBarComparisonChart({ ...cfg, hoverIndex: idx });
        if (cfg.tooltipEl && cfg.tooltipHtml) {
          cfg.tooltipEl.innerHTML = cfg.tooltipHtml(cfg.data[idx]);
          cfg.tooltipEl.classList.remove("hidden");
          const tipW = cfg.tooltipEl.offsetWidth || 170;
          const leftPos = relX + tipW + 20 > rect.width ? relX - tipW - 12 : relX + 12;
          cfg.tooltipEl.style.left = `${Math.max(8, leftPos)}px`;
          cfg.tooltipEl.style.top = "12px";
        }
      });
      canvas.addEventListener("mouseleave", () => {
        const cfg = canvas._barConfig;
        if (!cfg) return;
        drawBarComparisonChart({ ...cfg, hoverIndex: null });
        if (cfg.tooltipEl) cfg.tooltipEl.classList.add("hidden");
      });
    }
    canvas._barConfig = {
      canvas, tooltipEl, data, xKey, seriesA, seriesB,
      tooltipHtml: canvas._tooltipHtml || null,
    };
  }

  // ==================== OVERVIEW & ANALYTICS ====================
  async function loadOverview() {
    const res = await fetch("/api/overview");
    const data = await res.json();
    state.overview = data;

    const baseline = data.metrics.find((m) => m.model.toLowerCase().includes("baseline"));
    const rnn = data.metrics.find((m) => m.model.toLowerCase().includes("rnn"));

    if (rnn && baseline) {
      $("#kpi-rnn-mae").textContent = fmtNum(rnn.mae, 2);
      $("#kpi-base-mae").textContent = fmtNum(baseline.mae, 2);
      $("#kpi-rnn-rmse").textContent = fmtNum(rnn.rmse, 2);
      $("#kpi-base-rmse").textContent = fmtNum(baseline.rmse, 2);
      $("#kpi-rnn-r2").textContent = rnn.r2.toFixed(4);
      $("#kpi-base-r2").textContent = baseline.r2.toFixed(4);
      $("#status-r2-badge").textContent = `R² ${rnn.r2.toFixed(3)}`;
    }
    if (data.improvements) {
      $("#kpi-mae-delta").textContent = `-${data.improvements.mae_reduction_pct}% error`;
      $("#kpi-rmse-delta").textContent = `-${data.improvements.rmse_reduction_pct}% error`;
      $("#kpi-r2-delta").textContent = `+${data.improvements.r2_gain.toFixed(4)} gain`;
    }

    $("#kpi-clean-rows").textContent = fmtNum(data.dataset.clean_rows);
    $("#kpi-peak-vol").textContent = `${fmtNum(data.dataset.max_volume)} veh/hr`;
    $("#hero-test-hours").textContent = fmtNum(data.dataset.test_rows);
    $("#hero-date-range").textContent = `${data.dataset.test_start.slice(0, 10)} → ${data.dataset.test_end.slice(0, 10)}`;

    // Default date range inputs to first 96 hours of test set
    const startDate = data.dataset.test_start.slice(0, 10);
    const minDateObj = new Date(`${startDate}T00:00:00`);
    const endDateObj = new Date(minDateObj.getTime() + 4 * 86400000);
    const endDate = endDateObj.toISOString().slice(0, 10);
    $("#overview-start-date").value = startDate;
    $("#overview-end-date").value = endDate;

    renderWeatherBreakdown(data.weather_breakdown);
    renderDiagnostics(data);
    await loadMainSeries(startDate, endDate, 1000);
    drawAnalyticsSubcharts();
  }

  async function loadMainSeries(start, end, limit = 1000) {
    const params = new URLSearchParams({ start, end, limit: String(limit) });
    const res = await fetch(`/api/predictions?${params}`);
    const data = await res.json();
    state.mainSeries = data.records || [];

    const wm = data.window_metrics;
    $("#overview-window-stats").textContent =
      `Window MAE: ${fmtNum(wm.rnn_mae, 1)} (Base: ${fmtNum(wm.baseline_mae, 1)}) • RMSE: ${fmtNum(wm.rnn_rmse, 1)} • Points: ${fmtNum(wm.count)}`;

    drawMainChart();
  }

  function drawMainChart() {
    const canvas = $("#main-forecast-canvas");
    const colors = getThemeColors();
    canvas._tooltipHtml = (d) => `
      <div class="mono" style="color:#94a3b8;margin-bottom:4px">${d.date_time.slice(0, 16)}</div>
      <div><span style="color:${colors.actual}">●</span> Actual: <strong class="mono">${fmtNum(d.actual)}</strong></div>
      <div><span style="color:${colors.rnn}">●</span> SimpleRNN: <strong class="mono">${fmtNum(d.rnn, 0)}</strong></div>
      <div><span style="color:${colors.baseline}">●</span> Baseline: <strong class="mono">${fmtNum(d.baseline, 0)}</strong></div>
      <div style="margin-top:4px;border-top:1px solid rgba(148,163,184,0.2);padding-top:4px">
        RNN |Error|: <strong class="mono">${fmtNum(d.rnn_abs_error, 1)}</strong> veh/hr
      </div>
    `;
    drawMultiLineChart({
      canvas,
      tooltipEl: $("#main-chart-tooltip"),
      data: state.mainSeries,
      xLabelFn: (d) => d.date_time.slice(5, 13),
      seriesList: [
        {
          label: "Actual",
          color: colors.actual,
          visible: state.seriesVisible.actual,
          accessor: (d) => d.actual,
          fillGradient: true,
        },
        {
          label: "SimpleRNN",
          color: colors.rnn,
          visible: state.seriesVisible.rnn,
          accessor: (d) => d.rnn,
          lineWidth: 2.3,
        },
        {
          label: "Baseline",
          color: colors.baseline,
          visible: state.seriesVisible.baseline,
          accessor: (d) => d.baseline,
          dashed: true,
          lineWidth: 1.5,
        },
      ],
    });
  }

  function drawAnalyticsSubcharts() {
    if (!state.overview) return;
    const colors = getThemeColors();

    // 1. Hourly Profile
    const hourlyCanvas = $("#hourly-profile-canvas");
    hourlyCanvas._tooltipHtml = (d) => `
      <div class="mono" style="color:#94a3b8;margin-bottom:4px">${d.label} Average</div>
      <div><span style="color:${colors.actual}">●</span> Actual: <strong class="mono">${fmtNum(d.actual, 0)}</strong></div>
      <div><span style="color:${colors.rnn}">●</span> SimpleRNN: <strong class="mono">${fmtNum(d.rnn, 0)}</strong></div>
      <div>Mean |Error|: <strong class="mono">${fmtNum(d.mae, 1)}</strong></div>
    `;
    drawMultiLineChart({
      canvas: hourlyCanvas,
      tooltipEl: $("#hourly-tooltip"),
      data: state.overview.hourly_profile,
      xLabelFn: (d) => d.label,
      seriesList: [
        { color: colors.actual, visible: true, accessor: (d) => d.actual, fillGradient: true },
        { color: colors.rnn, visible: true, accessor: (d) => d.rnn, lineWidth: 2.2 },
      ],
    });

    // 2. Weekday Profile
    const weekCanvas = $("#weekday-canvas");
    weekCanvas._tooltipHtml = (d) => `
      <div class="mono" style="color:#94a3b8;margin-bottom:4px">${d.day}</div>
      <div>Actual Avg: <strong class="mono">${fmtNum(d.actual, 0)}</strong> veh/hr</div>
      <div>RNN Avg: <strong class="mono">${fmtNum(d.rnn, 0)}</strong> veh/hr</div>
      <div>MAE: <strong class="mono">${fmtNum(d.mae, 1)}</strong></div>
    `;
    drawBarComparisonChart({
      canvas: weekCanvas,
      tooltipEl: $("#weekday-tooltip"),
      data: state.overview.weekday_profile,
      xKey: "day",
      seriesA: { color: "rgba(56, 189, 248, 0.85)", accessor: (d) => d.actual },
      seriesB: { color: "rgba(16, 185, 129, 0.85)", accessor: (d) => d.rnn },
    });

    // 3. Residual Error Distribution
    const errCanvas = $("#error-dist-canvas");
    errCanvas._tooltipHtml = (d) => `
      <div class="mono" style="color:#94a3b8;margin-bottom:4px">Error ${d.label}</div>
      <div><span style="color:${colors.rnn}">■</span> SimpleRNN: <strong class="mono">${fmtNum(d.rnn_count)}</strong> hrs</div>
      <div><span style="color:${colors.baseline}">■</span> Baseline: <strong class="mono">${fmtNum(d.baseline_count)}</strong> hrs</div>
    `;
    drawBarComparisonChart({
      canvas: errCanvas,
      tooltipEl: $("#error-dist-tooltip"),
      data: state.overview.error_distribution,
      xKey: "bin_start",
      seriesA: { color: "rgba(16, 185, 129, 0.85)", accessor: (d) => d.rnn_count },
      seriesB: { color: "rgba(245, 158, 11, 0.55)", accessor: (d) => d.baseline_count },
    });
  }

  function renderWeatherBreakdown(items) {
    const container = $("#weather-breakdown-list");
    if (!items || !items.length) return;
    const maxVol = Math.max(...items.map((w) => w.avg_volume), 1);
    container.innerHTML = items
      .map((w) => {
        const pct = Math.round((w.avg_volume / maxVol) * 100);
        return `
          <div class="weather-row">
            <div class="weather-name">
              <span>${w.weather}</span>
              <span class="weather-count mono">${fmtNum(w.count)}h</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%"></div>
            </div>
            <div class="weather-metrics mono">
              ${fmtNum(w.avg_volume, 0)} • MAE ${fmtNum(w.mae, 0)}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderDiagnostics(data) {
    const archEl = $("#arch-flow-list");
    archEl.innerHTML = data.architecture.layers
      .map(
        (layer, idx) => `
        <div class="arch-step">
          <strong>0${idx + 1}. ${layer.name}</strong>
          <span class="mono">${layer.detail}</span>
        </div>
      `
      )
      .join("");

    const tr = data.architecture.training;
    $("#training-meta-grid").innerHTML = `
      <div class="meta-box"><span>Optimizer</span><strong class="mono">${tr.optimizer}</strong></div>
      <div class="meta-box"><span>Loss Function</span><strong class="mono">${tr.loss}</strong></div>
      <div class="meta-box"><span>Timeline Split</span><strong>${tr.split}</strong></div>
      <div class="meta-box"><span>Early Stopping</span><strong class="mono">${tr.early_stopping}</strong></div>
    `;

    $("#diagnostics-metrics-tbody").innerHTML = data.metrics
      .map(
        (m) => `
        <tr>
          <td><strong>${m.model}</strong></td>
          <td class="mono">${fmtNum(m.mae, 2)}</td>
          <td class="mono">${fmtNum(m.rmse, 2)}</td>
          <td class="mono"><span class="badge ${m.r2 > 0.9 ? "badge-emerald" : "badge-amber"}">${m.r2.toFixed(4)}</span></td>
        </tr>
      `
      )
      .join("");
  }

  function initOverviewControls() {
    $("#range-presets").addEventListener("click", (e) => {
      const btn = e.target.closest(".pill-btn");
      if (!btn || !state.overview) return;
      $$("#range-presets .pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      const days = Number(btn.dataset.days);
      const startDate = $("#overview-start-date").value || state.overview.dataset.test_start.slice(0, 10);
      const endObj = new Date(new Date(`${startDate}T00:00:00`).getTime() + days * 86400000);
      const endDate = endObj.toISOString().slice(0, 10);
      $("#overview-end-date").value = endDate;
      loadMainSeries(startDate, endDate, days * 25 + 50);
    });

    $("#apply-overview-range").addEventListener("click", () => {
      const start = $("#overview-start-date").value;
      const end = $("#overview-end-date").value;
      loadMainSeries(start, end, 1500);
    });

    $("#toggle-actual").addEventListener("change", (e) => {
      state.seriesVisible.actual = e.target.checked;
      drawMainChart();
    });
    $("#toggle-rnn").addEventListener("change", (e) => {
      state.seriesVisible.rnn = e.target.checked;
      drawMainChart();
    });
    $("#toggle-baseline").addEventListener("change", (e) => {
      state.seriesVisible.baseline = e.target.checked;
      drawMainChart();
    });
  }

  // ==================== LIVE SIMULATOR ====================
  function updateSimLabels() {
    $("#val-hour").textContent = `${String($("#sim-hour").value).padStart(2, "0")}:00`;
    $("#val-temp").textContent = `${Number($("#sim-temp").value).toFixed(1)}°C`;
    $("#val-last-vol").textContent = `${fmtNum($("#sim-last-vol").value)} veh/hr`;
    $("#val-clouds").textContent = `${$("#sim-clouds").value}%`;
    $("#val-rain").textContent = `${Number($("#sim-rain").value).toFixed(1)} mm`;
    $("#val-snow").textContent = `${Number($("#sim-snow").value).toFixed(1)} mm`;
  }

  function applyPreset(name) {
    const p = PRESETS[name];
    if (!p) return;
    state.simulator.mode = "synthetic";
    state.simulator.sequence = null;
    state.simulator.actualNextHour = null;

    $("#sim-hour").value = p.hour;
    $("#sim-dow").value = p.dow;
    $("#sim-weather").value = p.weather;
    $("#sim-temp").value = p.temp;
    $("#sim-last-vol").value = p.lastVol;
    $("#sim-clouds").value = p.clouds;
    $("#sim-rain").value = p.rain;
    $("#sim-snow").value = p.snow;
    $("#sim-holiday").checked = p.holiday;
    $("#sim-mode-badge").textContent = "Mode: Synthetic Scenario Profile";
    updateSimLabels();
    runPrediction();
  }

  async function loadRealWindow(timestamp) {
    const params = new URLSearchParams({ timestamp });
    const res = await fetch(`/api/sample-window?${params}`);
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Timestamp not found in dataset");
      return;
    }

    state.simulator.mode = "real";
    state.simulator.sequence = data.sequence;
    state.simulator.actualNextHour = data.actual_next_hour;

    const dt = new Date(data.target_timestamp.replace(" ", "T"));
    const jsDow = dt.getDay();
    const pyDow = jsDow === 0 ? 6 : jsDow - 1;
    $("#sim-hour").value = dt.getHours();
    $("#sim-dow").value = pyDow;

    const cond = data.target_conditions;
    $("#sim-weather").value = cond.weather_main;
    $("#sim-temp").value = cond.temp_c;
    $("#sim-clouds").value = cond.clouds_all;
    $("#sim-rain").value = cond.rain_1h;
    $("#sim-snow").value = cond.snow_1h;
    $("#sim-holiday").checked = cond.holiday !== "None";
    $("#sim-last-vol").value = data.sequence[data.sequence.length - 1].traffic_volume;

    $("#sim-mode-badge").textContent = `Mode: Real Test Window (${data.target_timestamp})`;
    $$("#sim-presets .preset-btn").forEach((b) => b.classList.remove("active"));
    updateSimLabels();
    await runPrediction(true);
  }

  async function runPrediction(useLoadedSequence = false) {
    const btn = $("#run-predict-btn");
    btn.disabled = true;
    btn.textContent = "Running Keras SimpleRNN...";

    const payload = {
      target_hour: Number($("#sim-hour").value),
      target_dayofweek: Number($("#sim-dow").value),
      weather_main: $("#sim-weather").value,
      temp_c: Number($("#sim-temp").value),
      last_hour_volume: Number($("#sim-last-vol").value),
      clouds_all: Number($("#sim-clouds").value),
      rain_1h: Number($("#sim-rain").value),
      snow_1h: Number($("#sim-snow").value),
      is_holiday: $("#sim-holiday").checked,
      horizon: 6,
    };

    if (useLoadedSequence && state.simulator.sequence) {
      payload.sequence = state.simulator.sequence;
    }

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const result = await res.json();
      if (!res.ok) {
        showToast(result.error || "Prediction error");
        return;
      }

      state.simulator.sequence = result.sequence_used;
      state.simulator.lastPrediction = result;
      renderPredictionResult(result);
    } catch (err) {
      showToast("Failed to reach Flask inference API");
    } finally {
      btn.disabled = false;
      btn.textContent = "⚡ Run Live SimpleRNN Forecast";
    }
  }

  function renderPredictionResult(res) {
    const pred = res.rnn_prediction;
    $("#sim-pred-value").textContent = fmtNum(pred, 0);

    // Animate SVG gauge (arc length ~ 302)
    const ratio = Math.max(0, Math.min(1, pred / 7500));
    const dashOffset = 302 * (1 - ratio);
    $("#gauge-fill").style.strokeDashoffset = String(dashOffset);

    $("#sim-congestion-level").textContent = `${res.congestion.level} Congestion`;
    $("#sim-congestion-desc").textContent = res.congestion.summary;
    $("#sim-congestion-dot").style.background = res.congestion.color;

    $("#sim-baseline-val").textContent = `${fmtNum(res.baseline_prediction, 0)} veh/hr`;
    const sign = res.delta_from_last_hour >= 0 ? "+" : "";
    $("#sim-delta-val").textContent = `${sign}${fmtNum(res.delta_from_last_hour, 0)} (${sign}${res.delta_pct}%)`;

    if (res.actual_volume !== undefined && res.actual_volume !== null) {
      $("#sim-actual-val").textContent = `${fmtNum(res.actual_volume, 0)} (Err: ${fmtNum(res.abs_error, 0)})`;
    } else {
      $("#sim-actual-val").textContent = "Synthetic Mode";
    }

    $("#sim-horizon-strip").innerHTML = res.multi_step_forecast
      .map(
        (step) => `
        <div class="horizon-pill">
          <div class="h-time mono">+${step.step}h (${step.hour_label})</div>
          <div class="h-val mono" style="color:${step.congestion.color}">${fmtNum(step.predicted_volume, 0)}</div>
        </div>
      `
      )
      .join("");

    renderSequenceTable(res.sequence_used);
    drawSimTrajectoryChart();
  }

  function renderSequenceTable(seq) {
    const tbody = $("#sim-sequence-table tbody");
    tbody.innerHTML = seq
      .map(
        (row, idx) => `
        <tr>
          <td class="mono">t-${24 - idx}</td>
          <td class="mono">${row.date_time}</td>
          <td>
            <input type="number" class="seq-vol-input" data-seq-idx="${idx}" min="0" max="8000" value="${row.traffic_volume}" />
          </td>
          <td class="mono">${row.temp_c}</td>
          <td>${row.weather_main}</td>
          <td class="mono">${row.clouds_all}%</td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll(".seq-vol-input").forEach((inp) => {
      inp.addEventListener("change", () => {
        const idx = Number(inp.dataset.seqIdx);
        if (state.simulator.sequence && state.simulator.sequence[idx]) {
          state.simulator.sequence[idx].traffic_volume = Number(inp.value) || 0;
          state.simulator.mode = "edited";
          $("#sim-mode-badge").textContent = "Mode: Custom Edited 24h Sequence";
          runPrediction(true);
        }
      });
    });
  }

  function drawSimTrajectoryChart() {
    const res = state.simulator.lastPrediction;
    if (!res) return;
    const canvas = $("#sim-trajectory-canvas");
    const colors = getThemeColors();

    const seqPoints = res.sequence_used.map((r, idx) => ({
      label: r.date_time.slice(11, 16),
      fullTime: r.date_time,
      context: r.traffic_volume,
      forecast: idx === res.sequence_used.length - 1 ? r.traffic_volume : null,
      weather: r.weather_main,
    }));

    const forecastPoints = res.multi_step_forecast.map((f) => ({
      label: f.hour_label,
      fullTime: f.date_time,
      context: null,
      forecast: f.predicted_volume,
      weather: f.congestion.level,
    }));

    const combined = [...seqPoints, ...forecastPoints];
    const hasActual = res.actual_volume !== undefined && res.actual_volume !== null;

    canvas._tooltipHtml = (d, idx) => {
      const isForecast = idx >= seqPoints.length;
      return `
        <div class="mono" style="color:#94a3b8;margin-bottom:4px">${d.fullTime.slice(0, 16)}</div>
        ${
          isForecast
            ? `<div><span style="color:${colors.forecast}">●</span> RNN Forecast: <strong class="mono">${fmtNum(d.forecast, 0)}</strong> veh/hr</div>
               <div>Tier: <strong>${d.weather}</strong></div>`
            : `<div><span style="color:${colors.actual}">●</span> Context Input: <strong class="mono">${fmtNum(d.context, 0)}</strong> veh/hr</div>
               <div>Weather: <strong>${d.weather}</strong></div>`
        }
      `;
    };

    drawMultiLineChart({
      canvas,
      tooltipEl: $("#sim-chart-tooltip"),
      data: combined,
      xLabelFn: (d) => d.label,
      splitIndex: seqPoints.length,
      extraMarker: hasActual ? { index: seqPoints.length, value: res.actual_volume } : null,
      seriesList: [
        {
          color: colors.actual,
          visible: true,
          accessor: (d) => d.context,
          fillGradient: true,
          lineWidth: 2.3,
        },
        {
          color: colors.forecast,
          visible: true,
          accessor: (d) => d.forecast,
          dashed: true,
          lineWidth: 2.6,
        },
      ],
    });
  }

  function initSimulatorControls() {
    ["#sim-hour", "#sim-temp", "#sim-last-vol", "#sim-clouds", "#sim-rain", "#sim-snow"].forEach((id) => {
      $(id).addEventListener("input", () => {
        updateSimLabels();
        state.simulator.mode = "synthetic";
        $("#sim-mode-badge").textContent = "Mode: Custom Scenario Profile";
      });
    });

    ["#sim-dow", "#sim-weather", "#sim-holiday"].forEach((id) => {
      $(id).addEventListener("change", () => {
        state.simulator.mode = "synthetic";
        $("#sim-mode-badge").textContent = "Mode: Custom Scenario Profile";
      });
    });

    $("#sim-presets").addEventListener("click", (e) => {
      const btn = e.target.closest(".preset-btn");
      if (!btn) return;
      $$("#sim-presets .preset-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      applyPreset(btn.dataset.preset);
    });

    $("#load-real-window-btn").addEventListener("click", () => {
      const raw = $("#sim-real-ts").value;
      if (!raw) return;
      const formatted = `${raw.replace("T", " ")}:00`;
      loadRealWindow(formatted);
    });

    $("#run-predict-btn").addEventListener("click", () => {
      const useSeq = state.simulator.mode === "real" || state.simulator.mode === "edited";
      runPrediction(useSeq);
    });
  }

  // ==================== TIME-SERIES EXPLORER ====================
  async function loadExplorer() {
    const exp = state.explorer;
    const params = new URLSearchParams({
      limit: String(exp.limit),
      offset: String(exp.offset),
      sort_by: exp.sort,
    });
    if (exp.start) params.set("start", exp.start);
    if (exp.end) params.set("end", exp.end);
    if (exp.minErr !== "") params.set("min_abs_error", exp.minErr);

    const res = await fetch(`/api/predictions?${params}`);
    const data = await res.json();
    exp.total = data.total;

    $("#explorer-total-count").textContent = fmtNum(data.total);
    const startIdx = data.total === 0 ? 0 : exp.offset + 1;
    const endIdx = Math.min(exp.offset + exp.limit, data.total);
    $("#explorer-page-info").textContent = `Showing ${fmtNum(startIdx)}–${fmtNum(endIdx)} of ${fmtNum(data.total)}`;
    $("#exp-prev-btn").disabled = exp.offset <= 0;
    $("#exp-next-btn").disabled = exp.offset + exp.limit >= data.total;

    const tbody = $("#explorer-tbody");
    tbody.innerHTML = (data.records || [])
      .map((r) => {
        const badgeCls =
          r.rnn_abs_error < 150 ? "badge-emerald" : r.rnn_abs_error < 400 ? "badge-amber" : "badge-rose";
        const errSign = r.rnn_error >= 0 ? "+" : "";
        return `
          <tr>
            <td class="mono">${r.date_time}</td>
            <td class="mono"><strong>${fmtNum(r.actual)}</strong></td>
            <td class="mono">${fmtNum(r.rnn, 1)}</td>
            <td class="mono">${fmtNum(r.baseline, 1)}</td>
            <td class="mono">${errSign}${fmtNum(r.rnn_error, 1)}</td>
            <td><span class="badge ${badgeCls} mono">${fmtNum(r.rnn_abs_error, 1)}</span></td>
            <td>
              <button class="btn btn-secondary btn-sm inspect-row-btn" data-ts="${r.date_time}">
                Inspect in Simulator
              </button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".inspect-row-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const ts = btn.dataset.ts;
        $("#sim-real-ts").value = ts.slice(0, 16).replace(" ", "T");
        switchTab("simulator");
        await loadRealWindow(ts);
        showToast(`Loaded 24h sequence for ${ts}`);
      });
    });
  }

  function initExplorerControls() {
    $("#exp-apply-btn").addEventListener("click", () => {
      state.explorer.offset = 0;
      state.explorer.start = $("#exp-start").value;
      state.explorer.end = $("#exp-end").value;
      state.explorer.minErr = $("#exp-min-err").value;
      state.explorer.sort = $("#exp-sort").value;
      loadExplorer();
    });

    $("#exp-reset-btn").addEventListener("click", () => {
      $("#exp-start").value = "";
      $("#exp-end").value = "";
      $("#exp-min-err").value = "";
      $("#exp-sort").value = "date_asc";
      state.explorer = { ...state.explorer, offset: 0, start: "", end: "", minErr: "", sort: "date_asc" };
      loadExplorer();
    });

    $("#exp-prev-btn").addEventListener("click", () => {
      state.explorer.offset = Math.max(0, state.explorer.offset - state.explorer.limit);
      loadExplorer();
    });

    $("#exp-next-btn").addEventListener("click", () => {
      if (state.explorer.offset + state.explorer.limit < state.explorer.total) {
        state.explorer.offset += state.explorer.limit;
        loadExplorer();
      }
    });
  }

  function redrawAllVisibleCharts() {
    if ($("#tab-overview").classList.contains("active")) {
      drawMainChart();
      drawAnalyticsSubcharts();
    }
    if ($("#tab-simulator").classList.contains("active")) {
      drawSimTrajectoryChart();
    }
  }

  // ==================== BOOTSTRAP ====================
  async function init() {
    initNavigation();
    initOverviewControls();
    initSimulatorControls();
    initExplorerControls();
    updateSimLabels();

    window.addEventListener("resize", redrawAllVisibleCharts);

    await Promise.all([loadOverview(), loadExplorer()]);
    // Pre-run default morning rush scenario so Simulator is ready immediately
    applyPreset("morning_rush");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
