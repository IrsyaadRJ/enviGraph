(function () {
  "use strict";

  // 1. Theme toggle
  const root = document.documentElement;
  const saved = localStorage.getItem("envigraph-theme");
  if (saved === "dark" || saved === "light") {
    root.setAttribute("data-theme", saved);
  }
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    const syncLabel = () => {
      const dark = root.getAttribute("data-theme") === "dark";
      themeBtn.textContent = dark ? "Light mode" : "Dark mode";
    };
    syncLabel();
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("envigraph-theme", next);
      syncLabel();
    });
  }

  // 2. Wire external links from site-config.js
  const cfg = window.ENVIGRAPH_SITE_CONFIG || {};
  function bindLink(id, url, readyLabel) {
    const el = document.getElementById(id);
    if (!el) return;
    if (url) {
      el.href = url;
      el.target = "_blank";
      el.rel = "noopener noreferrer";
      el.classList.remove("pending");
      if (readyLabel) el.textContent = readyLabel;
    } else {
      el.removeAttribute("href");
      el.classList.add("pending");
    }
  }
  bindLink("link-github", cfg.repoUrl, "GitHub Repository");
  bindLink("link-arxiv", cfg.journalUrl || cfg.arxivUrl, cfg.journalUrl ? "Journal Article" : "Paper (arXiv:2610.19640)");
  bindLink("link-zenodo", cfg.zenodoUrl, "Seeds & Checkpoints (Zenodo)");

  // 3. Copy buttons on code blocks
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.parentElement.querySelector("pre");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.textContent.trim());
        const prev = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = prev; }, 1600);
      } catch (_) {
        btn.textContent = "Select & copy";
      }
    });
  });

  // 4. Interactive benchmark tables from verified assets/data/results.json
  const PRIMARY = ["PSD-Curated", "USPTO-50K", "USPTO-MIT", "USPTO-Stereo"];
  const PS = ["PS-Uncurated", "PS-Curated"];
  const MODELS = ["enviGraph", "enviFormer"];
  const TARGETS = ["bbd", "soil", "sludge"];
  const TARGET_LABELS = { bbd: "BBD", soil: "Soil", sludge: "Sludge" };

  const fmt3 = (v) => Number(v).toFixed(3);
  const fmt4 = (v) => Number(v).toFixed(4);
  const fmtSigned = (v) => {
    const n = Number(v);
    if (Math.abs(n) < 0.0005) return "0.000";
    return (n > 0 ? "+" : "") + n.toFixed(3);
  };

  function buildMatrix(rows, sources, colPairs, colLabels, note) {
    const lookup = new Map();
    rows.forEach((r) => {
      lookup.set(`${r.model}|${r.pretraining_source}|${r.target_dataset}|${r.evaluation_scope}|${r.metric}`, r);
    });

    // Compute per-column best within Primary block and separately within PS block
    const bestFor = (isPs, target, scope, metric) => {
      const pool = (isPs ? PS : PRIMARY);
      let best = -Infinity;
      for (const s of pool) {
        for (const m of MODELS) {
          const r = lookup.get(`${m}|${s}|${target}|${scope}|${metric}`);
          if (r && Number(r.mean) > best) best = Number(r.mean);
        }
      }
      return best;
    };

    let html = `<table class="results-table two-label-cols"><thead><tr>
      <th rowspan="2">Model</th>
      <th rowspan="2">Pretraining</th>
      <th colspan="2" style="text-align:center">BBD</th>
      <th colspan="2" style="text-align:center">Soil</th>
      <th colspan="2" style="text-align:center">Sludge</th>
    </tr><tr>`;
    for (let i = 0; i < 3; i++) {
      html += `<th>${colLabels[0]}</th><th>${colLabels[1]}</th>`;
    }
    html += `</tr></thead><tbody>`;

    sources.forEach((source, idx) => {
      const isPs = PS.includes(source);
      MODELS.forEach((model, mIdx) => {
        const sep = (idx === PRIMARY.length && mIdx === 0) ? ' class="group-sep"' : "";
        html += `<tr${sep}><td>${model}</td><td>${source}</td>`;
        TARGETS.forEach((target) => {
          colPairs.forEach(([scope, metric]) => {
            const r = lookup.get(`${model}|${source}|${target}|${scope}|${metric}`);
            if (!r) {
              html += `<td>&mdash;</td>`;
              return;
            }
            const best = bestFor(isPs, target, scope, metric);
            const isBest = Math.abs(Number(r.mean) - best) < 1e-12;
            html += `<td class="${isBest ? "best" : ""}">${fmt3(r.mean)}<span class="sd">&plusmn;${fmt3(r.standard_deviation)}</span></td>`;
          });
        });
        html += `</tr>`;
      });
    });

    html += `</tbody></table><div class="table-note">${note}</div>`;
    return html;
  }

  function buildSourceEffect(rows) {
    const ordered = [
      ...rows.filter((r) => r.model === "enviGraph"),
      ...rows.filter((r) => r.model === "enviFormer"),
    ];
    let html = `<table class="results-table two-label-cols"><thead><tr>
      <th class="left">Model</th>
      <th class="left">Target</th>
      <th class="left">Scope</th>
      <th class="left">Strongest USPTO</th>
      <th>USPTO PR-AUC</th>
      <th>PSD-Curated PR-AUC</th>
      <th>&Delta; (PSD &minus; USPTO)</th>
      <th>Wilcoxon <em>p</em></th>
      <th>BH <em>q</em></th>
    </tr></thead><tbody>`;

    ordered.forEach((r, idx) => {
      const sep = idx === 6 ? ' class="group-sep"' : "";
      const delta = Number(r.merged_minus_uspto);
      const cls = delta > 0 ? "pos" : "neg";
      const psdWin = Number(r.merged_mean) > Number(r.uspto_mean);
      html += `<tr${sep}>
        <td class="left">${r.model}</td>
        <td class="left">${TARGET_LABELS[r.target_dataset] || r.target_dataset}</td>
        <td class="left">${r.evaluation_scope === "single" ? "Single" : "Multi"}</td>
        <td class="left">${r.strongest_machine_readable_uspto_source}</td>
        <td class="${!psdWin ? "best" : ""}">${fmt3(r.uspto_mean)}</td>
        <td class="${psdWin ? "best" : ""}">${fmt3(r.merged_mean)}</td>
        <td class="${cls}">${fmtSigned(delta)}</td>
        <td>${fmt4(r.raw_p_value)}</td>
        <td>${fmt4(r.adjusted_q_value)}</td>
      </tr>`;
    });

    html += `</tbody></table><div class="table-note">Ten-fold means. &Delta; = PSD-Curated minus the post-hoc strongest USPTO mean (positive favours PSD-Curated). Two-sided paired Wilcoxon signed-rank test over ten split-verified folds with Benjamini&ndash;Hochberg FDR adjustment (<em>q</em>).</div>`;
    return html;
  }

  function buildMatchedArch(rows) {
    const lookup = new Map();
    rows.forEach((r) => lookup.set(`${r.pretraining_source}|${r.target_dataset}|${r.evaluation_scope}`, r));
    const cols = [];
    TARGETS.forEach((t) => ["single", "multi"].forEach((s) => cols.push([t, s])));
    const colBest = new Map();
    cols.forEach(([t, s]) => {
      let best = -Infinity;
      PRIMARY.forEach((src) => {
        const r = lookup.get(`${src}|${t}|${s}`);
        if (r && Number(r.envigraph_minus_enviformer) > best) best = Number(r.envigraph_minus_enviformer);
      });
      colBest.set(`${t}|${s}`, best);
    });

    let html = `<table class="results-table"><thead><tr>
      <th rowspan="2" class="left">Pretraining</th>
      <th colspan="2" style="text-align:center">BBD</th>
      <th colspan="2" style="text-align:center">Soil</th>
      <th colspan="2" style="text-align:center">Sludge</th>
    </tr><tr>
      <th>Single</th><th>Multi</th><th>Single</th><th>Multi</th><th>Single</th><th>Multi</th>
    </tr></thead><tbody>`;

    PRIMARY.forEach((src) => {
      html += `<tr><td class="left">${src}</td>`;
      cols.forEach(([t, s]) => {
        const r = lookup.get(`${src}|${t}|${s}`);
        const d = Number(r.envigraph_minus_enviformer);
        const cls = d > 0 ? "pos" : (d < 0 ? "neg" : "");
        const isBest = Math.abs(d - colBest.get(`${t}|${s}`)) < 1e-12;
        html += `<td class="${cls}" style="${isBest ? "text-decoration:underline;text-underline-offset:3px;" : ""}">${fmtSigned(d)}</td>`;
      });
      html += `</tr>`;
    });

    html += `</tbody></table><div class="table-note">&Delta; = enviGraph minus enviFormer mean PR-AUC under identical pretraining source and pathway folds. Positive (teal) favours enviGraph; negative (rust) favours enviFormer. Underlined entries mark the source most favourable to enviGraph in each column.</div>`;
    return html;
  }

  const mount = document.getElementById("results-table-mount");
  if (!mount) return;

  fetch("assets/data/results.json")
    .then((res) => res.json())
    .then((data) => {
      const prRows = [
        ...data.fine_tuned_pr_auc,
        ...data.ps_metrics.filter((r) => r.metric === "pr_auc"),
      ];
      const topkRows = [
        ...data.fine_tuned_topk,
        ...data.ps_metrics.filter((r) => r.metric === "top_1_acc" || r.metric === "top_5_acc"),
      ];

      const views = {
        "pr-auc": () => buildMatrix(
          prRows,
          [...PRIMARY, ...PS],
          [["single", "pr_auc"], ["multi", "pr_auc"]],
          ["Single &uarr;", "Multi &uarr;"],
          "Mean &plusmn; sample SD across 10 pathway-aware folds. Bold highlights the column leader separately within the four primary pretraining sources (top) and within the additional PS ablation conditions (bottom)."
        ),
        "topk": () => buildMatrix(
          topkRows,
          [...PRIMARY, ...PS],
          [["single", "top_1_acc"], ["single", "top_5_acc"]],
          ["Top-1 &uarr;", "Top-5 &uarr;"],
          "Single-generation exact component-set Top-1 and Top-5 accuracy (mean &plusmn; sample SD across 10 folds). Bold marks the column leader separately among the four primary sources and among the PS conditions."
        ),
        "source-effect": () => buildSourceEffect(data.source_comparison),
        "matched-arch": () => buildMatchedArch(data.matched_architecture),
      };

      const renderTab = (key) => {
        mount.innerHTML = views[key]();
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.tab === key);
        });
      };

      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => renderTab(btn.dataset.tab));
      });
      renderTab("pr-auc");
    })
    .catch(() => {
      mount.innerHTML = '<div class="table-note">Unable to load <code>assets/data/results.json</code>. Serve <code>docs/</code> over HTTP(S) to view interactive tables.</div>';
    });
})();
