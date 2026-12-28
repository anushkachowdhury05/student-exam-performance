(function () {
  "use strict";

  const DATA = window.MODEL_DATA;
  if (!DATA) {
    document.body.innerHTML =
      '<div style="padding:40px;font-family:sans-serif"><h2>Missing model data</h2><p>Run <code>python train_and_analyze.py</code> first to generate <code>static/data.js</code>.</p></div>';
    return;
  }

  const ds = DATA.dataset;
  const fullModel = DATA.models.full_math;
  const profileModels = DATA.models.profile_only;
  const means = ds.feature_means;

  let currentMode = "full";

  // Elements
  const readingInput = document.getElementById("reading-score");
  const writingInput = document.getElementById("writing-score");
  const readingVal = document.getElementById("reading-val");
  const writingVal = document.getElementById("writing-val");
  const genderSelect = document.getElementById("gender");
  const testPrepSelect = document.getElementById("test-prep");
  const lunchSelect = document.getElementById("lunch");
  const parentEduSelect = document.getElementById("parent-edu");
  const modeNote = document.getElementById("mode-note");
  const profileSummary = document.getElementById("profile-summary");

  // Populate parental education dropdown
  DATA.edu_options.forEach((opt) => {
    const el = document.createElement("option");
    el.value = String(opt.value);
    el.textContent = opt.label;
    if (opt.value === 2) el.selected = true;
    parentEduSelect.appendChild(el);
  });

  // Fill top KPIs & meta pills
  document.getElementById("meta-dataset-size").textContent = `${ds.rows.toLocaleString()} records`;
  document.getElementById("meta-model-r2").textContent = `Test R² ${fullModel.metrics.test.r2.toFixed(2)}`;
  document.getElementById("kpi-rows").textContent = ds.rows.toLocaleString();
  document.getElementById("kpi-missing").textContent = `${ds.missing_values} missing values`;
  document.getElementById("kpi-math").textContent = ds.avg_math.toFixed(1);
  document.getElementById("kpi-rw").textContent = `Reading ${ds.avg_reading.toFixed(1)} · Writing ${ds.avg_writing.toFixed(1)}`;
  document.getElementById("kpi-prep-lift").textContent = `+${ds.test_prep_lift_avg.toFixed(1)} pts`;
  document.getElementById("kpi-r2").textContent = fullModel.metrics.test.r2.toFixed(2);
  document.getElementById("kpi-mae").textContent = `Test R² · MAE ±${fullModel.metrics.test.mae.toFixed(1)} pts`;

  // Populate key findings cards
  const findings = [
    {
      title: "Test prep adds real points",
      text: `Students who completed test prep averaged +${ds.test_prep_lift_avg.toFixed(1)} points overall (+${ds.test_prep_lift_writing.toFixed(1)} in Writing, +${ds.test_prep_lift_math.toFixed(1)} in Math).`,
    },
    {
      title: "Scores move closely together",
      text: `Reading and Writing correlate strongly (r = ${ds.corr_reading_writing.toFixed(2)}), and Reading strongly tracks Math (r = ${ds.corr_math_reading.toFixed(2)}).`,
    },
    {
      title: "Background differences show up",
      text: `Standard-lunch students averaged +${ds.lunch_lift_avg.toFixed(1)} points higher overall, and Master's vs. Some High School parental education spans +${(ds.edu_high_avg - ds.edu_low_avg).toFixed(1)} pts.`,
    },
  ];
  document.getElementById("findings-grid").innerHTML = findings
    .map((f) => `<div class="finding-box"><strong>${f.title}</strong><p>${f.text}</p></div>`)
    .join("");

  // Populate EDA chart takeaways
  document.getElementById("takeaway-dist").textContent =
    `All three subjects follow roughly bell-shaped distributions centered near ${ds.avg_math.toFixed(1)} (Math), ${ds.avg_reading.toFixed(1)} (Reading), and ${ds.avg_writing.toFixed(1)} (Writing).`;
  document.getElementById("takeaway-prep").textContent =
    `Completing the test preparation course raises every subject: +${ds.test_prep_lift_math.toFixed(1)} in Math, +${ds.test_prep_lift_reading.toFixed(1)} in Reading, and +${ds.test_prep_lift_writing.toFixed(1)} in Writing.`;
  document.getElementById("takeaway-edu").textContent =
    `Average overall score climbs steadily with parental education level, from ${ds.edu_low_avg.toFixed(1)} (Some High School) to ${ds.edu_high_avg.toFixed(1)} (Master's).`;
  document.getElementById("takeaway-lunch").textContent =
    `Standard lunch students score ${ds.lunch_lift_avg.toFixed(1)} points higher on average. By gender, males average higher in Math (${ds.male_math_avg.toFixed(1)} vs ${ds.female_math_avg.toFixed(1)}), while females lead in Writing (${ds.female_writing_avg.toFixed(1)} vs ${ds.male_writing_avg.toFixed(1)}).`;
  document.getElementById("takeaway-corr").textContent =
    `Math, Reading, and Writing share strong positive correlations (r = ${ds.corr_math_reading.toFixed(2)}–${ds.corr_reading_writing.toFixed(2)}). Lunch type and test prep show moderate positive correlation with all three scores.`;

  // Helper: score band
  function getBand(score) {
    if (score >= 85) return { text: "Strong Performance (85+)", cls: "result-band strong" };
    if (score >= 70) return { text: "Above Average (70–84)", cls: "result-band" };
    if (score >= 55) return { text: "Average Range (55–69)", cls: "result-band" };
    return { text: "Needs Extra Support (<55)", cls: "result-band developing" };
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function getFeatures() {
    return {
      reading_score: Number(readingInput.value),
      writing_score: Number(writingInput.value),
      is_male: genderSelect.value === "male" ? 1 : 0,
      standard_lunch: lunchSelect.value === "standard" ? 1 : 0,
      test_prep_completed: testPrepSelect.value === "completed" ? 1 : 0,
      parent_edu_level: Number(parentEduSelect.value),
    };
  }

  function predictLinear(model, feats) {
    let total = model.intercept;
    for (const [k, w] of Object.entries(model.weights)) {
      total += w * feats[k];
    }
    return total;
  }

  const FEATURE_LABELS = {
    reading_score: "Reading score",
    writing_score: "Writing score",
    is_male: "Gender",
    standard_lunch: "Lunch type",
    test_prep_completed: "Test prep course",
    parent_edu_level: "Parent education",
  };

  function renderFactors(weights, feats) {
    const items = Object.keys(weights).map((key) => {
      const diff = (feats[key] - means[key]) * weights[key];
      return { name: FEATURE_LABELS[key] || key, diff };
    });

    items.sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff));
    const maxAbs = Math.max(4, ...items.map((x) => Math.abs(x.diff)));

    document.getElementById("factor-breakdown").innerHTML = items
      .map((item) => {
        const pct = Math.min(48, (Math.abs(item.diff) / maxAbs) * 48);
        const isPos = item.diff >= 0.05;
        const isNeg = item.diff <= -0.05;
        const left = isPos ? 50 : 50 - pct;
        const barClass = isPos ? "pos" : "neg";
        const deltaClass = isPos ? "pos" : isNeg ? "neg" : "neutral";
        const sign = item.diff > 0.04 ? "+" : "";
        const formatted = Math.abs(item.diff) < 0.05 ? "0.0" : `${sign}${item.diff.toFixed(1)}`;
        return `
          <div class="factor-row">
            <span class="factor-name">${item.name}</span>
            <div class="factor-track">
              <div class="factor-zero"></div>
              <div class="factor-fill ${barClass}" style="left:${left}%;width:${isPos || isNeg ? pct : 0}%"></div>
            </div>
            <span class="factor-delta ${deltaClass}">${formatted}</span>
          </div>
        `;
      })
      .join("");
  }

  function updatePrediction() {
    readingVal.textContent = readingInput.value;
    writingVal.textContent = writingInput.value;
    const feats = getFeatures();

    if (currentMode === "full") {
      const raw = predictLinear(fullModel, feats);
      const score = clamp(raw, 0, 100);
      const mae = fullModel.metrics.test.mae;
      const lo = clamp(score - mae, 0, 100);
      const hi = clamp(score + mae, 0, 100);

      document.getElementById("result-label").textContent = "Predicted Math Score";
      document.getElementById("result-score").textContent = score.toFixed(1);
      document.getElementById("result-range").textContent = `${lo.toFixed(0)} – ${hi.toFixed(0)}`;
      const band = getBand(score);
      const bandEl = document.getElementById("result-band");
      bandEl.textContent = band.text;
      bandEl.className = band.cls;

      document.getElementById("score-bar-fill").style.width = `${score}%`;
      document.getElementById("score-bar-avg").style.left = `${ds.avg_math}%`;
      document.getElementById("score-bar-avg-label").textContent = `Dataset Math avg: ${ds.avg_math.toFixed(1)}`;
      profileSummary.classList.add("hidden");

      modeNote.textContent =
        `Full model uses Reading, Writing, and student profile (Test R² = ${fullModel.metrics.test.r2.toFixed(2)}, MAE = ±${mae.toFixed(1)} pts).`;
      renderFactors(fullModel.weights, feats);
    } else {
      const mMath = clamp(predictLinear(profileModels.models.math, feats), 0, 100);
      const mRead = clamp(predictLinear(profileModels.models.reading, feats), 0, 100);
      const mWrite = clamp(predictLinear(profileModels.models.writing, feats), 0, 100);
      const overall = (mMath + mRead + mWrite) / 3;
      const mae = profileModels.metrics.math.test.mae;

      document.getElementById("result-label").textContent = "Estimated Math Score (Pre-Exam)";
      document.getElementById("result-score").textContent = mMath.toFixed(1);
      document.getElementById("result-range").textContent = `${clamp(mMath - mae, 0, 100).toFixed(0)} – ${clamp(mMath + mae, 0, 100).toFixed(0)}`;
      const band = getBand(mMath);
      const bandEl = document.getElementById("result-band");
      bandEl.textContent = band.text;
      bandEl.className = band.cls;

      document.getElementById("prof-math").textContent = mMath.toFixed(1);
      document.getElementById("prof-reading").textContent = mRead.toFixed(1);
      document.getElementById("prof-writing").textContent = mWrite.toFixed(1);
      document.getElementById("prof-overall").textContent = overall.toFixed(1);
      profileSummary.classList.remove("hidden");

      document.getElementById("score-bar-fill").style.width = `${mMath}%`;
      document.getElementById("score-bar-avg").style.left = `${ds.avg_math}%`;
      document.getElementById("score-bar-avg-label").textContent = `Dataset Math avg: ${ds.avg_math.toFixed(1)}`;

      modeNote.textContent =
        `Baseline uses only pre-exam profile fields (no Reading/Writing leakage). Honest Test R² = ${profileModels.metrics.math.test.r2.toFixed(2)}, MAE = ±${mae.toFixed(1)} pts.`;
      renderFactors(profileModels.models.math.weights, feats);
    }
  }

  // Mode switch
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentMode = btn.dataset.mode;
      document.querySelectorAll(".practice-only").forEach((el) => {
        el.classList.toggle("hidden", currentMode === "profile");
      });
      updatePrediction();
    });
  });

  // Quick presets
  const PRESETS = {
    average: { reading: 68, writing: 67, gender: "female", prep: "none", lunch: "standard", edu: "2" },
    prepared: { reading: 88, writing: 89, gender: "female", prep: "completed", lunch: "standard", edu: "5" },
    support: { reading: 50, writing: 48, gender: "male", prep: "none", lunch: "free/reduced", edu: "0" },
  };
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      readingInput.value = p.reading;
      writingInput.value = p.writing;
      genderSelect.value = p.gender;
      testPrepSelect.value = p.prep;
      lunchSelect.value = p.lunch;
      parentEduSelect.value = p.edu;
      updatePrediction();
    });
  });

  [readingInput, writingInput, genderSelect, testPrepSelect, lunchSelect, parentEduSelect].forEach((el) => {
    el.addEventListener("input", updatePrediction);
    el.addEventListener("change", updatePrediction);
  });

  // Model Evaluation tables
  const metricsRows = [
    {
      name: "Full Math Predictor",
      features: "Reading, Writing + Profile (6)",
      m: fullModel.metrics,
    },
    {
      name: "Pre-Exam Baseline (Math)",
      features: "Profile only (4)",
      m: profileModels.metrics.math,
    },
    {
      name: "Pre-Exam Baseline (Reading)",
      features: "Profile only (4)",
      m: profileModels.metrics.reading,
    },
    {
      name: "Pre-Exam Baseline (Writing)",
      features: "Profile only (4)",
      m: profileModels.metrics.writing,
    },
  ];
  document.getElementById("metrics-tbody").innerHTML = metricsRows
    .map(
      (r) => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td>${r.features}</td>
        <td class="mono">${r.m.train.r2.toFixed(3)}</td>
        <td class="mono"><strong>${r.m.test.r2.toFixed(3)}</strong></td>
        <td class="mono">±${r.m.test.mae.toFixed(2)} pts</td>
        <td class="mono">${r.m.test.rmse.toFixed(2)} pts</td>
      </tr>`
    )
    .join("");

  // Equation box & weights table
  const w = fullModel.weights;
  const fmtSigned = (n) => `${n >= 0 ? "+ " : "− "}${Math.abs(n).toFixed(2)}`;
  document.getElementById("equation-box").textContent =
    `math_score = ${fullModel.intercept.toFixed(2)} ` +
    `${fmtSigned(w.reading_score)}·reading ${fmtSigned(w.writing_score)}·writing ` +
    `${fmtSigned(w.is_male)}·is_male ${fmtSigned(w.standard_lunch)}·std_lunch ` +
    `${fmtSigned(w.test_prep_completed)}·test_prep ${fmtSigned(w.parent_edu_level)}·parent_edu`;

  const WEIGHT_NOTES = {
    reading_score: "Points added to predicted Math per +1 Reading point (holding other factors constant).",
    writing_score: "Points added to predicted Math per +1 Writing point (holding other factors constant).",
    is_male: "Adjustment when gender is Male vs. Female at the same Reading/Writing scores.",
    standard_lunch: "Difference associated with Standard lunch vs. Free/Reduced lunch.",
    test_prep_completed: "Extra adjustment for completing test prep (most lift already shows in Reading/Writing).",
    parent_edu_level: "Adjustment per +1 step up in parental education (0 = Some High School, 5 = Master's).",
  };

  document.getElementById("weights-tbody").innerHTML =
    `<tr>
      <td><strong>Intercept (Base)</strong></td>
      <td class="mono">${fullModel.intercept.toFixed(3)}</td>
      <td>Starting baseline before adding feature terms.</td>
    </tr>` +
    Object.entries(w)
      .map(
        ([k, val]) => `
        <tr>
          <td><code>${k}</code></td>
          <td class="mono">${val >= 0 ? "+" : ""}${val.toFixed(3)}</td>
          <td>${WEIGHT_NOTES[k] || ""}</td>
        </tr>`
      )
      .join("");

  // Sample dataset table with filter
  const filterPrep = document.getElementById("filter-prep");
  function renderSampleRows() {
    const mode = filterPrep.value;
    const rows = DATA.sample_rows.filter((r) => mode === "all" || r.test_prep === mode);
    document.getElementById("sample-tbody").innerHTML = rows
      .map(
        (r) => `
        <tr>
          <td>${r.gender}</td>
          <td>${r.group}</td>
          <td>${r.parent_edu}</td>
          <td>${r.lunch}</td>
          <td><span class="badge ${r.test_prep === "completed" ? "badge-yes" : "badge-no"}">${r.test_prep}</span></td>
          <td class="mono">${r.math}</td>
          <td class="mono">${r.reading}</td>
          <td class="mono">${r.writing}</td>
          <td class="mono"><strong>${r.average.toFixed(1)}</strong></td>
        </tr>`
      )
      .join("");
  }
  filterPrep.addEventListener("change", renderSampleRows);
  renderSampleRows();

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });

  // Lightbox for charts
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCaption = document.getElementById("lightbox-caption");

  document.querySelectorAll(".zoomable-chart").forEach((img) => {
    img.addEventListener("click", () => {
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      lightboxCaption.textContent = img.alt;
      lightbox.classList.remove("hidden");
    });
  });

  function closeLightbox() {
    lightbox.classList.add("hidden");
  }
  document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
  document.getElementById("lightbox-close-bg").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // Initial prediction render
  updatePrediction();
})();
