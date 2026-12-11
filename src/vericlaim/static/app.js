(() => {
  const ALLOWED_EXTENSIONS = new Set([".pdf", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".txt", ".md"]);
  const MAX_FILE_BYTES = 10 * 1024 * 1024;

  const state = {
    claims: [],
    selectedFiles: [],
  };

  const banner = document.getElementById("global-banner");
  const claimsTbody = document.getElementById("claims-tbody");
  const claimsCountLabel = document.getElementById("claims-count-label");
  const evalPanel = document.getElementById("eval-panel");
  const evalMetrics = document.getElementById("eval-metrics");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("f-files");
  const fileListEl = document.getElementById("file-preview-list");
  const submitForm = document.getElementById("submit-claim-form");

  function showBanner(message, type = "loading") {
    banner.textContent = message;
    banner.className = `banner ${type}`;
  }

  function hideBanner() {
    banner.className = "banner hidden";
    banner.textContent = "";
  }

  function switchView(viewId) {
    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("hidden", el.id !== viewId);
      el.classList.toggle("active", el.id === viewId);
    });
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isActive = btn.dataset.view === viewId;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  function decisionBadgeClass(decision, route) {
    if (route === "fraud_review") return "badge-fraud";
    if (route === "human_review" || decision === "undetermined") return "badge-human";
    if (decision === "covered") return "badge-covered";
    if (decision === "not_covered") return "badge-not-covered";
    return "";
  }

  function formatDecisionLabel(decision, route) {
    if (route === "fraud_review") return "Revue fraude";
    if (decision === "covered") return "Covered";
    if (decision === "not_covered") return "Not Covered";
    if (decision === "undetermined") return "Human Review";
    return "En attente";
  }

  function formatAmount(val) {
    if (val === null || val === undefined) return "Non applicable";
    return `${Number(val).toFixed(2)} EUR`;
  }

  function updateKpis(claims) {
    const total = claims.length;
    const covered = claims.filter((c) => c.decision === "covered").length;
    const human = claims.filter((c) => c.route === "human_review").length;
    const fraud = claims.filter((c) => c.route === "fraud_review").length;
    const notCovered = claims.filter((c) => c.decision === "not_covered").length;

    document.getElementById("kpi-total").textContent = String(total);
    document.getElementById("kpi-covered").textContent = String(covered);
    document.getElementById("kpi-human").textContent = String(human);
    document.getElementById("kpi-fraud").textContent = String(fraud);
    document.getElementById("kpi-not-covered").textContent = String(notCovered);
  }

  function renderClaimsTable(claims) {
    claimsCountLabel.textContent = `${claims.length} dossier(s)`;
    if (!claims.length) {
      claimsTbody.innerHTML = '<tr><td colspan="8" class="empty-cell">Aucun dossier disponible.</td></tr>';
      return;
    }

    claimsTbody.innerHTML = "";
    claims.forEach((row) => {
      const tr = document.createElement("tr");
      const decLabel = row.decision ? formatDecisionLabel(row.decision, row.route) : "—";
      const badgeCls = row.decision ? decisionBadgeClass(row.decision, row.route) : "";
      const fraudText = row.fraud_score !== null && row.fraud_score !== undefined ? Number(row.fraud_score).toFixed(2) : "—";
      const payoutText = row.status === "evaluated" ? formatAmount(row.eligible_amount_eur) : "—";

      tr.innerHTML = `
        <td><strong></strong></td>
        <td></td>
        <td><span class="badge"></span></td>
        <td><span class="badge ${badgeCls}"></span></td>
        <td></td>
        <td></td>
        <td></td>
        <td><button type="button" class="btn btn-secondary btn-sm"></button></td>
      `;
      const cells = tr.querySelectorAll("td");
      cells[0].querySelector("strong").textContent = row.claim_id;
      cells[1].textContent = row.source;
      cells[2].querySelector("span").textContent = row.status === "evaluated" ? "Évalué" : "En attente";
      cells[3].querySelector("span").textContent = decLabel;
      cells[4].textContent = row.route || "—";
      cells[5].textContent = fraudText;
      cells[6].textContent = payoutText;

      const btn = cells[7].querySelector("button");
      btn.textContent = row.status === "evaluated" ? "Consulter" : "Évaluer";
      btn.addEventListener("click", () => evaluateAndOpenClaim(row.claim_id));
      claimsTbody.appendChild(tr);
    });
  }

  async function loadClaims() {
    try {
      const resp = await fetch("/claims");
      if (!resp.ok) throw new Error(`Erreur HTTP ${resp.status}`);
      const data = await resp.json();
      state.claims = data.claims || [];
      updateKpis(state.claims);
      renderClaimsTable(state.claims);
    } catch (err) {
      showBanner(`Impossible de charger les dossiers : ${err.message}`, "error");
    }
  }

  async function evaluateAndOpenClaim(claimId) {
    showBanner(`Traitement du dossier ${claimId} en cours…`, "loading");
    try {
      const resp = await fetch(`/claims/${encodeURIComponent(claimId)}/evaluate`);
      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail?.message || `Erreur HTTP ${resp.status}`);
      }
      const traceId = resp.headers.get("X-Trace-Id");
      const data = await resp.json();
      await renderClaimDetail(data, traceId);
      await loadClaims();
      switchView("view-detail");
      showBanner(`Dossier ${claimId} arbitré avec succès.`, "success");
    } catch (err) {
      showBanner(`Échec de l'évaluation : ${err.message}`, "error");
    }
  }

  async function renderClaimDetail(payload, traceId) {
    document.getElementById("detail-empty").classList.add("hidden");
    document.getElementById("detail-content").classList.remove("hidden");

    const decision = payload.decision || {};
    const store = payload.evidence_store || {};
    const claimId = payload.claim_id || decision.claim_id || store.claim_id || "—";

    document.getElementById("det-claim-id").textContent = claimId;
    document.getElementById("det-trace-line").textContent = traceId ? `Trace ID : ${traceId}` : "Trace ID : Non disponible";

    const decBadge = document.getElementById("det-decision-badge");
    decBadge.textContent = formatDecisionLabel(decision.decision, decision.route);
    decBadge.className = `badge ${decisionBadgeClass(decision.decision, decision.route)}`;

    const routeBadge = document.getElementById("det-route-badge");
    routeBadge.textContent = `Route : ${decision.route || "—"}`;
    routeBadge.className = "badge";

    document.getElementById("det-payout").textContent = formatAmount(decision.eligible_amount_eur);

    const fraudScore = Number(decision.fraud_score ?? store.fraud?.score ?? 0);
    document.getElementById("det-fraud-score").textContent = fraudScore.toFixed(2);
    document.getElementById("det-fraud-bar").style.width = `${Math.min(100, Math.max(0, fraudScore * 100))}%`;

    const confScore = Number(decision.confidence ?? 0);
    document.getElementById("det-confidence").textContent = `${(confScore * 100).toFixed(0)} %`;
    document.getElementById("det-conf-bar").style.width = `${Math.min(100, Math.max(0, confScore * 100))}%`;

    document.getElementById("det-rationale").textContent = decision.explanation || "Aucune justification disponible.";

    const citContainer = document.getElementById("det-citations");
    citContainer.innerHTML = "";
    const citations = decision.citations || [];
    if (!citations.length) {
      citContainer.innerHTML = '<span class="muted">Aucune citation enregistrée.</span>';
    } else {
      citations.forEach((c) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = c;
        citContainer.appendChild(chip);
      });
    }

    const sigList = document.getElementById("det-signals");
    sigList.innerHTML = "";
    const signals = decision.fraud_signals || store.fraud?.signals || [];
    if (!signals.length) {
      sigList.innerHTML = '<li class="signal-item">Aucun signal enregistré.</li>';
    } else {
      signals.forEach((sig) => {
        const li = document.createElement("li");
        li.className = "signal-item";
        li.textContent = sig;
        sigList.appendChild(li);
      });
    }

    const evTbody = document.getElementById("det-evidences");
    evTbody.innerHTML = "";
    const evidences = store.evidences || [];
    if (!evidences.length) {
      evTbody.innerHTML = '<tr><td colspan="5" class="empty-cell">Aucune preuve extraite.</td></tr>';
    } else {
      evidences.forEach((ev) => {
        const tr = document.createElement("tr");
        tr.innerHTML = "<td><code></code></td><td></td><td></td><td></td><td></td>";
        const tds = tr.querySelectorAll("td");
        tds[0].querySelector("code").textContent = ev.evidence_id;
        tds[1].textContent = ev.source_type;
        tds[2].textContent = ev.source_ref || "—";
        tds[3].textContent = Number(ev.confidence).toFixed(2);
        tds[4].textContent = ev.claim;
        evTbody.appendChild(tr);
      });
    }

    document.getElementById("det-letter").textContent = payload.letter || "Aucune lettre générée.";

    const timeline = document.getElementById("det-audit-timeline");
    const auditCount = document.getElementById("det-audit-count");
    timeline.innerHTML = "";
    if (!traceId) {
      auditCount.textContent = "Trace indisponible";
      return;
    }

    try {
      const auditResp = await fetch(`/audit/${encodeURIComponent(traceId)}`);
      if (!auditResp.ok) throw new Error(`HTTP ${auditResp.status}`);
      const journey = await auditResp.json();
      const events = journey.events || [];
      auditCount.textContent = `${events.length} événement(s)`;
      events.forEach((ev) => {
        const li = document.createElement("li");
        li.className = "timeline-item";
        const dur = ev.duration_ms !== null && ev.duration_ms !== undefined ? ` (${ev.duration_ms.toFixed(2)} ms)` : "";
        const ruleTxt = ev.rule_id ? ` | Règle: ${ev.rule_id}` : "";
        const evIds = ev.evidence_ids && ev.evidence_ids.length ? `Preuves: ${ev.evidence_ids.join(", ")}` : "Aucune preuve associée";
        li.innerHTML = `
          <div class="timeline-meta">
            <span></span>
            <span class="muted"></span>
          </div>
          <div class="muted"></div>
        `;
        const spans = li.querySelectorAll(".timeline-meta span");
        spans[0].textContent = `${ev.stage} — ${ev.status}${dur}${ruleTxt}`;
        spans[1].textContent = ev.timestamp_utc;
        li.querySelectorAll("div")[1].textContent = evIds;
        timeline.appendChild(li);
      });
    } catch (err) {
      auditCount.textContent = "Erreur Audit Trail";
      timeline.innerHTML = `<li class="timeline-item">Impossible de charger l'Audit Trail (${err.message}).</li>`;
    }
  }

  function validateSelectedFile(file) {
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      return `Extension non autorisée pour '${file.name}'.`;
    }
    if (file.size <= 0) {
      return `Le fichier '${file.name}' est vide.`;
    }
    if (file.size > MAX_FILE_BYTES) {
      return `Le fichier '${file.name}' dépasse la limite de 10 Mo.`;
    }
    return null;
  }

  function renderFilePreview() {
    fileListEl.innerHTML = "";
    state.selectedFiles.forEach((file, index) => {
      const li = document.createElement("li");
      li.className = "file-item";
      const sizeKb = (file.size / 1024).toFixed(1);
      li.innerHTML = `<span></span><button type="button" class="btn btn-ghost">Retirer</button>`;
      li.querySelector("span").textContent = `${file.name} (${sizeKb} Ko)`;
      li.querySelector("button").addEventListener("click", () => {
        state.selectedFiles.splice(index, 1);
        renderFilePreview();
      });
      fileListEl.appendChild(li);
    });
  }

  function handleFiles(fileList) {
    hideBanner();
    for (const file of fileList) {
      const err = validateSelectedFile(file);
      if (err) {
        showBanner(err, "error");
        return;
      }
      if (!state.selectedFiles.some((f) => f.name === file.name)) {
        state.selectedFiles.push(file);
      }
    }
    renderFilePreview();
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => handleFiles(e.target.files));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFiles(e.dataTransfer.files);
  });

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const res = String(reader.result || "");
        const b64 = res.includes(",") ? res.split(",", 2)[1] : res;
        resolve(b64);
      };
      reader.onerror = () => reject(new Error(`Lecture impossible pour '${file.name}'`));
      reader.readAsDataURL(file);
    });
  }

  submitForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.selectedFiles.length) {
      showBanner("Veuillez joindre au moins un document ou une image.", "error");
      return;
    }
    const coverages = Array.from(submitForm.querySelectorAll('input[name="coverage"]:checked')).map((el) => el.value);
    if (!coverages.length) {
      showBanner("Veuillez sélectionner au moins une garantie.", "error");
      return;
    }

    const submitBtn = document.getElementById("btn-submit-claim");
    submitBtn.disabled = true;
    showBanner("Envoi et analyse du dossier en cours…", "loading");

    try {
      const attachments = await Promise.all(
        state.selectedFiles.map(async (file) => ({
          filename: file.name,
          content_base64: await readFileAsBase64(file),
        }))
      );

      const limitVal = document.getElementById("f-limit").value.trim();
      const declaredVal = document.getElementById("f-declared-at").value.trim();

      const payload = {
        claim_id: document.getElementById("f-claim-id").value.trim(),
        incident: {
          date: document.getElementById("f-incident-date").value,
          type: document.getElementById("f-incident-type").value,
          description: document.getElementById("f-description").value.trim(),
          estimated_amount_eur: Number(document.getElementById("f-amount").value),
        },
        policy: {
          policy_id: document.getElementById("f-policy-id").value.trim(),
          effective_from: document.getElementById("f-eff-from").value,
          effective_to: document.getElementById("f-eff-to").value,
          coverage: coverages,
          deductible_eur: Number(document.getElementById("f-deductible").value),
        },
        attachments,
      };
      if (limitVal !== "") payload.policy.coverage_limit_eur = Number(limitVal);
      if (declaredVal !== "") payload.declared_at = `${declaredVal}T10:00:00Z`;

      const resp = await fetch("/claims/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(body.detail?.message || `Erreur HTTP ${resp.status}`);
      }

      await renderClaimDetail(body, body.trace_id || resp.headers.get("X-Trace-Id"));
      await loadClaims();
      switchView("view-detail");
      showBanner(`Dossier ${body.claim_id} traité avec succès.`, "success");
    } catch (err) {
      showBanner(`Erreur lors de la soumission : ${err.message}`, "error");
    } finally {
      submitBtn.disabled = false;
    }
  });

  document.getElementById("btn-refresh-claims").addEventListener("click", loadClaims);
  document.getElementById("btn-close-eval").addEventListener("click", () => evalPanel.classList.add("hidden"));
  document.getElementById("btn-run-eval").addEventListener("click", async () => {
    showBanner("Exécution de la suite d'évaluation (14 cas)…", "loading");
    try {
      const resp = await fetch("/evaluation/report");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const r = await resp.json();
      evalMetrics.innerHTML = `
        <div class="eval-item"><span class="muted">Cas évalués</span><strong>${r.total_cases}</strong></div>
        <div class="eval-item"><span class="muted">Decision Accuracy</span><strong>${(r.decision_accuracy * 100).toFixed(1)} %</strong></div>
        <div class="eval-item"><span class="muted">Route Accuracy</span><strong>${(r.route_accuracy * 100).toFixed(1)} %</strong></div>
        <div class="eval-item"><span class="muted">Citations valides</span><strong>${(r.valid_citation_rate * 100).toFixed(1)} %</strong></div>
        <div class="eval-item"><span class="muted">F1 Fraude</span><strong>${r.fraud_metrics.f1.toFixed(2)}</strong></div>
        <div class="eval-item"><span class="muted">Latence moy.</span><strong>${r.latency_ms.avg.toFixed(1)} ms</strong></div>
      `;
      evalPanel.classList.remove("hidden");
      hideBanner();
    } catch (err) {
      showBanner(`Erreur d'évaluation : ${err.message}`, "error");
    }
  });

  loadClaims();
})();
