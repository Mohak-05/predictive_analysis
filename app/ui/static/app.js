const form = document.getElementById("riskForm");
const predictBtn = document.getElementById("predictBtn");
const loadMetricsBtn = document.getElementById("loadMetricsBtn");
const simulateBtn = document.getElementById("simulateBtn");
const scenarioButtons = document.querySelectorAll(".scenario-btn");

const riskChip = document.getElementById("riskChip");
const probabilityVal = document.getElementById("probabilityVal");
const thresholdVal = document.getElementById("thresholdVal");
const reliabilityVal = document.getElementById("reliabilityVal");
const explanationText = document.getElementById("explanationText");
const contributorsList = document.getElementById("contributorsList");
const counterfactualText = document.getElementById("counterfactualText");
const simulationResult = document.getElementById("simulationResult");
const metricsOutput = document.getElementById("metricsOutput");

const SCENARIOS = {
  low_stable: {
    annual_inc: 140000,
    dti: 12,
    delinq_2yrs: 0,
    inq_last_6mths: 0,
    revol_util: 18,
    fico_range_low: 760,
    open_acc: 12,
    emp_length: "10+ years",
    verification_status: "Verified",
  },
  high_stressed: {
    annual_inc: 32000,
    dti: 42,
    delinq_2yrs: 2,
    inq_last_6mths: 5,
    revol_util: 88,
    fico_range_low: 590,
    open_acc: 5,
    emp_length: "< 1 year",
    verification_status: "Not Verified",
  },
  borderline_mixed: {
    annual_inc: 68000,
    dti: 30,
    delinq_2yrs: 0,
    inq_last_6mths: 2,
    revol_util: 54,
    fico_range_low: 670,
    open_acc: 9,
    emp_length: "4 years",
    verification_status: "Source Verified",
  },
  high_unverified: {
    annual_inc: 45000,
    dti: 37,
    delinq_2yrs: 1,
    inq_last_6mths: 4,
    revol_util: 79,
    fico_range_low: 620,
    open_acc: 7,
    emp_length: "2 years",
    verification_status: "Not Verified",
  },
};

function applyScenario(profile) {
  Object.entries(profile).forEach(([key, value]) => {
    const element = form.elements.namedItem(key);
    if (!element) {
      return;
    }
    element.value = String(value);
  });
}

function getPayload() {
  const formData = new FormData(form);
  return {
    annual_inc: Number(formData.get("annual_inc")),
    dti: Number(formData.get("dti")),
    delinq_2yrs: Number(formData.get("delinq_2yrs")),
    inq_last_6mths: Number(formData.get("inq_last_6mths")),
    revol_util: Number(formData.get("revol_util")),
    fico_range_low: Number(formData.get("fico_range_low")),
    open_acc: Number(formData.get("open_acc")),
    emp_length: String(formData.get("emp_length") || ""),
    verification_status: String(
      formData.get("verification_status") || "Not Verified",
    ),
  };
}

function setRiskVisual(label) {
  riskChip.classList.remove("high", "low");
  if (label === "High Risk") {
    riskChip.classList.add("high");
  }
  if (label === "Low Risk") {
    riskChip.classList.add("low");
  }
}

function renderResult(data) {
  riskChip.textContent = data.risk_label;
  setRiskVisual(data.risk_label);

  probabilityVal.textContent = `${(data.risk_probability * 100).toFixed(2)}%`;
  thresholdVal.textContent = `${(data.threshold_used * 100).toFixed(2)}%`;
  reliabilityVal.textContent = data.reliability_label;

  explanationText.textContent = data.local_explanation;

  contributorsList.innerHTML = "";
  const reasonCodes = data.reason_codes || [];
  if (reasonCodes.length > 0) {
    reasonCodes.slice(0, 5).forEach((reason) => {
      const li = document.createElement("li");
      const impact = (Number(reason.impact_share || 0) * 100).toFixed(1);
      li.textContent = `${reason.feature} (${reason.effect}, ${impact}% impact): ${reason.evidence}`;
      contributorsList.appendChild(li);
    });
  } else {
    (data.top_contributors || []).forEach(([feature, contribution]) => {
      const li = document.createElement("li");
      li.textContent = `${feature}: ${Number(contribution).toFixed(4)}`;
      contributorsList.appendChild(li);
    });
  }

  if (data.prescriptive_analysis && data.prescriptive_analysis.summary) {
    const primary = data.prescriptive_analysis.primary_action;
    if (primary && primary.feature) {
      counterfactualText.textContent = `${data.prescriptive_analysis.summary} Estimated change: ${Number(
        primary.required_percent_change,
      ).toFixed(2)}%.`;
    } else {
      counterfactualText.textContent = data.prescriptive_analysis.summary;
    }
  } else if (data.counterfactual && data.counterfactual.feature) {
    const c = data.counterfactual;
    counterfactualText.textContent = `To move toward Low Risk, adjust ${c.feature} from ${Number(
      c.current_value,
    ).toFixed(2)} to ${Number(c.recommended_value).toFixed(2)} (${Number(
      c.required_percent_change,
    ).toFixed(2)}% change).`;
  } else if (data.counterfactual && data.counterfactual.message) {
    counterfactualText.textContent = data.counterfactual.message;
  } else {
    counterfactualText.textContent =
      "No single actionable change was identified from the current profile.";
  }
}

async function requestJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed with status ${response.status}`);
  }

  return response.json();
}

predictBtn.addEventListener("click", async () => {
  try {
    predictBtn.disabled = true;
    predictBtn.textContent = "Evaluating...";

    const payload = getPayload();
    const data = await requestJson("/predict", payload);
    renderResult(data);
  } catch (error) {
    explanationText.textContent = `Error: ${error.message}`;
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Run Risk Assessment";
  }
});

simulateBtn.addEventListener("click", async () => {
  try {
    const payload = getPayload();
    payload.feature = document.getElementById("simFeature").value;
    payload.value = Number(document.getElementById("simValue").value);

    const data = await requestJson("/simulate", payload);
    const base = data.base;
    const sim = data.simulated;

    simulationResult.textContent = `Changing ${data.changed_feature} to ${data.changed_value} moves probability from ${(
      base.risk_probability * 100
    ).toFixed(2)}% (${base.risk_label}) to ${(
      sim.risk_probability * 100
    ).toFixed(2)}% (${sim.risk_label}).`;
  } catch (error) {
    simulationResult.textContent = `Simulation error: ${error.message}`;
  }
});

loadMetricsBtn.addEventListener("click", async () => {
  try {
    const [metricsResp, coefResp] = await Promise.all([
      fetch("/model/metrics"),
      fetch("/model/coefficients"),
    ]);

    const metrics = await metricsResp.json();
    const coefficients = await coefResp.json();

    const content = {
      metrics: metrics.metrics,
      metric_guide: metrics.metric_guide,
      top_coefficients: (coefficients.coefficients || []).slice(0, 7),
    };

    metricsOutput.textContent = JSON.stringify(content, null, 2);
  } catch (error) {
    metricsOutput.textContent = `Failed to load diagnostics: ${error.message}`;
  }
});

scenarioButtons.forEach((button) => {
  button.addEventListener("click", () => {
    const scenario = SCENARIOS[button.dataset.scenario];
    if (!scenario) {
      return;
    }

    applyScenario(scenario);
    predictBtn.click();
  });
});
