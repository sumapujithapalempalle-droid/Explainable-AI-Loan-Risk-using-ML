/* =====================================================================
   Explainable AI Loan Risk Dashboard - JavaScript
   Plain JavaScript only. Everything here is beginner-friendly demo logic:
     - Navigation between pages
     - Form validation
     - Transparent rule-based "demo risk" scoring (NOT a trained ML model)
     - Sample model comparison chart and table
   ===================================================================== */

/* ---------------------------------------------------------------------
   1. MODEL METRICS (actual test-set results from model_training/train_models.py)
   Source: model_training/model_comparison_results.json (80/20 stratified split,
   random_state=42, 9,000 rows, target=loan_default). Re-run the Python script
   after retraining to refresh these numbers.
   --------------------------------------------------------------------- */
const SAMPLE_MODELS = [
  { name: "Logistic Regression",             accuracy: 0.6533, precision: 0.5654, recall: 0.6531, f1: 0.6061, rocAuc: 0.7036 },
  { name: "Random Forest",                    accuracy: 0.6533, precision: 0.5880, recall: 0.5048, f1: 0.5432, rocAuc: 0.6856 },
  { name: "XGBoost",                          accuracy: 0.6411, precision: 0.5761, recall: 0.4585, f1: 0.5106, rocAuc: 0.6831 },
  { name: "LightGBM",                         accuracy: 0.6478, precision: 0.5854, recall: 0.4707, f1: 0.5219, rocAuc: 0.6811 },
  { name: "CatBoost",                         accuracy: 0.6489, precision: 0.5893, recall: 0.4626, f1: 0.5183, rocAuc: 0.6951 },
  { name: "Artificial Neural Network (ANN)",  accuracy: 0.6472, precision: 0.5958, recall: 0.4231, f1: 0.4948, rocAuc: 0.6912 }
];

const METRIC_LABELS = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  f1: "F1-score",
  rocAuc: "ROC-AUC"
};
const METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "rocAuc"];

/* ---------------------------------------------------------------------
   2. NAVIGATION
   --------------------------------------------------------------------- */
const pages = document.querySelectorAll(".page");
const navLinks = document.querySelectorAll(".nav-link");
const pageTitle = document.getElementById("page-title");
const sidebar = document.getElementById("sidebar");
const overlay = document.getElementById("sidebar-overlay");
const menuToggle = document.getElementById("menu-toggle");

const PAGE_TITLES = {
  overview: "Loan Risk Overview",
  student: "Student Loan Dashboard",
  business: "Business Loan Dashboard",
  salaried: "Salaried Employee Dashboard",
  models: "Model Comparison",
  about: "About Project"
};

function showPage(id) {
  pages.forEach(function (page) {
    page.classList.toggle("active", page.id === id);
  });
  navLinks.forEach(function (link) {
    link.classList.toggle("active", link.dataset.page === id);
  });
  pageTitle.textContent = PAGE_TITLES[id] || "Loan Risk Dashboard";
  closeMobileMenu();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function closeMobileMenu() {
  sidebar.classList.remove("open");
  overlay.classList.remove("show");
}

navLinks.forEach(function (link) {
  link.addEventListener("click", function () {
    showPage(link.dataset.page);
  });
});

document.querySelectorAll("[data-go]").forEach(function (button) {
  button.addEventListener("click", function () {
    showPage(button.dataset.go);
  });
});

menuToggle.addEventListener("click", function () {
  sidebar.classList.toggle("open");
  overlay.classList.toggle("show");
});
overlay.addEventListener("click", closeMobileMenu);
document.addEventListener("keydown", function (event) {
  if (event.key === "Escape") closeMobileMenu();
});

/* ---------------------------------------------------------------------
   3. FORM VALIDATION (required fields, valid numbers, min / max ranges)
   --------------------------------------------------------------------- */
function getFieldLabel(field) {
  const label = field.closest(".field").querySelector("label");
  return label.textContent.replace("*", "").trim();
}

function setFieldError(field, message) {
  field.closest(".field").classList.add("is-invalid");
  field.closest(".field").querySelector(".field-error").textContent = message;
}

function clearFieldError(field) {
  field.closest(".field").classList.remove("is-invalid");
  field.closest(".field").querySelector(".field-error").textContent = "";
}

function validateField(field) {
  const label = getFieldLabel(field);
  const value = field.value.trim();
  clearFieldError(field);

  // Browsers report non-numeric typing in a number input as "badInput"
  if (field.validity && field.validity.badInput) {
    setFieldError(field, label + " must be a valid number.");
    return false;
  }

  // Required check
  if (field.required && value === "") {
    setFieldError(field, "Please enter " + label + ".");
    return false;
  }

  // Numeric check
  if (field.dataset.type === "number" && value !== "") {
    if (!/^-?\d+(\.\d+)?$/.test(value)) {
      setFieldError(field, label + " must be a valid number (digits only).");
      return false;
    }
    const number = Number(value);
    if (field.dataset.min !== undefined && number < Number(field.dataset.min)) {
      setFieldError(field, label + " must be at least " + field.dataset.min + ".");
      return false;
    }
    if (field.dataset.max !== undefined && number > Number(field.dataset.max)) {
      setFieldError(field, label + " must not be more than " + field.dataset.max + ".");
      return false;
    }
    if (field.dataset.integer === "true" && !Number.isInteger(number)) {
      setFieldError(field, label + " must be a whole number.");
      return false;
    }
  }

  // Text check (names must not be blank or 1 character)
  if (field.dataset.type === "text" && value !== "" && value.length < 2) {
    setFieldError(field, label + " must contain at least 2 characters.");
    return false;
  }

  return true;
}

function validateForm(form) {
  const fields = form.querySelectorAll("[data-type]");
  const summary = document.getElementById(form.id.replace("-form", "-errors"));
  let invalidCount = 0;
  let firstInvalid = null;

  fields.forEach(function (field) {
    if (!validateField(field)) {
      invalidCount++;
      if (!firstInvalid) firstInvalid = field;
    }
  });

  if (invalidCount > 0) {
    summary.textContent = "Please fix " + invalidCount + " invalid field(s) highlighted below before calculating the demo risk.";
    summary.hidden = false;
    firstInvalid.focus();
    return false;
  }

  summary.hidden = true;
  summary.textContent = "";
  return true;
}

// Clear a field's error as soon as the user starts correcting it
document.querySelectorAll(".loan-form").forEach(function (form) {
  form.querySelectorAll("[data-type]").forEach(function (field) {
    field.addEventListener("input", function () {
      clearFieldError(field);
      const summary = document.getElementById(form.id.replace("-form", "-errors"));
      if (!summary.hidden) {
        const stillInvalid = Array.from(form.querySelectorAll("[data-type]")).some(function (item) {
          return item.closest(".field").classList.contains("is-invalid");
        });
        if (!stillInvalid) summary.hidden = true;
      }
    });
  });
});

/* ---------------------------------------------------------------------
   4. DEMO RISK SCORING (TRANSPARENT JAVASCRIPT RULES, NOT A REAL ML MODEL)
   Each rule adds or subtracts "demo risk points" and stores a plain reason.
   --------------------------------------------------------------------- */
function readNumber(data, key) {
  return Number(data.get(key));
}
function readText(data, key) {
  return String(data.get(key) || "").trim();
}

function addFactor(factors, name, points, reason) {
  if (points !== 0) {
    factors.push({ name: name, points: points, reason: reason });
  }
}

function addCommonFactors(factors, data) {
  const credit = readNumber(data, "credit");
  if (credit >= 750) {
    addFactor(factors, "Credit score", -15, "A strong credit score (750 or above) usually means a reliable repayment record.");
  } else if (credit >= 700) {
    addFactor(factors, "Credit score", -8, "A good credit score (700–749) moderately lowers demo risk.");
  } else if (credit >= 650) {
    addFactor(factors, "Credit score", 0, "");
  } else if (credit >= 600) {
    addFactor(factors, "Credit score", 12, "A below-average credit score (600–649) raises demo risk.");
  } else {
    addFactor(factors, "Credit score", 20, "A low credit score (below 600) strongly raises demo risk.");
  }

  const history = readText(data, "history");
  if (history === "Good") {
    addFactor(factors, "Repayment history", -12, "No previous missed payments is a positive signal.");
  } else if (history === "Average") {
    addFactor(factors, "Repayment history", 8, "1–2 previous missed payments suggest some repayment strain.");
  } else if (history === "Poor") {
    addFactor(factors, "Repayment history", 22, "3 or more missed payments are a strong warning sign.");
  } else if (history === "New") {
    addFactor(factors, "Repayment history", 3, "No previous loan means limited repayment history to judge.");
  }
}

function calculateStudentRisk(data) {
  const factors = [];
  addCommonFactors(factors, data);

  const age = readNumber(data, "age");
  const familyIncome = readNumber(data, "familyIncome");
  const courseFee = readNumber(data, "courseFee");
  const loan = readNumber(data, "loan");
  const guarantor = readText(data, "guarantor");

  if (loan > familyIncome * 2) {
    addFactor(factors, "Loan vs family income", 14, "The requested loan is more than twice the family's annual income.");
  } else if (loan > familyIncome) {
    addFactor(factors, "Loan vs family income", 7, "The loan exceeds one year of family income.");
  } else {
    addFactor(factors, "Loan vs family income", -6, "The loan is within one year of family income, which is more affordable.");
  }

  if (loan > courseFee * 3) {
    addFactor(factors, "Loan vs course fee", 5, "The loan is far larger than three years of course fees.");
  } else if (loan <= courseFee) {
    addFactor(factors, "Loan vs course fee", -3, "The loan is well matched to the annual course fee.");
  }

  if (guarantor === "Yes") {
    addFactor(factors, "Guarantor", -5, "A guarantor provides extra repayment security.");
  } else {
    addFactor(factors, "Guarantor", 3, "No guarantor is available as a backup.");
  }

  if (age < 20) {
    addFactor(factors, "Applicant age", 3, "A young applicant typically has a shorter credit history.");
  }

  return finishScore(factors);
}

function calculateBusinessRisk(data) {
  const factors = [];
  addCommonFactors(factors, data);

  const businessAge = readNumber(data, "businessAge");
  const revenue = readNumber(data, "revenue");
  const monthlyProfit = readNumber(data, "monthlyProfit");
  const loan = readNumber(data, "loan");
  const existingLoan = readNumber(data, "existingLoan");
  const collateral = readText(data, "collateral");

  if (loan > revenue) {
    addFactor(factors, "Loan vs business revenue", 14, "The loan is larger than the entire annual business revenue.");
  } else if (loan > revenue * 0.5) {
    addFactor(factors, "Loan vs business revenue", 7, "The loan is more than half of annual revenue.");
  } else {
    addFactor(factors, "Loan vs business revenue", -6, "The loan is a modest share of annual revenue.");
  }

  if (monthlyProfit <= 0) {
    addFactor(factors, "Monthly profit", 12, "Zero or negative monthly profit makes repayments difficult.");
  } else if (monthlyProfit < loan * 0.02) {
    addFactor(factors, "Monthly profit", 8, "Monthly profit is low compared with the requested loan.");
  } else if (monthlyProfit >= loan * 0.05) {
    addFactor(factors, "Monthly profit", -4, "Healthy monthly profit relative to the requested loan.");
  }

  if (existingLoan > revenue * 0.5) {
    addFactor(factors, "Existing loan", 8, "Existing loans already consume a large part of annual revenue.");
  } else if (existingLoan === 0) {
    addFactor(factors, "Existing loan", -3, "No existing business loan reduces the debt burden.");
  }

  if (businessAge >= 5) {
    addFactor(factors, "Business age", -5, "A business operating for 5+ years is more established.");
  } else if (businessAge < 2) {
    addFactor(factors, "Business age", 6, "A business younger than 2 years has less stability.");
  }

  if (collateral === "Yes") {
    addFactor(factors, "Collateral", -7, "Collateral gives the lender additional security.");
  } else {
    addFactor(factors, "Collateral", 4, "No collateral increases the potential loss if default occurs.");
  }

  return finishScore(factors);
}

function calculateSalariedRisk(data) {
  const factors = [];
  addCommonFactors(factors, data);

  const monthlySalary = readNumber(data, "monthlySalary");
  const monthlyExpenses = readNumber(data, "monthlyExpenses");
  const loan = readNumber(data, "loan");
  const existingDebt = readNumber(data, "existingDebt");
  const yearsEmployed = readNumber(data, "yearsEmployed");
  const employment = readText(data, "employment");

  const annualSalary = monthlySalary * 12;
  if (loan > annualSalary * 3) {
    addFactor(factors, "Loan vs annual salary", 14, "The loan is more than three times the annual salary.");
  } else if (loan > annualSalary) {
    addFactor(factors, "Loan vs annual salary", 7, "The loan is larger than one year of salary.");
  } else {
    addFactor(factors, "Loan vs annual salary", -6, "The loan is within one year of salary.");
  }

  if (monthlyExpenses > monthlySalary * 0.6) {
    addFactor(factors, "Monthly expenses", 10, "Expenses take up more than 60% of monthly salary.");
  } else if (monthlyExpenses <= monthlySalary * 0.35) {
    addFactor(factors, "Monthly expenses", -4, "Low living expenses leave more room for repayments.");
  }

  if (existingDebt > monthlySalary * 0.3) {
    addFactor(factors, "Existing debt", 8, "Current monthly debt is high relative to salary.");
  } else if (existingDebt === 0) {
    addFactor(factors, "Existing debt", -3, "No existing monthly debt lowers the repayment burden.");
  }

  if (yearsEmployed >= 5) {
    addFactor(factors, "Job stability", -5, "5 or more years in employment indicates stable income.");
  } else if (yearsEmployed < 1) {
    addFactor(factors, "Job stability", 5, "Less than one year in the current job is less stable.");
  }

  if (employment === "Government") {
    addFactor(factors, "Employment type", -4, "Government employment is treated as more stable in this demo.");
  } else if (employment === "Contract") {
    addFactor(factors, "Employment type", 4, "Contract employment can have less income certainty.");
  }

  return finishScore(factors);
}

// Start from a neutral 35 demo points, then clamp the final score to 5–95
function finishScore(factors) {
  const BASE_SCORE = 35;
  const total = factors.reduce(function (sum, item) {
    return sum + item.points;
  }, BASE_SCORE);
  const score = Math.max(5, Math.min(95, Math.round(total)));
  let category = "Low";
  if (score >= 60) category = "High";
  else if (score >= 30) category = "Medium";
  return { score: score, category: category, factors: factors };
}

/* ---------------------------------------------------------------------
   5. DISPLAY THE PREDICTION RESULT (with explanation and factor table)
   --------------------------------------------------------------------- */
function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showResult(form, result) {
  const categoryKey = form.dataset.category.toLowerCase(); // student / business / salaried
  const panel = document.getElementById(categoryKey + "-result");
  const levelClass = "risk-" + result.category.toLowerCase();
  const data = new FormData(form);
  const applicantName = escapeHtml(readText(data, "name"));

  // Sort factors by strength of impact so the most important appear first
  const sorted = result.factors.slice().sort(function (a, b) {
    return Math.abs(b.points) - Math.abs(a.points);
  });
  const topFactors = sorted.slice(0, 3);
  const increasing = sorted.filter(function (f) { return f.points > 0; });
  const decreasing = sorted.filter(function (f) { return f.points < 0; });

  // Plain-language explanation of WHY this category was given
  let explanation = "<p><strong>" + applicantName + "</strong> received a <strong>" + result.category +
    " demo risk</strong> of <strong>" + result.score + "%</strong> under the transparent rule score " +
    "(Low: below 30%, Medium: 30–59%, High: 60% and above).</p>";

  if (increasing.length > 0) {
    explanation += "<p><strong>Main factors increasing risk:</strong> " +
      increasing.slice(0, 2).map(function (f) {
        return escapeHtml(f.name) + " (+" + f.points + " demo points)";
      }).join(" and ") + ".</p>";
  }
  if (decreasing.length > 0) {
    explanation += "<p><strong>Main factors reducing risk:</strong> " +
      decreasing.slice(0, 2).map(function (f) {
        return escapeHtml(f.name) + " (" + f.points + " demo points)";
      }).join(" and ") + ".</p>";
  }
  explanation += "<p><strong>Why this category?</strong> The rules start at a neutral 35 demo points, " +
    "add points for warning signs, and subtract points for protective factors. The final total of " +
    result.score + " points falls in the <strong>" + result.category + "</strong> band.</p>";

  const factorRows = sorted.map(function (f) {
    let effect = "Increases risk";
    let impactClass = "impact-up";
    let pointsText = "+" + f.points;
    if (f.points < 0) {
      effect = "Decreases risk";
      impactClass = "impact-down";
      pointsText = String(f.points);
    }
    return "<tr><td>" + escapeHtml(f.name) + "</td><td>" + effect + "</td><td class='impact " +
      impactClass + "'>" + pointsText + " pts</td><td>" + escapeHtml(f.reason) + "</td></tr>";
  }).join("");

  panel.className = "result-panel " + levelClass;
  panel.innerHTML =
    "<div class='result-head'>" +
      "<div><h3>Demo loan risk assessment</h3><p>" + escapeHtml(form.dataset.category) +
      " applicant &bull; illustrative JavaScript rules</p></div>" +
      "<span class='risk-pill " + levelClass + "'>" + result.category + " risk</span>" +
    "</div>" +
    "<div class='result-stats'>" +
      "<div class='result-stat'><small>Predicted default risk (demo)</small><strong>" + result.score + "%</strong></div>" +
      "<div class='result-stat'><small>Risk category</small><strong>" + result.category + "</strong></div>" +
      "<div class='result-stat'><small>Top influence factor</small><strong style='font-size:15px'>" +
        (topFactors.length ? escapeHtml(topFactors[0].name) : "Neutral") + "</strong></div>" +
    "</div>" +
    "<div class='risk-meter'><div class='risk-meter-fill " + levelClass + "' style='width:" + result.score + "%'></div></div>" +
    "<div class='result-block'><h4>Why did this applicant get " + result.category + " risk?</h4>" +
      "<div class='explanation-box'>" + explanation + "</div></div>" +
    "<div class='result-block'><h4>Important factors affecting this demo result</h4>" +
      "<div class='table-wrap'><table class='factor-table'><thead><tr>" +
        "<th>Factor</th><th>Effect</th><th>Demo impact</th><th>Simple explanation</th>" +
      "</tr></thead><tbody>" + factorRows + "</tbody></table></div></div>" +
    "<div class='result-warning'><strong>Demo only:</strong> This percentage comes from simple " +
      "JavaScript rules written for this college project. It is <strong>not</strong> a probability from a " +
      "trained machine learning model, and the factor points are <strong>not</strong> real SHAP values. " +
      "Do not use it for real lending decisions.</div>";

  panel.hidden = false;
  panel.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Connect each form to validation and the correct demo scoring function
const SCORERS = {
  student: calculateStudentRisk,
  business: calculateBusinessRisk,
  salaried: calculateSalariedRisk
};

document.querySelectorAll(".loan-form").forEach(function (form) {
  const resultPanel = document.getElementById(form.dataset.category.toLowerCase() + "-result");

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (!validateForm(form)) {
      resultPanel.hidden = true; // never show a result for an invalid form
      return;
    }
    const data = new FormData(form);
    const scorer = SCORERS[form.dataset.category.toLowerCase()];
    showResult(form, scorer(data));
  });

  form.addEventListener("reset", function () {
    setTimeout(function () {
      form.querySelectorAll("[data-type]").forEach(clearFieldError);
      const summary = document.getElementById(form.id.replace("-form", "-errors"));
      summary.hidden = true;
      summary.textContent = "";
      resultPanel.hidden = true;
      resultPanel.innerHTML = "";
    }, 0);
  });
});

/* ---------------------------------------------------------------------
   6. MODEL COMPARISON CHART AND TABLE (sample / demo values)
   --------------------------------------------------------------------- */
const chartContainer = document.getElementById("model-chart");
const chartCaption = document.getElementById("chart-caption");
const metricSelect = document.getElementById("metric-select");
const tableBody = document.getElementById("model-table-body");

function renderModelChart(metricKey) {
  const best = Math.max.apply(null, SAMPLE_MODELS.map(function (m) { return m[metricKey]; }));
  chartCaption.textContent = "Illustrative " + METRIC_LABELS[metricKey] +
    " comparison (higher is better). Sample / demo values — not measured model performance.";

  chartContainer.innerHTML = SAMPLE_MODELS.map(function (model) {
    const value = model[metricKey];
    const isBest = value === best;
    return "<div class='chart-row" + (isBest ? " is-best" : "") + "'>" +
      "<span class='chart-label'>" + escapeHtml(model.name) + "</span>" +
      "<div class='chart-track'><div class='chart-fill' style='width:" + (value * 100) + "%'></div></div>" +
      "<span class='chart-value'>" + value.toFixed(2) + "</span>" +
    "</div>";
  }).join("");
}

function renderModelTable() {
  // Find the highest sample value in each column just to highlight it visually
  const bestByMetric = {};
  METRIC_KEYS.forEach(function (key) {
    bestByMetric[key] = Math.max.apply(null, SAMPLE_MODELS.map(function (m) { return m[key]; }));
  });

  tableBody.innerHTML = SAMPLE_MODELS.map(function (model) {
    const cells = METRIC_KEYS.map(function (key) {
      const isBest = model[key] === bestByMetric[key];
      return "<td" + (isBest ? " class='best-cell'" : "") + ">" + model[key].toFixed(2) + "</td>";
    }).join("");
    return "<tr><td>" + escapeHtml(model.name) + "</td>" + cells + "</tr>";
  }).join("");
}

metricSelect.addEventListener("change", function () {
  renderModelChart(metricSelect.value);
});

// Initial render on page load
renderModelChart(metricSelect.value);
renderModelTable();
