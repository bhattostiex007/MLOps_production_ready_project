const form = document.querySelector("#case-form");
const result = document.querySelector("#result");
const message = document.querySelector("#message");
const outcome = document.querySelector("#outcome");
const badge = document.querySelector("#badge");
const progress = document.querySelector("#progress");
const wage = form.elements.prevailing_wage;
const example = document.querySelector("#example");
const guide = document.querySelector("#open-guide");
const submit = form.querySelector("button[type=submit]");
const fields = [...form.querySelectorAll("input, select")];

function updateProgress() {
  wage.setCustomValidity(wage.valueAsNumber <= 0 ? "Enter a wage greater than zero." : "");
  const complete = fields.filter(field =>
    field.validity.valid && (field.type !== "radio" || field.checked)
  ).length;
  progress.value = complete;
  document.querySelector("#count").textContent = complete + " of " + progress.max;
  return complete === progress.max;
}

// A previous result only describes the values that were submitted.
function caseChanged() {
  const ready = updateProgress();
  result.dataset.state = ready ? "ready" : "pending";
  badge.textContent = ready ? "Ready" : "Pending";
  outcome.hidden = true;
  outcome.textContent = "";
  message.hidden = false;
  message.textContent = ready
    ? "All details are filled in. Select Predict outcome to see the estimate."
    : "Complete the form to see the predicted outcome for this case.";
}

form.addEventListener("input", caseChanged);
example.addEventListener("click", () => {
  const sample = {
    continent: "Asia",
    education_of_employee: "Master's",
    has_job_experience: "Y",
    requires_job_training: "N",
    no_of_employees: 500,
    company_age: 21,
    region_of_employment: "West",
    prevailing_wage: "72125.50",
    unit_of_wage: "Year",
    full_time_position: "Y"
  };
  for (const [name, value] of Object.entries(sample)) {
    form.elements.namedItem(name).value = value;
  }
  caseChanged();
  if (window.matchMedia("(max-width: 840px)").matches) result.scrollIntoView();
});

guide.addEventListener("click", () => document.querySelector("#guide").showModal());
form.addEventListener("submit", () => {
  submit.disabled = true;
  document.querySelector("#submit-text").textContent = "Predicting…";
});
window.addEventListener("pageshow", () => {
  submit.disabled = false;
  document.querySelector("#submit-text").textContent = "Predict outcome";
  updateProgress();
});

guide.hidden = false;
example.hidden = false;
document.querySelector("#completion").hidden = false;
updateProgress();
