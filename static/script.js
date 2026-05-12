const form = document.getElementById("job-form");
const analyzeBtn = document.getElementById("analyze-btn");
const clearBtn = document.getElementById("clear-btn");
const fakeExampleBtn = document.getElementById("fake-example-btn");
const realExampleBtn = document.getElementById("real-example-btn");

const resultContent = document.getElementById("result-content");
const resultLabel = document.getElementById("result-label");
const confidenceBadge = document.getElementById("confidence-badge");
const realBar = document.getElementById("real-bar");
const fakeBar = document.getElementById("fake-bar");
const realProbability = document.getElementById("real-probability");
const fakeProbability = document.getElementById("fake-probability");
const signalsList = document.getElementById("signals-list");
const loadingState = document.getElementById("loading-state");
const errorState = document.getElementById("error-state");

const fields = ["title", "company_profile", "description", "requirements", "benefits"];

const fakeExample = {
  title: "Work From Home Data Entry",
  company_profile: "",
  description:
    "Earn $500/day from home! No experience needed. Send your bank details to get started. Limited spots available!",
  requirements: "None",
  benefits: "Unlimited earnings, flexible hours, no boss",
};

const realExample = {
  title: "Senior Software Engineer",
  company_profile:
    "Acme Corp is a Series B startup building developer tools used by 10,000+ engineers worldwide.",
  description:
    "We are looking for a Senior Software Engineer to join our backend team. You will design and build scalable APIs, mentor junior engineers, and collaborate with product to ship features.",
  requirements:
    "5+ years Python or Go experience, experience with PostgreSQL and Redis, strong system design skills",
  benefits:
    "Competitive salary $150k-$180k, health/dental/vision, 401k match, remote-friendly",
};

function getFormData() {
  return fields.reduce((payload, field) => {
    payload[field] = document.getElementById(field).value.trim();
    return payload;
  }, {});
}

function fillForm(data) {
  fields.forEach((field) => {
    document.getElementById(field).value = data[field] || "";
  });
}

function setLoading(isLoading) {
  analyzeBtn.disabled = isLoading;
  loadingState.classList.toggle("hidden", !isLoading);
}

function resetMessages() {
  errorState.classList.add("hidden");
  errorState.textContent = "";
  resultContent.classList.add("hidden");
  resultContent.classList.remove("visible", "real", "fake");
}

function renderSignals(signals = []) {
  signalsList.innerHTML = "";
  signals.forEach((signal) => {
    const item = document.createElement("li");
    item.textContent = signal;
    signalsList.appendChild(item);
  });
}

function showResult(data) {
  const isFake = data.label === "Fake";
  const realPercent = Math.round((data.probabilities.real || 0) * 100);
  const fakePercent = Math.round((data.probabilities.fake || 0) * 100);
  const confidencePercent = Math.round((data.confidence || 0) * 100);

  resultLabel.textContent = isFake ? "FAKE JOB" : "REAL JOB";
  resultLabel.className = `result-label ${isFake ? "fake" : "real"}`;
  confidenceBadge.textContent = `${confidencePercent}% confident`;
  realProbability.textContent = `${realPercent}%`;
  fakeProbability.textContent = `${fakePercent}%`;
  realBar.style.width = `${realPercent}%`;
  fakeBar.style.width = `${fakePercent}%`;
  renderSignals(data.signals || []);

  resultContent.classList.remove("hidden", "real", "fake", "visible");
  resultContent.classList.add(isFake ? "fake" : "real");

  requestAnimationFrame(() => {
    resultContent.classList.add("visible");
  });
}

function showError(message) {
  resultContent.classList.add("hidden");
  errorState.textContent = message;
  errorState.classList.remove("hidden");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  resetMessages();
  setLoading(true);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getFormData()),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Request failed.");
    }

    showResult(payload);
  } catch (error) {
    showError(error.message || "Network error. Please try again.");
  } finally {
    setLoading(false);
  }
});

clearBtn.addEventListener("click", () => {
  form.reset();
  resetMessages();
  realBar.style.width = "0%";
  fakeBar.style.width = "0%";
});

fakeExampleBtn.addEventListener("click", () => {
  fillForm(fakeExample);
  resetMessages();
});

realExampleBtn.addEventListener("click", () => {
  fillForm(realExample);
  resetMessages();
});
