const SKYLINE = {
  positive: "M0,90 L34,82 L58,42 L86,68 L114,26 L146,54 L176,16 L208,50 L238,12 L272,46 L320,22",
  neutral:  "M0,56 L40,59 L80,53 L120,58 L160,54 L200,59 L240,53 L280,58 L320,55",
  negative: "M0,22 L38,36 L66,26 L98,56 L128,42 L160,72 L192,52 L224,86 L256,62 L288,96 L320,82",
};

const SENTIMENT_HEX = {
  positive: "#E7A33E",
  neutral: "#4C8A8F",
  negative: "#B24A3F",
};

const form = document.getElementById("predict-form");
const textInput = document.getElementById("text-input");
const charCount = document.getElementById("char-count");
const submitBtn = document.getElementById("submit-btn");
const statusBanner = document.getElementById("status-banner");
const resultsEl = document.getElementById("results");
const emptyState = document.getElementById("empty-state");
const agreementLine = document.getElementById("agreement-line");

textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} characters`;
});

function paintCard(prefix, result) {
  const card = document.querySelector(`.model-card[data-model="${prefix}"]`);
  const labelEl = document.getElementById(`${prefix}-label`);
  const confEl = document.getElementById(`${prefix}-conf`);
  const fillEl = document.getElementById(`${prefix}-fill`);
  const linePath = card.querySelector(".skyline-line");
  const fillPath = card.querySelector(".skyline-fill");

  card.classList.remove("revealed");

  if (!result) {
    labelEl.textContent = "unavailable";
    confEl.textContent = "model not loaded";
    fillEl.style.width = "0%";
    card.removeAttribute("data-sentiment");
    return;
  }

  const { label, confidence } = result;
  const pct = Math.round(confidence * 100);
  const linePts = SKYLINE[label] || SKYLINE.neutral;
  const hex = SENTIMENT_HEX[label] || SENTIMENT_HEX.neutral;

  labelEl.textContent = label;
  confEl.textContent = `${pct}% confidence`;
  card.setAttribute("data-sentiment", label);
  linePath.setAttribute("d", linePts);
  fillPath.setAttribute("d", `${linePts} L320,110 L0,110 Z`);

  const topStop = document.getElementById(`grad-${prefix}-top`);
  const botStop = document.getElementById(`grad-${prefix}-bot`);
  if (topStop) topStop.setAttribute("stop-color", hex);
  if (botStop) botStop.setAttribute("stop-color", hex);

  // force reflow so the dash/opacity transitions replay on repeated predictions
  // eslint-disable-next-line no-unused-expressions
  card.offsetHeight;

  requestAnimationFrame(() => {
    fillEl.style.width = `${pct}%`;
    card.classList.add("revealed");
  });
}

async function checkStatus() {
  const el = document.getElementById("engine-status");
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const parts = [];
    parts.push(data.svm_ready ? "SVM ready" : "SVM not loaded");
    parts.push(data.xlmr_ready ? "XLM-RoBERTa ready" : "XLM-RoBERTa not loaded");
    el.textContent = parts.join(" · ");
  } catch (e) {
    el.textContent = "could not reach the server";
  }
}
checkStatus();

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  statusBanner.hidden = true;
  if (!text) {
    statusBanner.textContent = "Type something in Nepali first.";
    statusBanner.hidden = false;
    return;
  }

  submitBtn.classList.add("loading");
  submitBtn.disabled = true;

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      throw new Error(`Server responded ${res.status}`);
    }

    const data = await res.json();

    emptyState.hidden = true;
    resultsEl.hidden = false;

    paintCard("svm", data.svm);
    paintCard("xlmr", data.xlmr);

    if (data.svm && data.xlmr) {
      agreementLine.hidden = false;
      if (data.agree) {
        agreementLine.className = "agreement-line agree";
        agreementLine.textContent = `Both models read this as ${data.svm.label}.`;
      } else {
        agreementLine.className = "agreement-line disagree";
        agreementLine.textContent = `Models disagree — SVM says ${data.svm.label}, XLM-RoBERTa says ${data.xlmr.label}.`;
      }
    } else {
      agreementLine.hidden = true;
    }
  } catch (err) {
    statusBanner.textContent = "Something went wrong reaching the model. Try again.";
    statusBanner.hidden = false;
  } finally {
    submitBtn.classList.remove("loading");
    submitBtn.disabled = false;
  }
});
