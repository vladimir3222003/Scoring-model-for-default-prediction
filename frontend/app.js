const form = document.getElementById("predict-form");
const resultCard = document.getElementById("result");
const errorCard = document.getElementById("error");
const resultClass = document.getElementById("result-class");
const resultProbability = document.getElementById("result-probability");
const resultRaw = document.getElementById("result-raw");
const errorText = document.getElementById("error-text");
const statusSpan = document.getElementById("backend-status");

function formatDetail(detail) {
    if (Array.isArray(detail)) {
        return detail
            .map((item) => `${(item.loc || []).join(".")}: ${item.msg}`)
            .join("; ");
    }
    if (typeof detail === "string") {
        return detail;
    }
    return JSON.stringify(detail);
}

function showError(message) {
    resultCard.hidden = true;
    errorCard.hidden = false;
    errorText.textContent = message;
}

async function checkBackend() {
    try {
        const response = await fetch("/health");
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        const data = await response.json();
        statusSpan.textContent = data.status === "healthy" ? "доступен" : data.status;
        statusSpan.className = "ok";
    } catch (err) {
        statusSpan.textContent = "недоступен";
        statusSpan.className = "fail";
    }
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    resultCard.hidden = true;
    errorCard.hidden = true;

    const button = form.querySelector("button[type='submit']");
    button.disabled = true;

    try {
        const payload = {};
        for (const [key, value] of new FormData(form).entries()) {
            payload[key] = Number(value);
        }

        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await response.json();

        if (!response.ok) {
            throw new Error(`Ошибка API (HTTP ${response.status}): ${formatDetail(data.detail)}`);
        }

        resultClass.textContent = `${data.prediction} (${data.prediction === 1 ? "дефолт" : "без дефолта"})`;
        resultProbability.textContent = `${(data.default_probability * 100).toFixed(2)}% (${data.default_probability})`;
        resultRaw.textContent = JSON.stringify(data, null, 2);
        resultCard.hidden = false;
    } catch (err) {
        showError(err.message || "Не удалось связаться с backend");
    } finally {
        button.disabled = false;
    }
});

checkBackend();
