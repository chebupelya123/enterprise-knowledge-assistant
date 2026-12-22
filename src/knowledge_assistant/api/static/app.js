const questionInput = document.querySelector("#question");
const tokenInput = document.querySelector("#token");
const askButton = document.querySelector("#ask");
const resultSection = document.querySelector("#result");
const answerOutput = document.querySelector("#answer");
const sourcesList = document.querySelector("#sources");
const sourcesWrap = document.querySelector("#sources-wrap");
const errorOutput = document.querySelector("#error");
const latencyOutput = document.querySelector("#latency");

async function ask() {
  const question = questionInput.value.trim();
  errorOutput.hidden = true;
  if (!question) {
    errorOutput.textContent = "Enter a question to continue.";
    errorOutput.hidden = false;
    questionInput.focus();
    return;
  }

  askButton.disabled = true;
  askButton.querySelector("span").textContent = "Searching documents…";
  resultSection.hidden = true;
  try {
    const headers = { "Content-Type": "application/json" };
    const token = tokenInput.value.trim();
    if (token) headers.Authorization = `Bearer ${token}`;
    const response = await fetch("/api/ask", {
      method: "POST",
      headers,
      body: JSON.stringify({ question }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "The request failed.");

    answerOutput.textContent = payload.answer;
    latencyOutput.textContent = `${payload.latency_ms} ms · ${payload.model}`;
    sourcesList.replaceChildren();
    for (const source of payload.sources) {
      const item = document.createElement("li");
      item.textContent = source.path;
      sourcesList.append(item);
    }
    sourcesWrap.hidden = payload.sources.length === 0;
    resultSection.hidden = false;
  } catch (error) {
    errorOutput.textContent = error.message || "Could not reach the assistant.";
    errorOutput.hidden = false;
  } finally {
    askButton.disabled = false;
    askButton.querySelector("span").textContent = "Ask assistant";
  }
}

askButton.addEventListener("click", ask);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) ask();
});
