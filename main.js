const emotionInput = document.getElementById("emotionInput");
const generateBtn = document.getElementById("generateBtn");
const statusEl = document.getElementById("status");
const outputImage = document.getElementById("outputImage");
const downloadLink = document.getElementById("downloadLink");

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.style.color = isError ? "#ff6b6b" : "";
}

function setLoading(isLoading) {
  generateBtn.disabled = isLoading;
  generateBtn.textContent = isLoading ? "Generating..." : "Generate Image";
}

async function generateImage() {
  const emotion = (emotionInput.value || "").trim().toLowerCase();

  if (!emotion) {
    setStatus("Please enter an emotion.", true);
    return;
  }

  setLoading(true);
  setStatus("Generating...", false);

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: emotion }),
    });

    const data = await res.json();

    if (!res.ok) {
      const err = data && data.error ? data.error : "Request failed";
      setStatus(err, true);
      return;
    }

    const b64 = data.image;
    outputImage.src = `data:image/png;base64,${b64}`;
    downloadLink.href = `data:image/png;base64,${b64}`;
    downloadLink.style.display = "inline-block";
    setStatus(`Generated: ${data.emotion}`, false);
  } catch (e) {
    setStatus("Network/server error.", true);
  } finally {
    setLoading(false);
  }
}

generateBtn.addEventListener("click", generateImage);
emotionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") generateImage();
});

