const conversationId = "c_" + Math.random().toString(36).slice(2);
const $ = (id) => document.getElementById(id);

function bubble(role, text) {
  const div = document.createElement("div");
  div.className = role === "user"
    ? "text-right" : "text-left";
  div.innerHTML = `<span class="inline-block px-3 py-2 rounded-lg ${
    role === "user" ? "bg-slate-800 text-white" : "bg-slate-100"
  } whitespace-pre-wrap text-sm">${text}</span>`;
  $("thread").appendChild(div);
  $("thread").scrollTop = $("thread").scrollHeight;
  return div.querySelector("span");
}

function addTrace(label, cls = "") {
  const li = document.createElement("li");
  li.className = cls;
  li.textContent = label;
  $("trace").appendChild(li);
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  const files = $("files").files;
  if (!text && files.length === 0) return;
  bubble("user", text || `(${files.length} file(s))`);
  $("text").value = "";
  $("extracted").innerHTML = "";
  $("trace").innerHTML = "";
  $("cost").textContent = "";

  const fd = new FormData();
  fd.append("text", text);
  fd.append("conversation_id", conversationId);
  for (const f of files) fd.append("files", f);

  const resp = await fetch("/api/chat", { method: "POST", body: fd });
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let answerSpan = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const part of parts) {
      const line = part.replace(/^data: /, "").trim();
      if (!line) continue;
      const ev = JSON.parse(line);
      handle(ev, () => (answerSpan ||= bubble("agent", "")));
    }
  }
  $("files").value = "";
});

function handle(ev, getAnswer) {
  switch (ev.event) {
    case "extracted": {
      const d = document.createElement("div");
      d.className = "border rounded p-1";
      const filenameText = (ev.filename || ev.kind || "input").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      d.innerHTML = `<b>${filenameText}</b> `
        + `[${ev.status}${ev.confidence != null ? `, conf ${ev.confidence}` : ""}]<br>`
        + `<span>${(ev.preview || ev.error || "").replace(/</g, "&lt;")}</span>`;
      $("extracted").appendChild(d);
      break;
    }
    case "plan":
      addTrace("Plan: " + ev.plan.map((s) => s.tool).join(" → "), "font-medium");
      if (ev.estimate && ev.estimate.usd != null)
        $("cost").textContent = `Est. cost: $${ev.estimate.usd}`;
      break;
    case "trace":
      if (ev.type === "tool_call") addTrace(`▶ ${ev.tool}(${ev.args_summary || ""})`);
      else if (ev.type === "tool_result")
        addTrace(`✓ ${ev.tool} — ${ev.result_summary}`, "text-emerald-700");
      else if (ev.type === "error")
        addTrace(`✗ ${ev.tool} — ${ev.message}`, "text-red-600");
      break;
    case "clarification":
      bubble("agent", "❓ " + ev.question);
      break;
    case "final":
      getAnswer().textContent = ev.text;
      break;
    case "cost":
      $("cost").textContent =
        `Est: $${ev.estimate?.usd ?? "?"} · Actual: $${ev.actual_usd}`;
      break;
  }
}
