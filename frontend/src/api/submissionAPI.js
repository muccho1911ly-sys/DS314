const RAW_API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const API_BASE_URL = RAW_API_BASE_URL.replace(/\/+$/, "");
const NGROK_HEADER = { "ngrok-skip-browser-warning": "true" };

function apiUrl(path) {
  return `${API_BASE_URL}/${String(path).replace(/^\/+/, "")}`;
}

export function getDefaultSubmissionSettings() {
  return {
    dresUrl: import.meta.env.VITE_SUBMISSION || "",
    teamId: import.meta.env.VITE_TEAM_ID || "",
    teamPassword: import.meta.env.VITE_TEAM_PASSWORD || "",
    evaluationId: import.meta.env.VITE_DRES_EVALUATION_ID || "",
  };
}

export async function loginDresViaBackend({ dresUrl, username, password }) {
  const response = await fetch(apiUrl("/api/dres/login"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...NGROK_HEADER,
    },
    body: JSON.stringify({
      dres_url: dresUrl,
      username,
      password,
    }),
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(extractErrorMessage(text, "DRES login failed"));
  }

  return response.json();
}

export async function submitDresViaBackend({
  dresUrl,
  sessionId,
  evaluationId,
  task,
  items,
  answer,
}) {
  const response = await fetch(apiUrl("/api/dres/submit"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...NGROK_HEADER,
    },
    body: JSON.stringify({
      dres_url: dresUrl,
      session_id: sessionId,
      evaluation_id: evaluationId || null,
      task,
      answer: answer || null,
      items: items.map((item) => ({
        video_id: item.video_id,
        frame_id: Number(item.frame_id ?? 0),
        timestamp: Number(item.timestamp ?? 0),
      })),
    }),
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(extractErrorMessage(text, "DRES submit failed"));
  }

  return response.json();
}

function extractErrorMessage(text, fallback) {
  try {
    const data = JSON.parse(text);
    return data.detail || data.message || data.error || text || fallback;
  } catch {
    return text || fallback;
  }
}

export const CASTLE_DRES_URL = "https://dres.2hbread.com";

export function castleKisAnswer(item) {
  const hour = /^DS314_V(\d{2})$/i.exec(item?.video_id || "")?.[1];
  const filenameId = /\/(\d+)\.jpg(?:[?#]|$)/i.exec(item?.image_url || "")?.[1];
  const frame = Number(filenameId ?? item?.frame_id);
  if (!hour || Number(hour) > 23 || !Number.isSafeInteger(frame) || frame < 0) return null;
  return { mediaItemName: `day1_Kitchen_${hour}_${frame}`, mediaItemCollectionName: "castle5000" };
}

async function castleRequest(path, payload) {
  const response = await fetch(apiUrl(`/api/castle5000/${path}`), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...NGROK_HEADER },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const error = new Error(extractErrorMessage(await response.text(), "Castle5000 DRES request failed"));
    error.status = response.status;
    throw error;
  }
  return response.json();
}

export function loginCastleDres({ username, password, evaluationId }) {
  if (!username?.trim() || !password) {
    throw new Error("Enter your DRES username and password in Settings.");
  }
  return castleRequest("login", { username, password }).then((data) => ({
    ...data,
    evaluation_id: data.evaluations.find((entry) => entry.id === evaluationId)?.id ||
      (!evaluationId && data.evaluations.length === 1 ? data.evaluations[0].id : null),
  }));
}

export async function submitCastleAnswer({ sessionId, evaluationId, task, item, answer }) {
  const media = task === "kis" ? castleKisAnswer(item) : null;
  const text = answer?.trim();
  if (task === "kis" && !media) throw new Error("This frame has no Castle5000 image ID.");
  if (task === "qa" && !text) throw new Error("Enter a QA answer.");
  if (!evaluationId) throw new Error("Choose an active DRES Evaluation ID in Settings.");
  const session = { session_id: sessionId, evaluation_id: evaluationId };
  const active = await castleRequest("task", session);
  if (active.kind !== task) throw new Error(`There is no active ${task.toUpperCase()} task for this evaluation.`);
  const result = await castleRequest("submit", {
    ...session, task, task_name: active.name,
    ...(media ? { image_id: media.mediaItemName } : { text }),
  });
  const message = {
    UNKNOWN: "DRES responded. Check the Viewer for the verdict.",
    INDETERMINATE: "DRES received the answer. Waiting for grading.",
  }[result.verdict] || media?.mediaItemName || "QA";
  return {
    status: { CORRECT: "correct", WRONG: "wrong", INDETERMINATE: "pending" }[result.verdict] || "pending",
    message,
  };
}
