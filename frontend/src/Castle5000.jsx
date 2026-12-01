import { useEffect, useState } from "react";
import "./castle5000.css";

const API = "/api/castle5000";
const PAGE_SIZE = 48;
const VERDICTS = {
  CORRECT: "DRES báo đáp án đúng.",
  WRONG: "DRES báo đáp án sai.",
  INDETERMINATE: "DRES đã nhận bài và đang chờ trọng tài chấm.",
  UNKNOWN: "DRES đã phản hồi. Xem kết quả trong Viewer.",
};

async function request(path, body, signal) {
  const options = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const response = await fetch(API + path, { ...options, signal });
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return data;
}

export default function Castle5000() {
  const [images, setImages] = useState([]);
  const [catalogError, setCatalogError] = useState("");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState(null);
  const [session, setSession] = useState(null);
  const [evaluation, setEvaluation] = useState("");
  const [task, setTask] = useState(null);
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    request("/images", null, controller.signal)
      .then(setImages)
      .catch((error) => {
        if (error.name !== "AbortError") setCatalogError(error.message);
      });
    return () => controller.abort();
  }, []);

  const keyword = query.trim().toLowerCase();
  const filtered = images.filter((entry) =>
    entry.imageID.toLowerCase().includes(keyword) || entry.original_filename.includes(keyword),
  );
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const pageImages = filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);

  async function run(action) {
    setBusy(true);
    setStatus("");
    try {
      await action();
    } catch (error) {
      if (error.status === 401) {
        setSession(null);
        setEvaluation("");
        setTask(null);
      }
      if (error.status === 409) setTask(null);
      setStatus(error.message);
    } finally {
      setBusy(false);
    }
  }

  function login(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const credentials = Object.fromEntries(new FormData(form));
    void run(async () => {
      const data = await request("/login", credentials);
      form.reset();
      setSession(data);
      setEvaluation(data.evaluations.length === 1 ? data.evaluations[0].id : "");
      setTask(null);
      setStatus(data.evaluations.length ? "Đã đăng nhập DRES." : "Đã đăng nhập. Chưa có buổi thi ACTIVE.");
    });
  }

  function refreshTask() {
    void run(async () => {
      setTask(null);
      const active = await request("/task", { session_id: session.session_id, evaluation_id: evaluation });
      setTask(active);
      setStatus(active.kind ? "Đã tải task hiện tại." : "Chưa có task KIS hoặc QA đang chạy.");
    });
  }

  function submit(event) {
    event.preventDefault();
    void run(async () => {
      const data = await request("/submit", {
        session_id: session.session_id,
        evaluation_id: evaluation,
        task: task.kind,
        task_name: task.name,
        ...(task.kind === "kis" ? { image_id: selected.imageID } : { text: answer.trim() }),
      });
      setStatus(VERDICTS[data.verdict] || VERDICTS.UNKNOWN);
      if (task.kind === "qa") setAnswer("");
    });
  }

  const imageUrl = (entry) => `${API}/images/${entry.imageID}.jpg`;

  return (
    <main className="castle-page">
      <header className="castle-header">
        <h1>Castle5000</h1>
        <nav><a href="/">DS314</a><a href="https://dres.2hbread.com" target="_blank" rel="noreferrer">DRES Viewer</a></nav>
      </header>
      <div className="castle-layout">
        <section aria-label="Thư viện ảnh">
          <label className="castle-filter">Tìm theo tên ảnh hoặc giờ
            <input value={query} onChange={(event) => { setQuery(event.target.value); setPage(0); }} placeholder="Ví dụ 10_1528 hoặc 08_" />
          </label>
          <p role="status">{catalogError || (images.length ? `${filtered.length.toLocaleString("vi-VN")} ảnh` : "Đang tải ảnh…")}</p>
          <div className="castle-grid">
            {pageImages.map((entry) => (
              <button key={entry.imageID} type="button" aria-pressed={selected?.imageID === entry.imageID}
                onClick={() => setSelected(entry)}>
                <img src={imageUrl(entry)} alt="" loading="lazy" />
                <span>{entry.original_filename}</span>
              </button>
            ))}
          </div>
          {pages > 1 && <nav className="castle-pagination" aria-label="Trang ảnh">
            <button disabled={page === 0} onClick={() => setPage(page - 1)}>Trang trước</button>
            <span>{page + 1} / {pages}</span>
            <button disabled={page + 1 === pages} onClick={() => setPage(page + 1)}>Trang sau</button>
          </nav>}
        </section>
        <aside className="castle-submit">
          <h2>Nộp bài DRES</h2>
          {!session ? <form onSubmit={login}>
            <label>Tài khoản<input name="username" autoComplete="username" required /></label>
            <label>Mật khẩu<input name="password" type="password" autoComplete="current-password" required /></label>
            <button disabled={busy}>Đăng nhập DRES</button>
          </form> : <>
            <label>Buổi thi
              <select value={evaluation} disabled={busy} onChange={(event) => {
                setEvaluation(event.target.value); setTask(null); setAnswer(""); setStatus("");
              }}>
                <option value="">Chọn buổi thi ACTIVE</option>
                {session.evaluations.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
              </select>
            </label>
            <div className="castle-actions">
              <button disabled={busy || !evaluation} onClick={refreshTask}>Kiểm tra task</button>
              <button disabled={busy} onClick={() => {
                setSession(null); setEvaluation(""); setTask(null); setAnswer(""); setStatus("");
              }}>Đổi tài khoản</button>
            </div>
          </>}
          {selected && <figure>
            <img src={imageUrl(selected)} alt={selected.imageID} />
            <figcaption>{selected.imageID}</figcaption>
          </figure>}
          {task?.kind && <form onSubmit={submit}>
            <p>Task {task.name || task.kind.toUpperCase()}</p>
            {task.kind === "qa" && <label>Câu trả lời<textarea value={answer} onChange={(event) => setAnswer(event.target.value)} required /></label>}
            <button className="castle-primary" disabled={busy || (task.kind === "kis" ? !selected : !answer.trim())}>
              {task.kind === "kis" ? "Nộp ảnh KIS" : "Nộp đáp án QA"}
            </button>
          </form>}
          <p role="status">{busy ? "Đang kết nối DRES…" : status}</p>
        </aside>
      </div>
    </main>
  );
}
