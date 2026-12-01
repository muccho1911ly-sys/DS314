import { useEffect, useRef, useState } from "react";
import {
  X,
  Info,
  Play,
  Copy,
  ExternalLink,
  FileImage,
  Clock,
  Video,
  Gauge,
  Star,
  Send,
} from "lucide-react";
import VideoModal from "./VideoModal";
import { getFrameIdxAtTimestamp, getSurroundingFrames } from "../api/retrievalAPI";

export default function DetailPanel({ result, dataset, onClose, onSubmit }) {
  const [videoOpen, setVideoOpen] = useState(false);
  const [activeResult, setActiveResult] = useState(result);
  const [neighbors, setNeighbors] = useState(null);
  const centerRef = useRef(null);

  useEffect(() => {
    centerRef.current?.scrollIntoView({
      behavior: "smooth",
      inline: "center",
      block: "nearest",
    });
  }, [activeResult?.id, activeResult?.frame_id, neighbors]);

  const videoId = activeResult?.video_id;
  const keyframeId = Number(
    activeResult?.raw?.keyframe_id_int ??
      activeResult?.raw?.keyframe_id ??
      activeResult?.frame_id
  );
  const neighborKey = JSON.stringify([dataset, videoId, keyframeId]);

  useEffect(() => {
    if (!videoId || !Number.isFinite(keyframeId)) return;
    let active = true;
    getSurroundingFrames(dataset, videoId, keyframeId, 5)
      .then((frames) => {
        if (active) setNeighbors({ key: neighborKey, frames });
      })
      .catch(() => {
        if (active) setNeighbors({ key: neighborKey, frames: [], error: true });
      });
    return () => { active = false; };
  }, [dataset, keyframeId, neighborKey, videoId]);

  if (!activeResult) return null;

  const nearby = neighbors?.key === neighborKey ? neighbors : null;
  const frames = nearby?.frames.length ? nearby.frames : [activeResult];
  const centerIndex = frames.findIndex((frame) => Number(frame.frame_id) === keyframeId);
  const prev = frames[centerIndex - 1]?.frame_name ?? "—";
  const current = activeResult.frame_name ?? keyframeId;
  const next = centerIndex >= 0 ? frames[centerIndex + 1]?.frame_name ?? "—" : "—";
  const similarity = Number(activeResult.similarity ?? 0);
  const scoreNumber = Math.max(0, Math.min(similarity * 100, 100));
  const scoreText = scoreNumber.toFixed(1);
  const frameIdx = Number(activeResult.raw?.frame_idx ?? activeResult.frame_id ?? 0);
  const timestamp = Number(activeResult.timestamp ?? 0);

  async function handleCopyPath() {
    try {
      await navigator.clipboard.writeText(activeResult.path ?? "");
    } catch {
      console.error("Cannot copy path");
    }
  }

  async function handleCopyFrameId() {
    const videoId = activeResult.video_id ?? "";
    const timestampMs = Math.max(0, Math.round(timestamp * 1000));
    try {
      const frameIdx = await getFrameIdxAtTimestamp(dataset, videoId, timestampMs);
      await navigator.clipboard.writeText(`${videoId}, ${frameIdx}`);
    } catch {
      console.error("Cannot copy frame id");
    }
  }

  function handleTimelineClick(frame) {
    setActiveResult({ ...frame, similarity: activeResult.similarity });
  }

  function handleSubmit() {
    onSubmit?.(activeResult);
  }

  return (
    <>
      <aside className="detail-panel">
        <div className="detail-header">
          <h3>
            <Info size={16} />
            Asset Metadata
          </h3>

          <button className="detail-close-button" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="detail-preview">
          <img
            src={activeResult.image_url}
            alt={activeResult.path ?? "selected frame"}
            key={activeResult.image_url}
          />

          <button
            className="detail-play-button"
            onClick={() => setVideoOpen(true)}
          >
            <Play size={20} fill="currentColor" />
          </button>
        </div>

        <div className="surrounding-timeline">
          {frames.map((frame, index) => {
            const isCurrent = index === centerIndex;
            return (
              <button
                key={frame.id}
                ref={isCurrent ? centerRef : null}
                type="button"
                className={isCurrent ? "timeline-frame current center" : "timeline-frame"}
                title={frame.frame_name}
                onClick={() => handleTimelineClick(frame)}
              >
                <img src={frame.image_url} alt={frame.frame_name} />
                {isCurrent && (
                  <span className="timeline-center-star">
                    <Star size={12} fill="currentColor" />
                  </span>
                )}
                <span className="timeline-offset">{isCurrent ? "0" : index - centerIndex}</span>
              </button>
            );
          })}
          {nearby?.error && <span role="status">Could not load neighboring keyframes.</span>}
        </div>

        <div className="detail-actions detail-actions-4">
          <button type="button" onClick={() => setVideoOpen(true)}>
            <Play size={14} />
            Play
          </button>

          <button type="button" onClick={handleCopyPath}>
            <Copy size={14} />
            Copy Path
          </button>

          <button type="button" className="detail-copy-frame" onClick={handleCopyFrameId}>
            <Copy size={14} />
            Copy ID
          </button>

          {activeResult.image_url ? (
            <a href={activeResult.image_url} target="_blank" rel="noreferrer">
              <ExternalLink size={14} />
              Open Image
            </a>
          ) : (
            <button type="button" disabled>
              <ExternalLink size={14} />
              No Image
            </button>
          )}

          <button
            type="button"
            className="detail-submit-inline"
            onClick={handleSubmit}
          >
            <Send size={14} />
            Submit
          </button>
        </div>

        <div className="detail-section">
          <h4>Core Information</h4>

          <MetadataRow
            icon={<FileImage size={14} />}
            label="Keyframe"
            value={activeResult.frame_name ?? current}
          />

          <MetadataRow
            icon={<FileImage size={14} />}
            label="Frame idx"
            value={frameIdx}
          />

          <MetadataRow
            icon={<Video size={14} />}
            label="Video"
            value={activeResult.video_id ?? "Unknown"}
          />

          <MetadataRow
            icon={<Clock size={14} />}
            label="Timestamp"
            value={`${timestamp.toFixed(2)}s`}
          />

          <MetadataRow
            icon={<Gauge size={14} />}
            label="Similarity"
            value={`${scoreText}%`}
            strong
          />

          <div className="detail-score-track">
            <div style={{ width: `${scoreNumber}%` }} />
          </div>
        </div>

        <div className="detail-section">
          <h4>Path</h4>

          <p className="detail-path" title={activeResult.path}>
            {activeResult.path ?? "No path available"}
          </p>
        </div>

        <div className="detail-section">
          <h4>Neighbor Keyframes</h4>

          <div className="neighbor-grid">
            <NeighborFrame label="Previous" value={prev} />
            <NeighborFrame label="Current" value={current} active />
            <NeighborFrame label="Next" value={next} />
          </div>
        </div>

        <div className="detail-section">
          <h4>Caption</h4>

          <p className="detail-caption">
            {activeResult.caption || "No caption available for this frame."}
          </p>
        </div>
      </aside>

      <VideoModal
        key={`${activeResult.id}-${videoOpen ? "open" : "closed"}`}
        open={videoOpen}
        result={activeResult}
        dataset={dataset}
        onClose={() => setVideoOpen(false)}
        onSubmit={onSubmit}
      />
    </>
  );
}

function MetadataRow({ icon, label, value, strong = false }) {
  return (
    <div className="metadata-row">
      <div className="metadata-label">
        {icon}
        <span>{label}</span>
      </div>

      <span className={strong ? "metadata-value strong" : "metadata-value"}>
        {value}
      </span>
    </div>
  );
}

function NeighborFrame({ label, value, active = false }) {
  return (
    <div className={active ? "neighbor-frame active" : "neighbor-frame"}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
