// Frame viewer with overlay layers, plus every way of getting footage in.
import { useEffect, useRef, useState } from "react";
import { api, frameImage, waitForJob, type Layer } from "../api";
import { ActionButton, Card, Stats, useAction, useToast } from "../components/ui";
import { clock, frameWidth, isSimulated, num, rampCss, unit } from "../format";
import type { LiveStatus, Series, Test } from "../types";

interface Props {
  test: Test;
  data: Series;
  live: LiveStatus | null;
  reload: () => Promise<void>;
}

const LAYERS: [Layer, string][] = [
  ["original", "Original"],
  ["cracks", "Cracks"],
  ["firstseen", "By load"],
  ["density", "Density"],
  ["ai", "AI evidence"],
];

function Viewer({ test, data, reload }: Omit<Props, "live">) {
  const frames = test.frames;
  const sequence = test.analysis_mode === "sequence";
  const [layer, setLayer] = useState<Layer>("cracks");
  const [selected, setSelected] = useState<number | null>(null); // null follows the newest frame
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState("");
  const toast = useToast();

  const found = frames.findIndex((f) => f.id === selected);
  const index = found < 0 ? frames.length - 1 : found;
  const frame = frames[index];

  useEffect(() => {
    if (!playing) return;
    if (index >= frames.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setSelected(frames[index + 1].id), 700);
    return () => clearTimeout(timer);
  }, [playing, index, frames]);

  if (!frame) {
    return <Card><div className="viewer"><p>No frames yet. Add images, a video or a camera feed.</p></div></Card>;
  }

  const shown: Layer = frame.analysed ? layer : "original";
  const src = frameImage(frame.id, shown, test.revision);
  const info = data.frames.find((f) => f.id === frame.id);
  const isBaseline = frame.id === test.baseline_frame_id;
  const mmpp = test.mm_per_px;
  const warning = info?.warnings.join(" ")
    || (!frame.analysed && !isBaseline ? "Not analysed. Set the region of interest in Setup." : "");

  const rows: [string, string][] = info ? [
    ...(sequence ? [[isSimulated(data) ? "Load (simulated)" : "Load", unit(info.load_kn, "kN")] as [string, string]] : []),
    [sequence ? "Cracks so far" : "Cracks", num(info.crack_count, 0)],
    ["Total length", mmpp ? unit(info.total_length_px * mmpp, "mm", 0) : unit(info.total_length_px, "px", 0)],
    ["Widest in this frame", frameWidth(info, test, data.summary.min_width_px)],
    ...(sequence ? [
      ["Camera deflection", info.camera_deflection_mm !== null ? unit(info.camera_deflection_mm, "mm", 2) : unit(info.camera_deflection_px, "px")],
      ["Sensor deflection", unit(info.sensor_deflection_mm, "mm", 2)],
    ] as [string, string][] : []),
    ["Source", info.source],
  ] : [];

  const byLoad = data.frames.every((f) => f.load_kn !== null);

  return (
    <Card
      aside={
        <>
          <div className="row">
            {LAYERS.filter(([key]) => sequence || key !== "firstseen").map(([key, label]) => (
              <button type="button" key={key} className="btn small" aria-pressed={layer === key}
                onClick={() => { setLayer(key); setFailed(""); }}>{label}</button>
            ))}
          </div>
          <span className="small muted">
            Frame {index + 1} of {frames.length}{isBaseline ? " (baseline, unloaded)" : ""}{info ? ` · ${clock(info.t)}` : ""}
          </span>
        </>
      }>
      <div className="viewer">
        {failed === src
          ? <p>{shown === "ai" ? "No AI heatmap for this frame." : "The image could not be loaded."}</p>
          : <img src={src} alt="Analysed frame" onError={() => setFailed(src)} />}
      </div>
      <div className="timeline">
        <button type="button" className="btn small" disabled={frames.length < 2}
          onClick={() => {
            if (!playing && index === frames.length - 1) setSelected(frames[0].id);
            setPlaying(!playing);
          }}>{playing ? "Pause" : "Play"}</button>
        <input type="range" aria-label="Frame" min={0} max={frames.length - 1} value={index}
          onChange={(e) => setSelected(frames[Number(e.target.value)].id)} />
        {sequence && !isBaseline && (
          <ActionButton className="btn small" action={async () => {
            await api.updateTest(test.id, { baseline_frame_id: frame.id });
            await waitForJob(await api.reanalyse(test.id));
            toast("Baseline changed and frames re-analysed");
            await reload();
          }}>Use as baseline</ActionButton>
        )}
        <ActionButton className="btn small danger" action={async () => {
          if (!window.confirm("Delete this frame?")) return;
          await api.deleteFrame(frame.id);
          setSelected(null);
          await reload();
        }}>Delete</ActionButton>
      </div>
      {shown === "firstseen" && (
        <div className="ramp">{byLoad ? "Appeared at low load" : "Appeared early"}<i style={{ background: rampCss }} />{byLoad ? "high load" : "late"}</div>
      )}
      {shown === "ai" && <p className="small muted">Warmer colour = the neural network sees a crack there. It is weak on distant, whole-beam footage.</p>}
      {shown === "density" && <p className="small muted">Warmer colour = more cracking concentrated there.</p>}
      {warning && <p className="small">{warning}</p>}
      <Stats rows={rows} />
    </Card>
  );
}

function UploadCard({ test, reload }: Pick<Props, "test" | "reload">) {
  const toast = useToast();
  const [busy, run] = useAction();
  const [progress, setProgress] = useState("");
  const [every, setEvery] = useState("5");

  const addImages = (files: File[]) => run(async () => {
    // batches keep requests small and show progress
    for (let i = 0; i < files.length; i += 10) {
      setProgress(`Analysing ${i + 1}–${Math.min(i + 10, files.length)} of ${files.length}…`);
      const result = await api.uploadImages(test.id, files.slice(i, i + 10));
      for (const e of result.errors) toast(`${e.file}: ${e.error}`, true);
    }
    setProgress("");
    await reload();
  });

  const addVideo = (file: File) => run(async () => {
    setProgress("Uploading video…");
    const job = await api.uploadVideo(test.id, file, Number(every) || 5);
    await waitForJob(job, (j) => setProgress(`Analysing frame ${j.done}${j.total ? ` of ~${j.total}` : ""}…`));
    setProgress("");
    await reload();
  });

  return (
    <Card title="Add recorded footage" className="stack">
      <label>
        Images (the first of a new test is the unloaded baseline)
        <input type="file" accept="image/*" multiple disabled={busy}
          onChange={(e) => { const files = [...(e.target.files ?? [])]; e.target.value = ""; if (files.length) addImages(files); }} />
      </label>
      <label>
        Video
        <input type="file" accept="video/*" disabled={busy}
          onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) addVideo(file); }} />
      </label>
      <label>
        Sample the video every (seconds)
        <input type="number" min={0.1} step={0.5} value={every} onChange={(e) => setEvery(e.target.value)} />
      </label>
      {busy && <p className="small muted">{progress}</p>}
    </Card>
  );
}

function BrowserCameraCard({ test, reload }: Pick<Props, "test" | "reload">) {
  const toast = useToast();
  const video = useRef<HTMLVideoElement>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [auto, setAuto] = useState(false);
  const [recording, setRecording] = useState(false);
  const [interval, setSeconds] = useState("10");
  const seconds = Math.max(2, Number(interval) || 10);

  const grab = async () => {
    const element = video.current;
    if (!element?.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = element.videoWidth;
    canvas.height = element.videoHeight;
    canvas.getContext("2d")!.drawImage(element, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.95));
    if (blob) await api.uploadImages(test.id, [new File([blob], `capture-${Date.now()}.jpg`, { type: "image/jpeg" })], "capture");
  };
  const grabRef = useRef(grab);
  grabRef.current = grab;

  // attach the stream, and release the camera when it is closed or the tab is left
  useEffect(() => {
    if (!stream) return;
    if (video.current) video.current.srcObject = stream;
    return () => {
      if (recorder.current?.state === "recording") recorder.current.stop();
      stream.getTracks().forEach((track) => track.stop());
    };
  }, [stream]);

  useEffect(() => {
    if (!auto) return;
    let pending = false;
    const timer = setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        await grabRef.current();
        await reload();
      } catch (error) {
        toast((error as Error).message, true);
      }
      pending = false;
    }, seconds * 1000);
    return () => clearInterval(timer);
  }, [auto, seconds, reload, toast]);

  const toggleRecording = () => {
    if (recording) {
      recorder.current?.stop();
      return;
    }
    const chunks: Blob[] = [];
    const next = new MediaRecorder(stream!);
    next.ondataavailable = (event) => chunks.push(event.data);
    next.onstop = async () => {
      setRecording(false);
      try {
        toast("Analysing the recording…");
        const file = new File(chunks, `recording-${Date.now()}.webm`, { type: "video/webm" });
        await waitForJob(await api.uploadVideo(test.id, file, seconds));
        await reload();
      } catch (error) {
        toast((error as Error).message, true);
      }
    };
    next.start(1000);
    recorder.current = next;
    setRecording(true);
  };

  const close = () => {
    setStream(null);
    setAuto(false);
    setRecording(false);
  };

  return (
    <Card title="This device's camera" className="stack">
      {!stream ? (
        <ActionButton action={async () => {
          if (!navigator.mediaDevices) throw new Error("The browser only allows camera access on localhost or HTTPS.");
          setStream(await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, facingMode: "environment" } }));
        }}>Open camera</ActionButton>
      ) : (
        <>
          <div className="viewer"><video ref={video} autoPlay muted playsInline /></div>
          <div className="row">
            <ActionButton className="btn primary" action={async () => {
              await grab();
              toast("Image captured and analysed");
              await reload();
            }}>Capture image</ActionButton>
            <button type="button" className="btn" aria-pressed={auto} onClick={() => setAuto(!auto)}>Auto capture</button>
            <button type="button" className="btn" aria-pressed={recording} onClick={toggleRecording}>Record video</button>
            <button type="button" className="btn ghost" onClick={close}>Close</button>
          </div>
          <label>
            Seconds between analysed frames
            <input type="number" min={2} value={interval} onChange={(e) => setSeconds(e.target.value)} />
          </label>
        </>
      )}
    </Card>
  );
}

function LiveCard({ test, live, reload }: Pick<Props, "test" | "live" | "reload">) {
  const [source, setSource] = useState(() => localStorage.getItem("crackmon-source") || "0");
  const [every, setEvery] = useState("5");
  const [record, setRecord] = useState(false);
  const [session, setSession] = useState(() => Date.now()); // stable stream URL
  const stop = async () => {
    await api.liveStop();
    await reload();
  };

  if (live?.running && live.test_id === test.id) {
    return (
      <Card title="Lab camera (live feed)" className="stack">
        <div className="viewer"><img src={`/api/live/stream?s=${session}`} alt="Live feed with detected cracks" /></div>
        <p className="small muted">
          {live.frames_analysed} frames analysed, one every {num(live.interval, 0)} s.{live.recording ? ` Recording to ${live.recording}.` : ""}
        </p>
        {live.error && <p className="small"><span className="badge critical">Problem</span> {live.error}</p>}
        <ActionButton className="btn danger" action={stop}>Stop</ActionButton>
      </Card>
    );
  }
  if (live?.running) {
    return (
      <Card title="Lab camera (live feed)" className="stack">
        <p className="muted">A live session is running on another test (#{live.test_id}).</p>
        <ActionButton action={stop}>Stop it</ActionButton>
      </Card>
    );
  }
  return (
    <Card title="Lab camera (live feed)" className="stack">
      {live?.error && <p className="small"><span className="badge critical">Last session</span> {live.error}</p>}
      <label>
        Camera number on the server, or rtsp:// / http:// stream
        <input value={source} onChange={(e) => setSource(e.target.value)} />
      </label>
      <label>
        Analyse every (seconds)
        <input type="number" min={1} value={every} onChange={(e) => setEvery(e.target.value)} />
      </label>
      <label className="check">
        <input type="checkbox" checked={record} onChange={(e) => setRecord(e.target.checked)} />
        Record the full video
      </label>
      <ActionButton className="btn primary" action={async () => {
        localStorage.setItem("crackmon-source", source);
        await api.liveStart({ test_id: test.id, source, interval_s: Number(every) || 5, record });
        setSession(Date.now());
        await reload();
      }}>Start monitoring</ActionButton>
    </Card>
  );
}

export function Monitor({ test, data, live, reload }: Props) {
  return (
    <div className="monitor">
      <Viewer test={test} data={data} reload={reload} />
      <div className="stack">
        {test.is_demo ? (
          <Card><p className="muted">This is a demo test. Create a new test to upload files or use a camera.</p></Card>
        ) : (
          <>
            <UploadCard test={test} reload={reload} />
            <LiveCard test={test} live={live} reload={reload} />
            <BrowserCameraCard test={test} reload={reload} />
          </>
        )}
      </div>
    </div>
  );
}
