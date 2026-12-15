"use client";

import { useEffect, useRef, useState } from "react";
import { baseUrl, request } from "../lib/api";

type Camera = { name: string };
type VideoStatus =
  "Connecting" | "Waiting for video" | "Live" | "Disconnected" | "Unavailable";

async function iceComplete(peer: RTCPeerConnection, signal: AbortSignal) {
  if (peer.iceGatheringState === "complete") return;
  await new Promise<void>((resolve, reject) => {
    function cleanup() {
      peer.removeEventListener("icegatheringstatechange", check);
      signal.removeEventListener("abort", abort);
    }
    function check() {
      if (peer.iceGatheringState === "complete") {
        cleanup();
        resolve();
      }
    }
    function abort() {
      cleanup();
      reject(signal.reason);
    }
    peer.addEventListener("icegatheringstatechange", check);
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
    else check();
  });
}

export function ChatCamera() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraListStatus, setCameraListStatus] = useState<
    "loading" | "ready" | "error"
  >("loading");
  const [selected, setSelected] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [view, setView] = useState<{ camera: string; status: VideoStatus }>();
  const video = useRef<HTMLVideoElement>(null);
  const camera = cameras.find((item) => item.name === selected) ?? cameras[0];
  const name = camera?.name;
  const status = view?.camera === name ? view?.status : "Connecting";
  const failed = status === "Disconnected" || status === "Unavailable";
  const live = status === "Live";
  const displayStatus = !camera
    ? {
        loading: "Finding cameras…",
        ready: "No camera streams configured",
        error: "Camera service unavailable",
      }[cameraListStatus]
    : status === "Waiting for video"
      ? "Waiting for Isaac Sim camera frames"
      : (status ?? "Connecting");

  useEffect(() => {
    const controller = new AbortController();
    async function refresh() {
      try {
        const list = await request<Camera[]>("/api/camera", {
          signal: AbortSignal.any([
            controller.signal,
            AbortSignal.timeout(5000),
          ]),
        });
        if (!controller.signal.aborted) {
          setCameras(list);
          setCameraListStatus("ready");
        }
      } catch {
        if (!controller.signal.aborted) setCameraListStatus("error");
      }
    }
    void refresh();
    const poll = window.setInterval(refresh, 6000);
    return () => {
      controller.abort();
      window.clearInterval(poll);
    };
  }, []);

  useEffect(() => {
    if (!name) return;
    const element = video.current;
    const controller = new AbortController();
    const signal = AbortSignal.any([
      controller.signal,
      AbortSignal.timeout(10000),
    ]);
    const peer = new RTCPeerConnection({ iceServers: [] });
    let session: string | null = null;

    const update = (status: VideoStatus) => {
      if (!controller.signal.aborted) setView({ camera: name, status });
    };
    const closeSession = () => {
      if (session && /^\/api\/camera\/session\/[0-9a-f-]{36}$/i.test(session)) {
        void fetch(`${baseUrl}${session}`, {
          method: "DELETE",
          keepalive: true,
        }).catch(() => {});
        session = null;
      }
      peer.close();
    };
    const onPlaying = () => update("Live");
    const onWaiting = () => update("Waiting for video");
    element?.addEventListener("playing", onPlaying);
    element?.addEventListener("waiting", onWaiting);
    peer.ontrack = ({ track, streams }) => {
      if (element) {
        element.srcObject = streams[0] ?? new MediaStream([track]);
        void element.play().catch(() => {});
      }
    };
    peer.onconnectionstatechange = () => {
      if (controller.signal.aborted) return;
      if (peer.connectionState === "connected") {
        setView((previous) =>
          previous?.camera === name && previous.status === "Live"
            ? previous
            : { camera: name, status: "Waiting for video" },
        );
      }
      if (
        peer.connectionState === "failed" ||
        peer.connectionState === "disconnected"
      ) {
        update("Disconnected");
        closeSession();
      }
    };

    async function connect() {
      update("Connecting");
      peer.addTransceiver("video", { direction: "recvonly" });
      await peer.setLocalDescription(await peer.createOffer());
      await iceComplete(peer, signal);
      const response = await fetch(
        `${baseUrl}/api/camera/${encodeURIComponent(name!)}/whep`,
        {
          method: "POST",
          headers: { "Content-Type": "application/sdp" },
          body: peer.localDescription?.sdp,
          signal,
        },
      );
      if (!response.ok) throw new Error(`Camera returned ${response.status}`);
      session = response.headers.get("Location");
      if (controller.signal.aborted) {
        closeSession();
        return;
      }
      await peer.setRemoteDescription({
        type: "answer",
        sdp: await response.text(),
      });
    }
    void connect().catch(() => {
      update("Unavailable");
      closeSession();
    });
    const timeout = window.setTimeout(() => {
      if (
        peer.connectionState !== "connected" &&
        peer.connectionState !== "closed"
      ) {
        update("Disconnected");
        closeSession();
      }
    }, 15000);
    return () => {
      controller.abort();
      window.clearTimeout(timeout);
      closeSession();
      element?.removeEventListener("playing", onPlaying);
      element?.removeEventListener("waiting", onWaiting);
      if (element) element.srcObject = null;
    };
  }, [name, attempt]);

  return (
    <section className="panel robot-chat-camera" aria-label="Live camera">
      <div className="section-title">
        <h2>Live camera</h2>
        <select
          aria-label="Camera"
          value={name ?? ""}
          disabled={!camera}
          onChange={(event) => setSelected(event.target.value)}
        >
          {!camera && <option value="">Select camera</option>}
          {cameras.map((item) => (
            <option key={item.name} value={item.name}>
              {item.name}
            </option>
          ))}
        </select>
      </div>
      <div className="robot-chat-camera-frame">
        <video
          ref={video}
          aria-label="Robot camera"
          autoPlay
          muted
          playsInline
        />
        {!live && (
          <p className="robot-chat-camera-placeholder" aria-live="polite">
            {displayStatus}
          </p>
        )}
      </div>
      <div className="button-row robot-chat-camera-status">
        {live && (
          <span className="muted" aria-live="polite">
            Live
          </span>
        )}
        {failed && (
          <button
            type="button"
            onClick={() => setAttempt((value) => value + 1)}
          >
            Reconnect
          </button>
        )}
      </div>
    </section>
  );
}
