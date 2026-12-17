import { useEffect, useRef, useState } from "react";
import Hls from "hls.js";

const HLS_URL =
  import.meta.env.VITE_HLS_URL || "http://localhost:8888/annotated/index.m3u8";

export default function VideoPlayer() {
  const ref = useRef(null);
  const [msg, setMsg] = useState("Connecting to stream...");

  useEffect(() => {
    const video = ref.current;
    let hls;
    let retry;

    function start() {
      if (Hls.isSupported()) {
        hls = new Hls({ lowLatencyMode: true, liveSyncDurationCount: 2 });
        hls.loadSource(HLS_URL);
        hls.attachMedia(video);
        hls.on(Hls.Events.MANIFEST_PARSED, () => {
          setMsg("");
          video.play().catch(() => {});
        });
        hls.on(Hls.Events.ERROR, (_e, data) => {
          if (data.fatal) {            // stream not up yet or dropped: retry
            setMsg("Waiting for stream...");
            hls.destroy();
            retry = setTimeout(start, 3000);
          }
        });
      } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
        video.src = HLS_URL;           // Safari plays HLS natively
      }
    }

    start();
    return () => {
      clearTimeout(retry);
      if (hls) hls.destroy();
    };
  }, []);

  return (
    <div className="video">
      <video ref={ref} muted autoPlay playsInline controls />
      {msg && <div className="video-msg">{msg}</div>}
    </div>
  );
}