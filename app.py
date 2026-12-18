"""Real-time vehicle analytics pipeline (NVIDIA DeepStream, pyservicemaker).

Flow:
    RTSP in -> nvstreammux -> detector (TrafficCamNet) -> tracker (NvDCF)
            -> color classifier (secondary nvinfer, car crops only)
            -> OSD -> H.264 -> RTSP out (annotated stream for the dashboard)

A probe on the classifier output watches each tracked car. When a car's center
crosses the counting line, one event (run, vehicle id, color, direction, time)
is queued; a background thread writes it to PostgreSQL so the database can
never stall the video pipeline.

Database settings are read from the environment (POSTGRES_* variables).
"""
import os
import queue
import threading
import uuid
from datetime import datetime, timezone

import psycopg2
from pyservicemaker import Pipeline, Probe, BatchMetadataOperator

# --- Configuration -------------------------------------------------------
RTSP_IN = os.environ.get("RTSP_IN", "rtsp://localhost:8554/traffic")
RTSP_OUT = os.environ.get("RTSP_OUT", "rtsp://localhost:8554/annotated")

DS = "/opt/nvidia/deepstream/deepstream-9.2"
TRACKER_LIB = f"{DS}/lib/libnvds_nvmultiobjecttracker.so"
TRACKER_CFG = f"{DS}/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml"
PGIE_CFG = "/workspace/config_infer_primary.txt"   # detector
SGIE_CFG = "/workspace/config_infer_color.txt"     # color classifier

FRAME_W, FRAME_H = 1280, 720   # nvstreammux output size; LINE_Y is in these coordinates
LINE_Y = 300                   # horizontal counting line
CAR_CLASS = 0                  # TrafficCamNet class id: 0 = car

PRUNE_EVERY = 600              # frames between memory clean-ups
MAX_AGE_FRAMES = 900           # forget tracker ids not seen for this many frames

# Tracker ids restart from 0 on every run, so each run gets its own id.
RUN_ID = str(uuid.uuid4())

# Probe thread -> writer thread
events = queue.Queue()

INSERT_SQL = (
    "INSERT INTO vehicle_events (run_id, vehicle_id, color, direction, crossed_at) "
    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (run_id, vehicle_id) DO NOTHING"
)


# --- Database writer -----------------------------------------------------
def db_connect():
    """Open a PostgreSQL connection from the POSTGRES_* environment variables."""
    return psycopg2.connect(
        host=os.environ["POSTGRES_HOST"], port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"], user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"])


def writer():
    """Background thread: take crossing events off the queue and insert them."""
    conn = None
    while True:
        event = events.get()
        for _ in range(3):                       # retry, reconnecting if needed
            try:
                if conn is None or conn.closed:
                    conn = db_connect()
                with conn.cursor() as cur:
                    cur.execute(INSERT_SQL, event)
                conn.commit()
                break
            except Exception as exc:
                print("DB error:", exc, flush=True)
                conn = None


# --- Line-crossing probe -------------------------------------------------
class LineCounter(BatchMetadataOperator):
    """Counts each tracked car once, when its center crosses LINE_Y."""

    def __init__(self):
        super().__init__()
        self.last_y = {}      # tracker id -> previous center y
        self.last_seen = {}   # tracker id -> last frame number it appeared in
        self.color = {}       # tracker id -> latest color label
        self.counted = set()  # ids already counted (once per vehicle)
        self.totals = {"down": 0, "up": 0}

    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:
            for obj in frame.object_items:
                if obj.class_id == CAR_CLASS:
                    self._process_car(obj, frame.frame_number)
            if frame.frame_number % PRUNE_EVERY == 0:
                self._prune(frame.frame_number)

    def _process_car(self, obj, frame_number):
        vid = obj.object_id
        self.last_seen[vid] = frame_number
        self._read_color(obj, vid)

        rect = obj.rect_params
        center_y = rect.top + rect.height / 2
        prev_y = self.last_y.get(vid)
        self.last_y[vid] = center_y
        if prev_y is None or vid in self.counted:
            return

        direction = None
        if prev_y < LINE_Y <= center_y:
            direction = "down"    # toward the camera
        elif prev_y >= LINE_Y > center_y:
            direction = "up"      # away from the camera
        if direction:
            self._record(vid, direction)

    def _read_color(self, obj, vid):
        """Remember the color label from the classifier's metadata, if present."""
        for result in obj.classifier_items:
            if result.n_labels > 0:
                self.color[vid] = result.get_n_label(0)
                return

    def _record(self, vid, direction):
        self.counted.add(vid)
        self.totals[direction] += 1
        color = self.color.get(vid, "unknown")
        events.put((RUN_ID, vid, color, direction, datetime.now(timezone.utc)))
        print(f"CROSS id={vid} dir={direction} color={color} totals={self.totals}", flush=True)

    def _prune(self, frame_number):
        """Drop state for ids not seen recently so memory stays bounded.

        Tracker ids are never reused within a run, so forgetting an old id
        cannot cause a double count.
        """
        stale = [v for v, seen in self.last_seen.items() if frame_number - seen > MAX_AGE_FRAMES]
        for vid in stale:
            for table in (self.last_seen, self.last_y, self.color):
                table.pop(vid, None)
            self.counted.discard(vid)


# --- Pipeline ------------------------------------------------------------
def build_pipeline(counter):
    """Assemble the DeepStream pipeline and attach the counting probe."""
    return (Pipeline("vehicles")
            .add("nvurisrcbin", "src", {"uri": RTSP_IN})
            .add("nvstreammux", "mux", {"batch-size": 1, "width": FRAME_W,
                                        "height": FRAME_H, "live-source": 1})
            .add("nvinfer", "pgie", {"config-file-path": PGIE_CFG})
            .add("nvtracker", "tracker", {"ll-config-file": TRACKER_CFG,
                                          "ll-lib-file": TRACKER_LIB})
            .add("nvinfer", "sgie", {"config-file-path": SGIE_CFG})
            .add("nvdsosd", "osd")
            .add("nvvideoconvert", "conv")
            .add("nvv4l2h264enc", "enc", {"bitrate": 2000000, "iframeinterval": 30})
            .add("h264parse", "parse")
            # protocols=4 means TCP only (the MediaMTX container maps TCP ports only)
            .add("rtspclientsink", "out", {"location": RTSP_OUT, "protocols": 4})
            .link(("src", "mux"), ("", "sink_%u"))
            .link("mux", "pgie", "tracker", "sgie", "osd", "conv", "enc", "parse", "out")
            .attach("sgie", Probe("counter", counter)))


def main():
    threading.Thread(target=writer, daemon=True).start()
    print("RUN_ID", RUN_ID, flush=True)
    build_pipeline(LineCounter()).start().wait()


if __name__ == "__main__":
    main()