import os, queue, threading, uuid
from datetime import datetime, timezone

import psycopg2
from pyservicemaker import Pipeline, Probe, BatchMetadataOperator

LIB = "/opt/nvidia/deepstream/deepstream-9.2/lib/libnvds_nvmultiobjecttracker.so"
TRK = "/opt/nvidia/deepstream/deepstream-9.2/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml"

LINE_Y = 300          # counting line, in 1280x720 frame coordinates
CAR_CLASS = 0         # TrafficCamNet: 0 = car
RUN_ID = str(uuid.uuid4())   # tracker ids restart every run, so each run gets its own id

events = queue.Queue()       # probe -> writer thread


def db_connect():
    return psycopg2.connect(
        host=os.environ["POSTGRES_HOST"], port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"], user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"])


def writer():
    """Background thread: takes crossing events off the queue and inserts them."""
    conn = None
    while True:
        ev = events.get()
        for _ in range(3):                       # retry, reconnecting if needed
            try:
                if conn is None or conn.closed:
                    conn = db_connect()
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO vehicle_events (run_id, vehicle_id, color, direction, crossed_at) "
                        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (run_id, vehicle_id) DO NOTHING",
                        ev)
                conn.commit()
                break
            except Exception as e:
                print("DB error:", e, flush=True)
                conn = None


class LineCounter(BatchMetadataOperator):
    def __init__(self):
        super().__init__()
        self.last_y = {}      # tracker id -> previous center y
        self.color = {}       # tracker id -> latest color label
        self.counted = set()  # ids already counted (once per vehicle)
        self.totals = {"down": 0, "up": 0}

    def handle_metadata(self, batch_meta):
        for frame in batch_meta.frame_items:
            for obj in frame.object_items:
                if obj.class_id != CAR_CLASS:
                    continue
                vid = obj.object_id
                for c in obj.classifier_items:        # color model's result
                    if c.n_labels > 0:
                        self.color[vid] = c.get_n_label(0)
                        break
                r = obj.rect_params
                cy = r.top + r.height / 2
                prev = self.last_y.get(vid)
                self.last_y[vid] = cy
                if prev is None or vid in self.counted:
                    continue
                direction = None
                if prev < LINE_Y <= cy:
                    direction = "down"    # toward camera
                elif prev >= LINE_Y > cy:
                    direction = "up"      # away from camera
                if direction:
                    self.counted.add(vid)
                    self.totals[direction] += 1
                    color = self.color.get(vid, "unknown")
                    events.put((RUN_ID, vid, color, direction, datetime.now(timezone.utc)))
                    print(f"CROSS id={vid} dir={direction} color={color} totals={self.totals}", flush=True)


threading.Thread(target=writer, daemon=True).start()
print("RUN_ID", RUN_ID, flush=True)

(Pipeline("vehicles")
 .add("nvurisrcbin", "src", {"uri": "rtsp://localhost:8554/traffic"})
 .add("nvstreammux", "mux", {"batch-size": 1, "width": 1280, "height": 720, "live-source": 1})
 .add("nvinfer", "pgie", {"config-file-path": "/workspace/config_infer_primary.txt"})
 .add("nvtracker", "tracker", {"ll-config-file": TRK, "ll-lib-file": LIB})
 .add("nvinfer", "sgie", {"config-file-path": "/workspace/config_infer_color.txt"})
 .add("nvdsosd", "osd")
 .add("nvvideoconvert", "conv")
 .add("nvv4l2h264enc", "enc", {"bitrate": 2000000, "iframeinterval": 30})
 .add("h264parse", "parse")
 .add("rtspclientsink", "out", {"location": "rtsp://localhost:8554/annotated", "protocols": 4})
 .link(("src", "mux"), ("", "sink_%u"))
 .link("mux", "pgie", "tracker", "sgie", "osd", "conv", "enc", "parse", "out")
 .attach("sgie", Probe("counter", LineCounter()))
 .start().wait())



