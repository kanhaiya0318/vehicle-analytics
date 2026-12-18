# Real-Time Vehicle Analytics Pipeline

An end-to-end computer vision pipeline: a live RTSP stream goes through an NVIDIA DeepStream pipeline that detects and tracks vehicles, classifies their color, and counts them as they cross a line. Every count is stored in PostgreSQL and shown on a live React dashboard.

Built for the Elansol Technologies Computer Vision internship assignment.

![Dashboard](docs/dashboard.png)

## Architecture

```
traffic.mp4 ─FFmpeg─▶ MediaMTX ──rtsp /traffic──▶ DeepStream (Docker, GPU)
                         ▲                          │  detector → tracker → color classifier
                         │ rtsp /annotated          ├─▶ line-crossing probe ─▶ queue ─▶ writer thread ─▶ PostgreSQL
                         └──────────────────────────┘  └─▶ OSD + H.264 encode (boxes, IDs, colors)

MediaMTX ──HLS :8888──▶ React dashboard (live video)
PostgreSQL ◀── Express API ◀── React dashboard (stats and table, polled every 2 s)
```

### How it works

1. **Ingestion.** FFmpeg loops an MP4 into MediaMTX as a live RTSP stream (`rtsp://localhost:8554/traffic`).
2. **Detection.** A primary `nvinfer` (TrafficCamNet) detects objects. Only the `car` class is used.
3. **Tracking.** `nvtracker` (NvDCF) gives each vehicle a persistent ID, so one vehicle is never counted twice.
4. **Color classification.** A secondary `nvinfer` runs only on the cropped boxes of detected cars (`operate-on-class-ids=0`). It is a ResNet18 fine-tuned by us (see [Color classifier](#color-classifier)).
5. **Line crossing.** A Python probe (built on `pyservicemaker`) remembers each tracked vehicle's previous center position. When the center moves across the counting line, the vehicle is counted once with a direction.
6. **Persistence.** The probe never talks to the database directly. It puts the event on a queue, and a background thread inserts it into PostgreSQL, so a slow database cannot stall the video pipeline.
7. **Dashboard.** An Express API reads PostgreSQL. The React app polls it every 2 seconds and shows the total, the up/down split, a color breakdown and the most recent crossings.
8. **Live video.** After the color classifier, `nvdsosd` draws boxes, IDs and color labels, the video is H.264-encoded and published back to MediaMTX as `rtsp://localhost:8554/annotated`. The dashboard plays it over HLS with `hls.js`.

### Counting logic

- The counting line is horizontal at `y = 300` in the 1280x720 frame (`LINE_Y` in `app.py`).
- The center of a vehicle's box moving from above the line to below it is `down` (toward the camera). Moving the other way is `up` (away).
- Each tracker ID is counted at most once per run. `UNIQUE (run_id, vehicle_id)` in the database enforces this as well.
- Tracker IDs restart from 0 on every run, so each run gets its own `run_id` (a UUID).

## Repository layout

```
.
├── app.py                    # DeepStream pipeline + line-crossing probe + DB writer
├── config_infer_primary.txt  # Primary detector config (TrafficCamNet, batch size 1)
├── config_infer_color.txt    # Secondary color classifier config
├── Dockerfile                # DeepStream 9.2 image + psycopg2, pyzmq, pyyaml
├── run.sh                    # Runs a script inside the GPU container
├── run_app.sh                # Entry point used by run.sh to start app.py
├── schema.sql                # PostgreSQL table definition
├── train_color.py            # Fine-tunes the color classifier
├── export_color.py           # Exports the trained model to ONNX
├── docs/                     # Screenshots
├── models/color/             # color.onnx and labels.txt (trained color classifier)
├── backend/                  # Express API
├── frontend/                 # React dashboard (Vite)
├── .env.example              # Template for database settings
└── README.md
```

## Prerequisites

| Requirement | Notes |
|---|---|
| NVIDIA GPU | Tested on an RTX 3050 (4 GB) |
| NVIDIA driver on Windows | A recent version that supports DeepStream 9.2 (check the DeepStream 9.2 release notes) |
| Windows 11 + WSL2 (Ubuntu 24.04) | Or native Linux with an NVIDIA GPU |
| Docker Engine + NVIDIA Container Toolkit | `docker run --gpus all ...` must work |
| Node.js 20.6 or newer | Needed for `node --env-file` and the Vite frontend |
| FFmpeg | Publishes the video to MediaMTX |
| Python 3.12 (training only) | Only needed to retrain the color model |

DeepStream itself needs no host install: it runs from NVIDIA's container image `ghcr.io/nvidia/deepstream:9.2-triton-multiarch`. Pull it once:

```bash
docker pull ghcr.io/nvidia/deepstream:9.2-triton-multiarch
```

## Setup

### 1. Clone and configure

```bash
git clone https://github.com/kanhaiya0318/vehicle-analytics.git
cd vehicle-analytics
cp .env.example .env        # then edit POSTGRES_PASSWORD
```

Environment variables (`.env`):

| Variable | Example | Purpose |
|---|---|---|
| `POSTGRES_USER` | `vehicle` | Database user |
| `POSTGRES_PASSWORD` | *(choose one)* | Database password |
| `POSTGRES_DB` | `analytics` | Database name |
| `POSTGRES_HOST` | `localhost` | Database host |
| `POSTGRES_PORT` | `5432` | Database port |

`.env` is git-ignored. Never commit real passwords.

### 2. Start MediaMTX (RTSP server)

```bash
docker run -d --name mediamtx --restart unless-stopped \
  -p 8554:8554 -p 8888:8888 bluenviron/mediamtx:1
```

### 3. Publish a video as a live stream

Put a traffic video next to the code as `traffic.mp4` (not included in the repo), then:

```bash
ffmpeg -re -stream_loop -1 -i traffic.mp4 -an -c:v libx264 -preset veryfast \
  -tune zerolatency -bf 0 -g 30 -f rtsp -rtsp_transport tcp rtsp://localhost:8554/traffic
```

Leave it running. Check it in VLC with `rtsp://localhost:8554/traffic`.

### 4. Start PostgreSQL and create the table

```bash
set -a; source .env; set +a
docker run -d --name postgres --restart unless-stopped \
  -e POSTGRES_USER=$POSTGRES_USER -e POSTGRES_PASSWORD=$POSTGRES_PASSWORD \
  -e POSTGRES_DB=$POSTGRES_DB -p 127.0.0.1:5432:5432 \
  -v pgdata:/var/lib/postgresql/data postgres:16

docker exec -i postgres psql -U $POSTGRES_USER -d $POSTGRES_DB < schema.sql
```

Table `vehicle_events`:

| Column | Type | Description |
|---|---|---|
| `id` | BIGSERIAL | Primary key |
| `run_id` | UUID | One value per pipeline run |
| `vehicle_id` | BIGINT | Tracker ID within that run |
| `color` | TEXT | Predicted color (`unknown` if no prediction) |
| `direction` | TEXT | `up` or `down` |
| `crossed_at` | TIMESTAMPTZ | UTC time of the crossing |

### 5. Build the DeepStream image

```bash
docker build -t vehicle-ds .
```

This adds `psycopg2-binary`, `pyzmq` and `pyyaml` on top of the DeepStream image.

### 6. Start the API

```bash
cd backend && npm install && cd ..
node --env-file=.env backend/server.js
```

| Endpoint | Returns |
|---|---|
| `GET /api/stats` | `{ total, colors: [{color, n}], directions: [{direction, n}] }` |
| `GET /api/events?limit=20` | Most recent crossings (max 100) |

### 7. Start the dashboard

```bash
cd frontend
npm install
npm run dev -- --host
```

Open http://localhost:5173. Set `VITE_API_URL` if the API is not on `http://localhost:4000`.

### 8. Run the pipeline

```bash
chmod +x run.sh
./run.sh run_app.sh > logs/app.log 2>&1
```

- The first run builds two TensorRT engines (detector and color classifier), which takes about a minute. They are cached and later runs start in seconds.
- Watch the dashboard update as vehicles cross the line. Stop the pipeline with `Ctrl+C`.
- `run.sh` uses `--network host` so the container can reach MediaMTX on `localhost`.


### Live annotated video

While the pipeline runs, the annotated stream is available at:

- VLC: `rtsp://localhost:8554/annotated`
- Browser/HLS: `http://localhost:8888/annotated/index.m3u8` (the dashboard plays this)

HLS adds a delay of about 3 to 6 seconds. Set `VITE_HLS_URL` to change the stream URL.

### Stopping

Press `Ctrl+C` in the pipeline terminal, or from another terminal:

```bash
docker stop $(docker ps -q --filter ancestor=vehicle-ds)
```

To reset the data before a demo:

```bash
docker exec postgres psql -U vehicle -d analytics -c "TRUNCATE vehicle_events RESTART IDENTITY;"
```

## Pipeline configuration

| What | Where |
|---|---|
| RTSP source URL | `uri` in `app.py` |
| Counting line position | `LINE_Y` in `app.py` (frame is scaled to 1280x720) |
| Detected class counted | `CAR_CLASS` in `app.py` (TrafficCamNet: 0 = car) |
| Detector settings | `config_infer_primary.txt` |
| Color classifier settings | `config_infer_color.txt` (normalization `1/255`, 224x224 input, runs on car crops only) |
| Tracker | NvDCF, DeepStream sample config `config_tracker_NvDCF_perf.yml` |

## Color classifier

DeepStream 9.2 ships no color model, so we trained one.

- **Model:** ResNet18 pretrained on ImageNet, fine-tuned for color.
- **Data:** the [VCoR](https://www.kaggle.com/datasets/landrykezebou/vcor-vehicle-color-recognition-dataset) dataset (15 colors, about 7,700 training and 1,550 validation images).
- **Classes (11):** black, white, silver, grey, red, blue, green, yellow, orange, brown, other. We merged `beige`, `tan` and `gold` into `brown`, and `pink` and `purple` into `other`, because they are visually close and rare on highways.
- **Augmentation:** random shrink-and-blur ("degrade") to imitate small, distant highway crops, plus brightness and contrast jitter. Hue is never shifted, since that would change the label.
- **Result:** 92.8% validation accuracy, and 93.0% on a second validation set of tiny 40 px crops.
- **Known weakness:** silver, grey and white are the most commonly confused colors on small, low-contrast vehicles.
- **Export:** softmax is baked into the ONNX model, so `nvinfer` receives probabilities.

Retraining:

```bash
python3 -m venv .venv-train && source .venv-train/bin/activate
pip install torch torchvision onnx onnxscript pillow kaggle
kaggle datasets download -d landrykezebou/vcor-vehicle-color-recognition-dataset -p data --unzip
python3 train_color.py
python3 export_color.py                         # writes models/color/color.onnx and labels.txt
rm -f models/color/color.onnx_b16_gpu0_fp16.engine   # delete the old cached engine
```

`export_color.py` is the reliable export step. The export at the end of `train_color.py` can fail depending on the PyTorch version.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `404 Not Found` from rtspsrc / pipeline can't connect | The FFmpeg publisher is not running. Start it and check the stream in VLC. |
| Dashboard says "API offline" | Start the Express API and check `.env`. |
| Container cannot use the GPU | Check `docker run --rm --gpus all ghcr.io/nvidia/deepstream:9.2-triton-multiarch nvidia-smi` and the NVIDIA Container Toolkit install. |
| NVDEC/NVENC errors on WSL2 | `run.sh` mounts `libnvcuvid.so.1` and `libnvidia-encode.so.1` from `/usr/lib/wsl/lib`. Check those files exist. |
| Colors still wrong after retraining | Delete the cached `.engine` file in `models/color/`. |
| First start is slow | TensorRT is building engines. This happens once. |

## Limitations

- Only the `car` class is counted.
- Color accuracy drops on very small, blurry or backlit vehicles.
- The counting line is fixed in code, not configurable from the dashboard.
- The live video uses HLS, so it lags real time by a few seconds.