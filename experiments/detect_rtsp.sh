#!/bin/bash
set -x
C=/opt/nvidia/deepstream/deepstream-9.2/samples/configs/deepstream-app
timeout -s INT 90 gst-launch-1.0 -e \
  rtspsrc location=rtsp://localhost:8554/traffic latency=200 ! \
    rtph264depay ! h264parse ! nvv4l2decoder ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1280 height=720 live-source=1 ! \
  nvinfer config-file-path=/workspace/config_infer_primary.txt batch-size=1 ! \
  nvtracker tracker-width=640 tracker-height=384 \
    ll-lib-file=/opt/nvidia/deepstream/deepstream-9.2/lib/libnvds_nvmultiobjecttracker.so \
    ll-config-file=$C/config_tracker_NvDCF_perf.yml ! \
  nvdsosd ! nvvideoconvert ! nvv4l2h264enc ! h264parse ! qtmux ! \
  filesink location=/workspace/detected_rtsp.mp4

# Cache the freshly built TensorRT engine on the host (first run only)
E=/workspace/engines/trafficcam_b1_fp16.engine
[ -f "$E" ] || cp /opt/nvidia/deepstream/deepstream-9.2/samples/models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx_b1_gpu0_fp16.engine "$E"
