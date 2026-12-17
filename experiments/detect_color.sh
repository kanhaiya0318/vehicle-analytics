#!/bin/bash
LIB=/opt/nvidia/deepstream/deepstream-9.2/lib/libnvds_nvmultiobjecttracker.so
TRK=/opt/nvidia/deepstream/deepstream-9.2/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml
timeout -s INT 60 gst-launch-1.0 -e \
  rtspsrc location=rtsp://localhost:8554/traffic latency=200 ! \
    rtph264depay ! h264parse ! nvv4l2decoder ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1280 height=720 live-source=1 ! \
  nvinfer config-file-path=/workspace/config_infer_primary.txt batch-size=1 ! \
  nvtracker tracker-width=640 tracker-height=384 ll-lib-file=$LIB ll-config-file=$TRK ! \
  nvinfer config-file-path=/workspace/config_infer_color.txt ! \
  nvdsosd ! nvvideoconvert ! nvv4l2h264enc ! h264parse ! qtmux ! \
  filesink location=/workspace/outputs/color_check.mp4