#!/bin/bash
set -x
D=/opt/nvidia/deepstream/deepstream-9.2/samples
C=$D/configs/deepstream-app

ls $C/config_infer_primary.txt $C/config_tracker_NvDCF_perf.yml

gst-launch-1.0 -e \
  filesrc location=$D/streams/sample_1080p_h264.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1280 height=720 ! \
  nvinfer config-file-path=$C/config_infer_primary.txt batch-size=1 ! \
  nvtracker tracker-width=640 tracker-height=384 \
    ll-lib-file=/opt/nvidia/deepstream/deepstream-9.2/lib/libnvds_nvmultiobjecttracker.so \
    ll-config-file=$C/config_tracker_NvDCF_perf.yml ! \
  nvdsosd ! nvvideoconvert ! nvv4l2h264enc ! h264parse ! qtmux ! \
  filesink location=/workspace/detected.mp4
echo "EXIT CODE: $?"
