S=/opt/nvidia/deepstream/deepstream-9.2/samples
echo "== models =="; ls $S/models
echo "== color configs =="; find /opt/nvidia/deepstream -iname '*color*' 2>/dev/null | head -20
echo "== secondary configs =="; ls $S/configs/deepstream-app | grep -i -E "secondary|sgie"
echo "== test2 sgie =="; grep -n -E "onnx|model-file|labelfile|operate-on|gie-unique" /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test2/dstest2_sgie*_config.yml
