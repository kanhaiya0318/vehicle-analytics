S=/opt/nvidia/deepstream/deepstream-9.2/service-maker/sources
echo "== sample apps =="; find $S/apps -name '*.py' 2>/dev/null | head -30
echo "== Flow methods =="; grep -n "    def [a-z]" $S/python/src/pyservicemaker/flow.py | cut -c1-130
echo "== metadata usage =="; grep -rn -E "tracking_id|rect_params|class_id|object_items|BatchMetadataOperator" $S/apps $S/modules --include=*.py 2>/dev/null | head -25 | cut -c1-190
