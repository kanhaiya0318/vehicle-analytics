D=/opt/nvidia/deepstream/deepstream-9.2/service-maker/sources/apps/python/pipeline_api/deepstream_test2_app
echo "== folder =="; ls -la $D
echo "== test2.py =="; sed -n '16,200p' $D/deepstream_test2.py
