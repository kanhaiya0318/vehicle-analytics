FROM ghcr.io/nvidia/deepstream:9.2-triton-multiarch
RUN pip install --no-cache-dir --break-system-packages pyyaml psycopg2-binary pyzmq
