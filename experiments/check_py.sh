python3 --version
python3 -c "import gi; print('gi ok')" 2>&1 | tail -1
python3 -c "import pyds; print('pyds ok')" 2>&1 | tail -1
python3 -c "import pyservicemaker; print('pyservicemaker ok')" 2>&1 | tail -1
pip list 2>/dev/null | grep -i -E "pyds|pyservicemaker|psycopg|zmq|numpy|opencv"
