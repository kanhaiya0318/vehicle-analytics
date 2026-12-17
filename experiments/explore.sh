python3 -c "import pyservicemaker as p, os; print(os.path.dirname(p.__file__))"
python3 -c "import pyservicemaker as p; print([n for n in dir(p) if not n.startswith('_')])"
find /opt/nvidia/deepstream -ipath '*service-maker*' -name '*.py' 2>/dev/null | head -30
