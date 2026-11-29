make clean
make
rm src/tensorplus/tps.so
mv tps.so src/tensorplus/tps.so
.venv/bin/python3 -m uv build --wheel
