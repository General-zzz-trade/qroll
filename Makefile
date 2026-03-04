PY_EXT := $(shell python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYBIND_INCLUDES := $(shell python3 -m pybind11 --includes)

.PHONY: build clean test bench

build:
	g++ -std=c++17 -O3 -march=native -fPIC -shared \
		$(PYBIND_INCLUDES) \
		-Iinclude \
		-o python/qroll/_qroll$(PY_EXT) \
		src/bindings.cpp

clean:
	rm -f python/qroll/_qroll*.so

test: build
	PYTHONPATH=python pytest tests/ -x -q

bench: build
	PYTHONPATH=python python benchmarks/bench_all.py
