CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
QWEN_PYTHON ?= python3
MODEL ?=
SERVE_ARGS ?=

ifneq ($(wildcard vendor/metal-cpp/Foundation/Foundation.hpp),)
METAL_CPP ?= vendor/metal-cpp
else
METAL_CPP ?= $(shell "$(QWEN_PYTHON)" -c 'from pathlib import Path; from sysconfig import get_path; print(Path(get_path("platlib")) / "mlx/include/metal_cpp")')
endif

.PHONY: all metal pack serve test test-metal
all: build/qwen
metal: build/qwen-metal
pack:
	"$(QWEN_PYTHON)" tools/models.py $(if $(MODEL),--model "$(MODEL)")
serve: build/qwen-metal
	"$(QWEN_PYTHON)" tools/serve.py $(if $(MODEL),--model "$(MODEL)") $(SERVE_ARGS)

test:
	"$(QWEN_PYTHON)" -m unittest discover -s tests
test-metal: metal
	QWEN_TEST_METAL=1 QWEN_TEST_MODEL="$(MODEL)" "$(QWEN_PYTHON)" -m unittest discover -s tests

ENGINE_HEADERS := src/core.hpp src/cpu_backend.hpp src/models/qwen35.hpp src/runtime.hpp src/worker.hpp

build/qwen: src/qwen.cpp $(ENGINE_HEADERS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -ffp-contract=off $< -o $@

build/metal_source.hpp: src/kernels.metal
	mkdir -p build
	{ printf 'static constexpr auto metal_source = R"MSL(\n'; cat $<; printf '\n)MSL";\n'; } > $@

build/qwen-metal: src/qwen.cpp $(ENGINE_HEADERS) src/metal_backend.hpp build/metal_source.hpp
	@headers="$(METAL_CPP)"; \
	if [ ! -f "$$headers/Foundation/Foundation.hpp" ] || [ ! -f "$$headers/Metal/Metal.hpp" ]; then \
		echo "metal-cpp headers not found in $$headers. Set METAL_CPP to the directory containing Foundation/ and Metal/." >&2; \
		exit 1; \
	fi; \
	$(CXX) $(CXXFLAGS) -ffp-contract=off -DQWEN_METAL -Ibuild -isystem "$$headers" $< \
		-framework Metal -framework Foundation -framework QuartzCore -o $@
