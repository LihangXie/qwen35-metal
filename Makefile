CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
METAL_CPP ?= vendor/metal-cpp

.PHONY: all metal
all: build/qwen
metal: build/qwen-metal

build/qwen: qwen.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -ffp-contract=off $< -o $@

build/metal_source.hpp: kernels.metal
	mkdir -p build
	{ printf 'static constexpr auto metal_source = R"MSL(\n'; cat $<; printf '\n)MSL";\n'; } > $@

build/qwen-metal: qwen.cpp metal_backend.hpp build/metal_source.hpp
	$(CXX) $(CXXFLAGS) -ffp-contract=off -DQWEN_METAL -isystem "$(METAL_CPP)" qwen.cpp \
		-framework Metal -framework Foundation -framework QuartzCore -o $@
