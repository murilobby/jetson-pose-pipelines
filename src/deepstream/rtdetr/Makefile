# Na Jetson: make -C src/deepstream/rtdetr   (gera libnvdsinfer_rtdetr.so nesta pasta)
CUDA_VER ?= 12.6
DS ?= /opt/nvidia/deepstream/deepstream
CXXFLAGS = -O2 -Wall -Wextra -fPIC -std=c++17 -I$(DS)/sources/includes -I/usr/local/cuda-$(CUDA_VER)/include

libnvdsinfer_rtdetr.so: nvdsparsebbox_rtdetr.cpp
	g++ $(CXXFLAGS) -shared -o $@ $<

clean:
	rm -f libnvdsinfer_rtdetr.so
