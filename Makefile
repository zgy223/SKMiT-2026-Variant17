ARCH=sm_60
HOST_COMP=mpicc
HOST_LINK=mpic++
NVCC=nvcc
TARGET=variant17_cuda
CXXFLAGS=-O2 -std=c++11

all: $(TARGET)

variant17_cuda.o: variant17_cuda.cu
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -c $< -o $@


$(TARGET): variant17_cuda.o
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_LINK) $< -o $@

clean:
	rm -f $(TARGET) variant17_cuda.o

.PHONY: all clean
