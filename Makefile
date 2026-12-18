OFX_SDK ?= /opt/resolve/Developer/OpenFX
CUDAPATH ?= /usr/local/cuda

CXX := g++
NVCC := $(CUDAPATH)/bin/nvcc

CXXFLAGS := -O3 -std=gnu++17 -fPIC -fvisibility=hidden -pthread \
            -I$(OFX_SDK)/OpenFX-1.4/include \
            -I$(OFX_SDK)/Support/include

NVCCFLAGS := -O3 -std=c++17 --compiler-options="-fPIC" \
             -gencode arch=compute_75,code=sm_75 \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_120,code=sm_120 \
             -gencode arch=compute_75,code=compute_75

LDFLAGS := -shared -fvisibility=hidden -pthread -L$(CUDAPATH)/lib64 -lcudart_static -ldl -lrt

BUNDLE_NAME := DenoiseProfiled.ofx.bundle
BUNDLE_DIR  := $(BUNDLE_NAME)/Contents/Linux-x86-64
TARGET_OFX  := DenoiseProfiled.ofx

SUPPORT_OBJS := ofxsCore.o ofxsImageEffect.o ofxsInteract.o ofxsLog.o \
                ofxsMultiThread.o ofxsParams.o ofxsProperty.o ofxsPropertyValidation.o

PLUGIN_OBJS := DenoiseProfiledPlugin.o DenoiseCPU.o CudaKernel.o

all: $(BUNDLE_DIR)/$(TARGET_OFX)

$(BUNDLE_DIR)/$(TARGET_OFX): $(PLUGIN_OBJS) $(SUPPORT_OBJS)
	$(CXX) $^ -o $(TARGET_OFX) $(LDFLAGS)
	mkdir -p $(BUNDLE_DIR)
	cp $(TARGET_OFX) $(BUNDLE_DIR)/$(TARGET_OFX)

DenoiseProfiledPlugin.o: DenoiseProfiledPlugin.cpp DenoiseProfiledPlugin.h DenoiseCommon.h
	$(CXX) -c $< -o $@ $(CXXFLAGS)

DenoiseCPU.o: DenoiseCPU.cpp DenoiseCommon.h DenoiseMath.h
	$(CXX) -c $< -o $@ $(CXXFLAGS)

CudaKernel.o: CudaKernel.cu DenoiseCommon.h DenoiseMath.h
	$(NVCC) -c $< -o $@ $(NVCCFLAGS)

%.o: $(OFX_SDK)/Support/Library/%.cpp
	$(CXX) -c $< -o $@ $(CXXFLAGS)

clean:
	rm -f *.o $(TARGET_OFX) test_denoise
	rm -rf $(BUNDLE_NAME)

install: all
	@STAGE="/usr/OFX/Plugins/.$(BUNDLE_NAME).tmp.$$$$"; \
	if [ -w /usr/OFX/Plugins ]; then \
		rm -rf "$$STAGE" && cp -a "$(BUNDLE_NAME)" "$$STAGE" && chmod -R a+rX "$$STAGE" && rm -rf "/usr/OFX/Plugins/$(BUNDLE_NAME)" && mv -f "$$STAGE" "/usr/OFX/Plugins/$(BUNDLE_NAME)"; \
	else \
		sudo rm -rf "$$STAGE" && sudo cp -a "$(BUNDLE_NAME)" "$$STAGE" && sudo chmod -R a+rX "$$STAGE" && sudo rm -rf "/usr/OFX/Plugins/$(BUNDLE_NAME)" && sudo mv -f "$$STAGE" "/usr/OFX/Plugins/$(BUNDLE_NAME)"; \
	fi
	@echo "Installed $(BUNDLE_NAME) atomically to /usr/OFX/Plugins/$(BUNDLE_NAME)"

.PHONY: all clean install
