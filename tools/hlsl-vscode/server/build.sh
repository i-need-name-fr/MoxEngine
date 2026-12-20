#!/bin/bash
# bash server/build.sh : builds bin/mox-hlsl-server.exe with the g++ of msys2 , everything is static
cd "$(dirname "$0")" && mkdir -p ../bin
SDK=${VULKAN_SDK:-C:/VulkanSDK/1.4.341.1}
PATH=/c/msys64/ucrt64/bin:$PATH g++ -std=c++20 -O2 -w -I"${SDK//\\//}/Include" server.cpp -o ../bin/mox-hlsl-server.exe -static -s -lole32 -loleaut32 -luuid -lshell32
