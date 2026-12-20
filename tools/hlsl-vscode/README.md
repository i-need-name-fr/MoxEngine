# Mox HLSL

HLSL in VS Code , on top of `dxcompiler.dll` : what the editor says is what the compiler will get . Made for MoxEngine , works in any project .

- **Errors while typing** : a fast check on every change ( up to ~40 ms on the shaders of the engine ) , then the full compilation to SPIR-V in a process of its own .
- **Completion** from the compiler itself : `features.` ( `ConstantBuffer<T>` ) , structures , templates , swizzles , `RayQuery` , `RAY_FLAG_*` , SER ( `dx::HitObject` ) , `SV_*` , `[[vk::...]]` , stages , paths of `#include` .
- **Headers without a reload** : a change of a header ( also unsaved ) checks every open shader that includes it .
- **`#include` without a folder** : the folder of the file , the include folders , then up from the file that asks , then the whole project ( the nearest one wins ) . A compiler does not search like this , so such a line gets a warning with a fix that writes the right path . In the completion a file is found by its name alone .
- **Headers are checked through a shader** that includes them , the status bar shows which one , a click chooses another . A set that no shader includes yet ( `MOX_..._INCLUDED` ) is checked alone .
- **Colours by the meaning** ( semantic tokens ) : namespaces , structures , fields , macros , parameters .
- **Signatures** with all the overloads , hover , go to definition , references , outline , the names of the parameters , grey inactive `#if` .
- **The project** is found by itself : `DXCManager.hpp` ( MoxEngine , its flags and folders are used ) , `.git` , `CMakeLists.txt` , `.sln` ... Another project gets `-spirv -T lib_6_7 -HV 202x` , `mox-hlsl.flags` changes it .

## Descriptor heap and SER

`ResourceDescriptorHeap` / `SamplerDescriptorHeap` work in the completion and in the check . DXC lowers them to runtime arrays of descriptors . For `SPV_EXT_descriptor_heap` set `mox-hlsl.dxcompiler` to a DXC that knows `-fspv-use-descriptor-heap` and turn on `mox-hlsl.nativeDescriptorHeap` .

SER needs `lib_6_9` , and the DXC of the Vulkan SDK 1.4.341.1 does not generate SPIR-V for it yet ( `TraceRay intrinsic function unimplemented` ) : the completion is there , the compilation says the truth .

## Build

```
bash server/build.sh                  the server , g++ of msys2
python build_vsix.py                  mox-hlsl-<version>.vsix
code --install-extension mox-hlsl-0.3.0.vsix
```

`test.js` checks all of it on the shaders of the engine ( `node test.js all` compiles every one of them ) , `server/dxcisense.h` is from microsoft/DirectXShaderCompiler .
