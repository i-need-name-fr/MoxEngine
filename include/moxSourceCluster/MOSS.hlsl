#pragma once
// #include "../../include/moxSourceCluster/MOSS.hlsl"

#if defined(MOX_MOSS_INCLUDED) && defined(MOX_SHADER_STRUCTURES)

namespace MOSS
{

[[vk::binding(0 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<int32_t> hashBuffer;            // probe index per cell , -1 : empty
[[vk::binding(1 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<Cascade> cascadeBuffer;     // MOX_MOSS_CASCADE_COUNT
[[vk::binding(2 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> indirectBuffer;       // x , y , z
[[vk::binding(3 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<TexelReservoir> atlasBuffer; // build^2 texels per probe
[[vk::binding(4 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<Probe> probeBuffer;
[[vk::binding(5 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<GeneralInfo> generalBuffer;
[[vk::binding(6 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> freeBuffer;
[[vk::binding(7 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<RequestedShape> requestBuffer;
[[vk::binding(8 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> frustumBuffer;
[[vk::binding(9 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> frameBuffer;
[[vk::binding(10 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<ScreenReservoir> screenBuffer;
[[vk::binding(11 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<ScreenReservoir> prevScreenBuffer;

}


// here will be functions required for MOSS 

#endif
