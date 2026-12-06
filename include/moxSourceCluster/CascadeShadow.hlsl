#pragma once
// #include "../../include/moxSourceCluster/CascadeShadow.hlsl"
#if defined(MOX_SHADER_STRUCTURES) && defined(MOX_CASCADE_SHADOW_INCLUDED) && MOX_CASCADE_SHADOW_INCLUDED >= 0 

[[vk::binding(    0    ,        MOX_CASCADE_SHADOW_INCLUDED     )]] Texture2DArray cascadePool;
[[vk::binding(    1    ,        MOX_CASCADE_SHADOW_INCLUDED     )]] RWStructuredBuffer<CSM::CascadeInfo> cascadeInfos;

#endif