#pragma once

#if defined(MOX_SHADER_STRUCTURES) && defined(MOX_SCENE_CLOUDS_INCLUDED) && MOX_SCENE_CLOUDS_INCLUDED >= 0

namespace Clouds
{

[[vk::binding(  0   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] ConstantBuffer<CloudInfo> generalBuffer;
[[vk::image_format("rgba8")]]
[[vk::binding(  1   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] RWTexture2D<float4> weatherImage;
[[vk::binding(  2   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] Texture3D<float4> baseNoiseImage;
[[vk::binding(  3   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] Texture3D<float4> detailedNoiseImage;
[[vk::binding(  4   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] SamplerState noiseSampler;
[[vk::image_format("r16f")]]
[[vk::binding(  5   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] RWTexture2D<float> cloudShadowImage;
[[vk::binding(  6   ,   MOX_SCENE_CLOUDS_INCLUDED   )]] SamplerState cloudSampler;
}

#endif