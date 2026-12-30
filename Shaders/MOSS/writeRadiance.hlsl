#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_RSP_INCLUDED 2
#include "../../include/moxSourceCluster/RSP.hlsl"
#define MOX_MOSS_INCLUDED 3
#include "../../include/moxSourceCluster/MOSS.hlsl"

// one thread per tile of MOX_MOSS_PROBE_DIVISOR pixels , a random pixel of it every frame : all the visible texels of MOSS are written in a few frames .
// the light is taken from the rays of the RSP probe of that pixel , not from the screen : a cache which is fed from its own picture only loses the light
[shader("compute")]
[numthreads(8 , 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width , height;
    positionImage.GetDimensions(width , height);

    uint32_t seed = initSeed(id.xy , generalBuffer.frameIndex);
    const uint2 offset = uint2(float2(rand(seed) , rand(seed)) * float(MOX_MOSS_PROBE_DIVISOR));
    const uint2 pixel = id.xy * MOX_MOSS_PROBE_DIVISOR + min(offset , MOX_MOSS_PROBE_DIVISOR - 1u);
    if(any(pixel >= uint2(width , height))) return;
    if(pixelCheck[pixel] != COLOR_PIXEL) return;

    const float3 P = positionImage[pixel].xyz;
    const float3 N = normalImage[pixel].xyz;

    bool onScreen;
    const uint2 probeCoord = RSP::getProbeIndex(P , onScreen);
    if(!onScreen) return;

    const RSP::Probe probe = RSP::probeBuffer[RSP::RSPGeneral.probesPerX * probeCoord.y + probeCoord.x];
    if(!probe.valid) return;

    // the probe of the tile can lie on another surface : its light is not the light of this point
    const float tolerance = max(0.1f , 0.03f * length(P - generalBuffer.playerPosition));
    if(dot(N , probe.normal) < 0.9f || abs(dot(P - probe.position , probe.normal)) > tolerance) return;

    float3 sum = 0.0f;  
    float weightSum = 0.0f;
    [loop] for(uint32_t y = 0u ; y < uint32_t(MOX_RSP_PROBE_BUILD_SIZE) ; y++)
    [loop] for(uint32_t x = 0u ; x < uint32_t(MOX_RSP_PROBE_BUILD_SIZE) ; x++)
    {
        const float3 direction = octahedralDecode((float2(x , y) + 0.5f) / float(MOX_RSP_PROBE_BUILD_SIZE));
        const float w = saturate(dot(N , direction));   // the cosine : the texel of MOSS holds the light of the hemisphere
        if(w <= 0.0f) continue;

        const uint2 atlasPixel = probeCoord * uint(MOX_RSP_PROBE_BUILD_SIZE) + uint2(x , y);
        const RSP::Reservoir r = RSP::reservoirBuffer[atlasPixel.y * RSP::RSPGeneral.atlasWidth + atlasPixel.x];
        if(r.M == 0u || any(!isfinite(r.radiance.xyz))) continue;

        sum += r.radiance.xyz * w;   // a black one is a sample too
        weightSum += w;
    }
    if(weightSum <= 0.0f) return;

    MOSS::writeGeometry(P , N);
    MOSS::writeRadiance(seed , P , N , sum / weightSum , generalBuffer.frameIndex);
}
