#pragma once
// #include "../../include/moxSourceCluster/RSP.hlsl"

#if defined(MOX_RSP_INCLUDED) && defined(MOX_SHADER_STRUCTURES)

namespace RSP
{

[[vk::binding(    0   ,     MOX_RSP_INCLUDED     )]] ConstantBuffer<RSPGeneralInfo> RSPGeneral;
[[vk::binding(    1   ,     MOX_RSP_INCLUDED     )]] RWStructuredBuffer<Reservoir> reservoirBuffer;
[[vk::binding(    2   ,     MOX_RSP_INCLUDED     )]] RWStructuredBuffer<Reservoir> prevReservoirBuffer;
[[vk::binding(    3   ,     MOX_RSP_INCLUDED     )]] RWStructuredBuffer<Probe> probeBuffer;
[[vk::binding(    4   ,     MOX_RSP_INCLUDED     )]] RWStructuredBuffer<Probe> prevProbeBuffer;   // the probes of the previous frame : the geometry of prevReservoirBuffer
[[vk::binding(    5   ,     MOX_RSP_INCLUDED     )]] RWStructuredBuffer<ReservoirRSP> RSPImage; 
[[vk::binding(    6   ,     MOX_RSP_INCLUDED     )]] RWStructuredBuffer<ReservoirRSP> prevRSPImage;


#if defined(MOX_SCENE_BUFFERS_INCLUDED)

uint2 getProbeIndex(const float3 P)
{
    const float4 clipPos = mul(generalBuffer.viewProj , float4(P , 1.0f));
    float2 uv = (clipPos.xy / clipPos.w) * 0.5 + 0.5f;
    uv.y = 1.0f - uv.y;

    const float2 pixel = uv * float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);   // continuous , the full resolution
    const float2 probeFloat = floor(pixel / float(MOX_RSP_PROBE_SPACING));
    const float2 probeMax = float2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY) - 1.0f;
    return uint2(clamp(probeFloat , 0.0f , probeMax));  
}

uint2 getProbeIndex(const float3 P, out bool valid)
{
    valid = false;
    const float4 clipPos = mul(generalBuffer.viewProj , float4(P , 1.0f));
    if(clipPos.w <= 0.0f) return 0;
    float2 uv = (clipPos.xy / clipPos.w) * 0.5 + 0.5f;
    uv.y = 1.0f - uv.y;
    if(any(uv.xy >1.0f ) || any(uv.xy < 0.0f)) return 0;
    const float2 pixel = uv * float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);   // continuous , the full resolution
    const float2 probeFloat = floor(pixel / float(MOX_RSP_PROBE_SPACING));
    const float2 probeMax = float2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY) - 1.0f;
    valid = true;
    return uint2(clamp(probeFloat , 0.0f , probeMax));  
}

uint2 getProbeIndex(const float3 P , out float2 probeFrac , const bool prev = false)
{
    const float4 clipPos = mul(prev ? generalBuffer.prevViewProj : generalBuffer.viewProj , float4(P , 1.0f));
    float2 uv = (clipPos.xy / clipPos.w) * 0.5 + 0.5f;
    uv.y = 1.0f - uv.y;

    const float2 pixel = uv * float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);   // continuous , the full resolution
    const float2 probeFloat = pixel / float(MOX_RSP_PROBE_SPACING) - 0.5f;
    const float2 probeBase = floor(probeFloat);
    probeFrac = probeFloat - probeBase;
    const float2 probeMax = float2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY) - 1.0f;
    return uint2(clamp(probeBase , 0.0f , probeMax));
}

uint2 getPrevProbeIndex(const float3 P , out bool valid)
{
    const float4 clipPos = mul(generalBuffer.prevViewProj , float4(P , 1.0f));
    valid = clipPos.w > 0.0f;
    if(!valid) return uint2(0 , 0);

    float2 uv = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;
    uv.y = 1.0f - uv.y;
    valid = all(uv >= 0.0f) && all(uv < 1.0f);

    const float2 pixel = uv * float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);
    const float2 probeFloat = floor(pixel / float(MOX_RSP_PROBE_SPACING));   // the tile that contains the point = the nearest probe ( NO - 0.5 : that one is only for the bilinear probeFrac , here it would read the history of the probe at ( -1 , -1 ) )
    const float2 probeMax = float2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY) - 1.0f;
    return uint2(clamp(probeFloat , 0.0f , probeMax));
}

float rcTexelWeight1D(const float distance , const float radius)
{
    const float tent = saturate(1.0f - distance / radius);
    return smoothstep(0.0f , 1.0f , tent);
}


#define MOX_RSP_DIRECTION_POWER 16.0f        // near the player
#define MOX_RSP_DIRECTION_POWER_FAR 4.0f     // at MOX_RSP_FAR_DEPTH and farther
#define MOX_RSP_PROBE_NORMAL_POWER 16.0f
#define MOX_RSP_PLANE_DISTANCE 0.25f   // ( not used any more : the tolerance follows the distance , see probeSurfaceWeights ) the world distance from the plane of the probe where its weight becomes 0

#define MOX_RSP_PLANE_K 0.5f              // the tolerance of the plane = MOX_RSP_PLANE_K * the distance between two probes in the world
#define MOX_RSP_PLANE_MIN 0.05f           // the least tolerance of the plane ( meters )
#define MOX_RSP_NORMAL_SIGMA_NEAR 0.05f   // the softness of the normal weight near the player ( 1 - cos )
#define MOX_RSP_NORMAL_SIGMA_FAR 0.35f    // ... and when the probes are MOX_RSP_PROBE_WORLD_FAR meters apart
#define MOX_RSP_PROBE_WORLD_FAR 1.0f
#define MOX_RSP_NORMAL_FLOOR_FAR 0.5f     // the normal weight can not be lower than this at MOX_RSP_FAR_DEPTH ( 0 at the player )
#define MOX_RSP_FAR_DEPTH 50.0f           // meters

void probeSurfaceWeights(const float3 P , const float3 N , const RSP::Probe probe , out float normalW , out float geometryW)
{
    const float depth = length(P - generalBuffer.playerPosition);
    const float pixelWorld = 2.0f * depth / (max(abs(generalBuffer.projOnly[1][1]) , 1e-4f) * float(generalBuffer.resolutionHeight));
    const float probeWorld = pixelWorld * float(MOX_RSP_PROBE_SPACING);   // the distance between two probes in the world here

    const float planeDistance = abs(dot(P - probe.position , probe.normal));
    const float planeTolerance = max(MOX_RSP_PLANE_MIN , MOX_RSP_PLANE_K * probeWorld);
#if MOX_RSP_PLANE_W_REQUIRED
    geometryW = exp(-2.0f * planeDistance / planeTolerance);
#else
    geometryW = 1.0f;   // the plane of the probe is not compared
#endif

#if MOX_RSP_NORMAL_W_REQUIRED
    const float sigma = lerp(MOX_RSP_NORMAL_SIGMA_NEAR , MOX_RSP_NORMAL_SIGMA_FAR , saturate(probeWorld / MOX_RSP_PROBE_WORLD_FAR));
    const float normalExact = exp(-(1.0f - saturate(dot(probe.normal , N))) / sigma);
    normalW = max(normalExact , MOX_RSP_NORMAL_FLOOR_FAR * saturate(depth / MOX_RSP_FAR_DEPTH));
#else
    normalW = 1.0f;   // the normal is not compared at all
#endif
}

float3 askRSP(const float3 D , const float3 P , const float3 N , out float distance)
{
    distance = 0.0f;
    float2 probeFrac;
    const uint2 probePixel = getProbeIndex(P , probeFrac);
    const uint probeID = probePixel.y * RSP::RSPGeneral.probesPerX + probePixel.x;

    if(probeID >= RSP::RSPGeneral.probesPerX * RSP::RSPGeneral.probesPerY)
    {
        distance = 0.0f;
        return 0.0f;
    }

    const RSP::Probe probe = RSP::probeBuffer[probeID];

    if(!probe.valid) 
    {
        distance = 0.0f;
        return 0.0f;
    }



    float3 result = 0.0f;
    float weightSum = 0.0f;

    float idealSum = 0.0f;

    float hit = 0.0f;
    float miss = 0.0f;
    float hitWeight = 0.0f;
    float missWeight = 0.0f;

    // int : MOX_RSP_SPATIAL_PROBE is uint , with it probeY <= N compares as uint and -1 becomes 4294967295 ( the loop never runs )
    [unroll] for(int32_t probeY = 1 - int(MOX_RSP_SPATIAL_PROBE) ; probeY <= int(MOX_RSP_SPATIAL_PROBE) ; probeY++)
    [unroll] for(int32_t probeX = 1 - int(MOX_RSP_SPATIAL_PROBE) ; probeX <= int(MOX_RSP_SPATIAL_PROBE) ; probeX++)
    {

        int2 probeOffset = int2(probeX , probeY);
        const int2 pProbePixel = int2(probePixel) + probeOffset;
        if(any(pProbePixel < 0) || any(pProbePixel >= int2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY))) continue;
        const uint2 atlasNoBuildPixel = pProbePixel * MOX_RSP_PROBE_BUILD_SIZE;
        // const float2 probeFrac = float2()
        const float2 texelPos = octahedralEncode(D) * float(MOX_RSP_PROBE_BUILD_SIZE) - 0.5f;
        const int2 texelBase = int2(floor(texelPos));
        const float2 texelFrac = texelPos - float2(texelBase);

        const uint pProbeID = pProbePixel.y * RSP::RSPGeneral.probesPerX + pProbePixel.x;

        if(pProbeID >= RSP::RSPGeneral.probesPerX * RSP::RSPGeneral.probesPerY)
        {
            continue;
        }

        const RSP::Probe pProbe = RSP::probeBuffer[pProbeID];

        if(!pProbe.valid) 
        {
            continue;
        }

        // now we want to understand if that probe is even visible to our P , since if no , why should we even use it 
        // this is feature will be added later on , if there will be any light leaks

        float normalW , geometryW;
        probeSurfaceWeights(P , N , pProbe , normalW , geometryW);
        const float directionPower = lerp(MOX_RSP_DIRECTION_POWER , MOX_RSP_DIRECTION_POWER_FAR , saturate(length(P - generalBuffer.playerPosition) / MOX_RSP_FAR_DEPTH));
        const float2 probeDistance = abs(float2(probeX , probeY) - probeFrac);
        const float baseWeight = saturate(1.0f - probeDistance.x / MOX_RSP_SPATIAL_PROBE) * saturate(1.0f - probeDistance.y / MOX_RSP_SPATIAL_PROBE);
        if(baseWeight <= 0.0f) continue;

        [unroll]
        for(int y = 1 - int(MOX_RSP_SPATIAL_DIRECTION) ; y <= int(MOX_RSP_SPATIAL_DIRECTION) ; y++)   // int : with uint the 1 - N wraps
        [unroll]
        for(int x = 1 - int(MOX_RSP_SPATIAL_DIRECTION) ; x <= int(MOX_RSP_SPATIAL_DIRECTION) ; x++)
        {
            const int2 texelOffset = int2(x , y);
            int2 texelSample = texelBase + texelOffset;
            if(any(texelSample < 0) || any(texelSample >= MOX_RSP_PROBE_BUILD_SIZE)) continue;
            const float2 texelDistance = abs(float2(x , y) - texelFrac);
    #if MOX_RSP_TEXEL_W_REQUIRED
            const float distanceW = rcTexelWeight1D(texelDistance.x , float(MOX_RSP_SPATIAL_DIRECTION)) * rcTexelWeight1D(texelDistance.y , float(MOX_RSP_SPATIAL_DIRECTION));
    #else
            const float distanceW = 1.0f;   // all the texels of the kernel are equal
    #endif
            if(distanceW <= 0.0f) continue;

            const float3 texelDir = octahedralDecode((float2(texelSample) + 0.5f) / float(MOX_RSP_PROBE_BUILD_SIZE));
    #if MOX_RSP_DIRECTION_W_REQUIRED
            const float directionWeight = pow(saturate(dot(D , texelDir)) , directionPower);
    #else
            const float directionWeight = 1.0f;   // the direction of the texel is not compared
    #endif
            const uint2 id = atlasNoBuildPixel + uint2(texelSample);

            if(any(id >= uint2(RSP::RSPGeneral.atlasWidth , RSP::RSPGeneral.atlasHeight))) continue;
            RSP::Reservoir r = RSP::reservoirBuffer[id.y * RSP::RSPGeneral.atlasWidth + id.x];
            float3 radiance = r.radiance.xyz;
            if(any(!isfinite(radiance))) radiance = 0.0f;
            const float hdis = r.radiance.w;

            idealSum += distanceW * directionWeight * baseWeight;

            
            const float w = distanceW * directionWeight * geometryW * normalW * baseWeight;
            if(w <= 0.0f) continue;
            weightSum += w;

            if(r.didHit)
            {

                hit += hdis * w;
                hitWeight += w;

            }
            else
            {

                miss += hdis *w;
                missWeight += w;

            }
            result += radiance * w;
        }   
    }
    
    if(weightSum <= 0.0f) return 0.0f;  

    distance = (hitWeight > 0.0f) ? (hit / hitWeight) : (miss / max(missWeight , 1e-6f));
#if MOX_RSP_CONFIDENCE_REQUIRED
    const float confidence = (idealSum > 0.0f) ? saturate(weightSum / idealSum) : 0.0f;
#else
    const float confidence = 1.0f;   // the result is the average of the weights , it is not darkened when the weights are small
#endif
    return (result / weightSum) * confidence;
}

float3 askPrevRSP(const float3 D , const float3 P , const float3 N , out float distance)
{
    distance = 0.0f;
    bool prevValid;
    const uint2 probePixel = getPrevProbeIndex(P , prevValid);
    if(!prevValid) return 0.0f;   // P was not in front of the camera of the previous frame
    const uint2 atlasNoBuildPixel = probePixel * MOX_RSP_PROBE_BUILD_SIZE;
    const float2 texelPos = octahedralEncode(D) * float(MOX_RSP_PROBE_BUILD_SIZE) - 0.5f;
    const int2 texelBase = int2(floor(texelPos));
    const float2 texelFrac = texelPos - float2(texelBase);

    const uint probeID = probePixel.y * RSP::RSPGeneral.probesPerX + probePixel.x;

    if(probeID >= RSP::RSPGeneral.probesPerX * RSP::RSPGeneral.probesPerY)
    {
        distance = 0.0f;
        return 0.0f;
    }

    const RSP::Probe probe = RSP::prevProbeBuffer[probeID];   // the probe of the PREVIOUS frame : the same one that wrote prevReservoirBuffer

    if(!probe.valid)
    {
        distance = 0.0f;
        return 0.0f;
    }

    float normalW , geometryW;
    probeSurfaceWeights(P , N , probe , normalW , geometryW);
    const float directionPower = lerp(MOX_RSP_DIRECTION_POWER , MOX_RSP_DIRECTION_POWER_FAR , saturate(length(P - generalBuffer.playerPosition) / MOX_RSP_FAR_DEPTH));

    float3 result = 0.0f;
    float weightSum = 0.0f;

    float idealSum = 0.0f;

    float hit = 0.0f;
    float miss = 0.0f;
    float hitWeight = 0.0f;
    float missWeight = 0.0f;

    [unroll]
    for(int y = 1 - int(MOX_RSP_SPATIAL_DIRECTION) ; y <= int(MOX_RSP_SPATIAL_DIRECTION) ; y++)   // int : with uint the 1 - N wraps
        [unroll]
        for(int x = 1 - int(MOX_RSP_SPATIAL_DIRECTION) ; x <= int(MOX_RSP_SPATIAL_DIRECTION) ; x++)
        {
            const int2 texelOffset = int2(x , y);
            int2 texelSample = texelBase + texelOffset;
            if(any(texelSample < 0) || any(texelSample >= MOX_RSP_PROBE_BUILD_SIZE)) continue;
            const float2 texelDistance = abs(float2(x , y) - texelFrac);
#if MOX_RSP_TEXEL_W_REQUIRED
            const float distanceW = rcTexelWeight1D(texelDistance.x , float(MOX_RSP_SPATIAL_DIRECTION)) * rcTexelWeight1D(texelDistance.y , float(MOX_RSP_SPATIAL_DIRECTION));
#else
            const float distanceW = 1.0f;   // all the texels of the kernel are equal
#endif
            if(distanceW <= 0.0f) continue;

            const float3 texelDir = octahedralDecode((float2(texelSample) + 0.5f) / float(MOX_RSP_PROBE_BUILD_SIZE));
#if MOX_RSP_DIRECTION_W_REQUIRED
            const float directionWeight = pow(saturate(dot(D , texelDir)) , directionPower);
#else
            const float directionWeight = 1.0f;   // the direction of the texel is not compared
#endif
            const uint2 id = atlasNoBuildPixel + uint2(texelSample);

            if(any(id >= uint2(RSP::RSPGeneral.atlasWidth , RSP::RSPGeneral.atlasHeight))) continue;
            RSP::Reservoir r = RSP::prevReservoirBuffer[id.y * RSP::RSPGeneral.atlasWidth + id.x];
            float3 radiance = r.radiance.xyz;
            if(any(!isfinite(radiance))) radiance = 0.0f;
            const float hdis = r.radiance.w;

            idealSum += distanceW * directionWeight;

            
            const float w = distanceW * directionWeight * geometryW * normalW;
            if(w <= 0.0f) continue;
            weightSum += w;

            if(r.didHit)
            {

                hit += hdis * w;
                hitWeight += w;

            }
            else
            {

                miss += hdis *w;
                missWeight += w;

            }
            result += radiance * w;
        }   
    
    if(weightSum <= 0.0f) return 0.0f;   // nothing fit : distance is already 0

    distance = (hitWeight > 0.0f) ? (hit / hitWeight) : (miss / max(missWeight , 1e-6f));
#if MOX_RSP_CONFIDENCE_REQUIRED
    const float confidence = (idealSum > 0.0f) ? saturate(weightSum / idealSum) : 0.0f;
#else
    const float confidence = 1.0f;   // the result is the average of the weights , it is not darkened when the weights are small
#endif
    return (result / weightSum) * confidence;
}

float3 askPrevRSP(const float3 D , const float3 P , const float3 N , out float distance,  out bool prevValid)
{
    distance = 0.0f;
    const uint2 probePixel = getPrevProbeIndex(P , prevValid);
    if(!prevValid) return 0.0f;   // P was not in front of the camera of the previous frame
    const uint2 atlasNoBuildPixel = probePixel * MOX_RSP_PROBE_BUILD_SIZE;
    const float2 texelPos = octahedralEncode(D) * float(MOX_RSP_PROBE_BUILD_SIZE) - 0.5f;
    const int2 texelBase = int2(floor(texelPos));
    const float2 texelFrac = texelPos - float2(texelBase);

    const uint probeID = probePixel.y * RSP::RSPGeneral.probesPerX + probePixel.x;

    if(probeID >= RSP::RSPGeneral.probesPerX * RSP::RSPGeneral.probesPerY)
    {
        distance = 0.0f;
        return 0.0f;
    }

    const RSP::Probe probe = RSP::prevProbeBuffer[probeID];   // the probe of the PREVIOUS frame : the same one that wrote prevReservoirBuffer

    if(!probe.valid)
    {
        distance = 0.0f;
        return 0.0f;
    }

    float normalW , geometryW;
    probeSurfaceWeights(P , N , probe , normalW , geometryW);
    const float directionPower = lerp(MOX_RSP_DIRECTION_POWER , MOX_RSP_DIRECTION_POWER_FAR , saturate(length(P - generalBuffer.playerPosition) / MOX_RSP_FAR_DEPTH));

    float3 result = 0.0f;
    float weightSum = 0.0f;

    float idealSum = 0.0f;

    float hit = 0.0f;
    float miss = 0.0f;
    float hitWeight = 0.0f;
    float missWeight = 0.0f;

    [unroll]
    for(int y = 1 - int(MOX_RSP_SPATIAL_DIRECTION) ; y <= int(MOX_RSP_SPATIAL_DIRECTION) ; y++)   // int : with uint the 1 - N wraps
        [unroll]
        for(int x = 1 - int(MOX_RSP_SPATIAL_DIRECTION) ; x <= int(MOX_RSP_SPATIAL_DIRECTION) ; x++)
        {
            const int2 texelOffset = int2(x , y);
            int2 texelSample = texelBase + texelOffset;
            if(any(texelSample < 0) || any(texelSample >= MOX_RSP_PROBE_BUILD_SIZE)) continue;
            const float2 texelDistance = abs(float2(x , y) - texelFrac);
#if MOX_RSP_TEXEL_W_REQUIRED
            const float distanceW = rcTexelWeight1D(texelDistance.x , float(MOX_RSP_SPATIAL_DIRECTION)) * rcTexelWeight1D(texelDistance.y , float(MOX_RSP_SPATIAL_DIRECTION));
#else
            const float distanceW = 1.0f;   // all the texels of the kernel are equal
#endif
            if(distanceW <= 0.0f) continue;

            const float3 texelDir = octahedralDecode((float2(texelSample) + 0.5f) / float(MOX_RSP_PROBE_BUILD_SIZE));
#if MOX_RSP_DIRECTION_W_REQUIRED
            const float directionWeight = pow(saturate(dot(D , texelDir)) , directionPower);
#else
            const float directionWeight = 1.0f;   // the direction of the texel is not compared
#endif
            const uint2 id = atlasNoBuildPixel + uint2(texelSample);

            if(any(id >= uint2(RSP::RSPGeneral.atlasWidth , RSP::RSPGeneral.atlasHeight))) continue;
            RSP::Reservoir r = RSP::prevReservoirBuffer[id.y * RSP::RSPGeneral.atlasWidth + id.x];
            float3 radiance = r.radiance.xyz;
            if(any(!isfinite(radiance))) radiance = 0.0f;
            const float hdis = r.radiance.w;

            idealSum += distanceW * directionWeight;

            
            const float w = distanceW * directionWeight * geometryW * normalW;
            if(w <= 0.0f) continue;
            weightSum += w;

            if(r.didHit)
            {

                hit += hdis * w;
                hitWeight += w;

            }
            else
            {

                miss += hdis *w;
                missWeight += w;

            }
            result += radiance * w;
        }   
    
    if(weightSum <= 0.0f) return 0.0f;   // nothing fit : distance is already 0

    distance = (hitWeight > 0.0f) ? (hit / hitWeight) : (miss / max(missWeight , 1e-6f));
#if MOX_RSP_CONFIDENCE_REQUIRED
    const float confidence = (idealSum > 0.0f) ? saturate(weightSum / idealSum) : 0.0f;
#else
    const float confidence = 1.0f;   // the result is the average of the weights , it is not darkened when the weights are small
#endif
    return (result / weightSum) * confidence;
}

#define MOX_RSP_MIN_HISTORY_REQUIRED 30

bool validHistoryAt(const float3 P , const float3 direction)
{   
    bool valid;
    uint2 probePixel = getProbeIndex(P , valid) * uint(MOX_RSP_PROBE_BUILD_SIZE);
    if(!valid) return false;
    const float2 uvTexel = octahedralEncode(direction);
    const int2 texelPixel = int2(uvTexel * float(MOX_RSP_PROBE_BUILD_SIZE) - 0.5f);    
    const int2 atlasPixel = probePixel + texelPixel;
    const uint2 size = uint2(RSP::RSPGeneral.atlasWidth , RSP::RSPGeneral.atlasHeight);
    if(any(atlasPixel >= size)) return false;
    const int atlasID = size.x * atlasPixel.y + atlasPixel.x;
    const Reservoir r = reservoirBuffer[atlasID];
    return MOX_RSP_MIN_HISTORY_REQUIRED <= r.M;
}

// M of the reservoir of the previous frame in this direction , 0 : no probe . in probeRT the current reservoirs are being written right now
uint32_t prevHistoryAt(const float3 P , const float3 direction)
{
    bool valid;
    const uint2 probePixel = getPrevProbeIndex(P , valid) * uint(MOX_RSP_PROBE_BUILD_SIZE);
    if(!valid) return 0u;
    const int2 texelPixel = int2(octahedralEncode(direction) * float(MOX_RSP_PROBE_BUILD_SIZE) - 0.5f);
    const int2 atlasPixel = int2(probePixel) + texelPixel;
    const uint2 size = uint2(RSP::RSPGeneral.atlasWidth , RSP::RSPGeneral.atlasHeight);
    if(any(atlasPixel >= int2(size))) return 0u;
    return prevReservoirBuffer[size.x * atlasPixel.y + atlasPixel.x].M;
}

#endif


}

#endif