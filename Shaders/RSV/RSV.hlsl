#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_VOL_SOURCE_INCLUDED 0
#include "../../include/moxSourceCluster/VolSource.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_LIGHT_HUB_INCLUDED 2
#include "../../include/moxSourceCluster/LightHub.hlsl"
#define MOX_TEXTURE_HUB_INCLUDED 3
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 4
#include "../../include/moxObject/VertexHeap.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 5
#include "../../include/moxSourceCluster/SceneImages.hlsl"

float phaseHG(const float cosTheta , const float g){
    float k = 1.0f + g * g - 2.0f * g * cosTheta;
    return (1.0f - g * g ) / (4.0f * PI * k * sqrt(k));
}

float calculateLightWindow(lg::LightSource light , float lightDistance)
{
    const float ratio = saturate(lightDistance / max(light.radius , 1e-4f));
    float window = saturate(1.0f - ratio * ratio * ratio * ratio);
    return window * window;
}

// the physical falloff times a window that reaches exactly 0 at lightRadius ( see lightAttenuation of RayGen )
float lightAttenuation(lg::LightSource light , float lightDistance)
{
    const float falloff = 1.0f / (1.0f + light.Linear * lightDistance + light.Quadratic * lightDistance * lightDistance);
    return falloff * calculateLightWindow(light , lightDistance);
}

// 1 : the way is free , 0 : something stands in it ( a transparent texel does not )
float calculateShadows(float3 position , float3 direction , float maxDistance)
{
    RayDesc ray;
    ray.Origin = position;
    ray.Direction = direction;
    ray.TMax = maxDistance;
    ray.TMin = 0.001f;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(TLAS , RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH , 0x01 , ray);
    while(query.Proceed())
    {
        if(query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if(checkTransHit(query.CandidateTriangleBarycentrics() , query.CandidatePrimitiveIndex() , query.CandidateInstanceID()))
            {
                query.CommitNonOpaqueTriangleHit();
            }
        }
    }

    return (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0f : 1.0f;
}

float3 sampleCone(const float3 axis , const float cosAlpha , inout uint seed)
{
    const float phi = 2.0f * PI * rand(seed);
    const float rand2 = rand(seed);

    const float cosTheta = lerp(cosAlpha , 1.0f , rand2);
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(axis , tangent , bitangent);
    return localDir.x * tangent + localDir.y * bitangent + localDir.z * axis;
}


#define MOX_RSV_SPATIAL_RADIUS 16.0f   // in pixels , the fog is smooth
#define MOX_RSV_SPATIAL_QUALITY 0.5f   // a neighbour is softer than the own history
#define MOX_RSV_DEPTH_TOLERANCE 0.1f   // the relative difference of the surface distance that is still the same fog

// valid : 1 = geometry , 0 = skybox . the history and the neighbours are taken only from the same category
bool isValidRSV(const ReservoirRSV r , const uint valid , const float distance)
{
    return r.valid == valid && r.M > 0u && all(isfinite(r.radiance))
           && abs(r.D - distance) <= max(0.1f , MOX_RSV_DEPTH_TOLERANCE * distance);
}

bool reprojectRSV(const float3 P , const uint2 size , out uint2 prevPixel)
{
    prevPixel = uint2(0u , 0u);
    const float4 prevClip = mul(generalBuffer.prevViewProj , float4(P , 1.0f));
    if(prevClip.w <= 0.0f) return false;

    const float2 prevNdc = prevClip.xy / prevClip.w;
    const float2 prevUV = float2(prevNdc.x * 0.5f + 0.5f , 0.5f - prevNdc.y * 0.5f);
    if(any(prevUV < 0.0f) || any(prevUV >= 1.0f)) return false;

    prevPixel = uint2(prevUV * float2(size));
    return true;
}

ReservoirRSV temporalRSV(inout uint seed , ReservoirRSV current , const uint2 prevPixel , const uint2 size , const float distance)
{
    ReservoirRSV history = prevRSVBuffer[bufferIndex(prevPixel , size.x , size.y)];
    if(!isValidRSV(history , current.valid , distance)) return current;

    history.update(current , 1.0f , rand(seed));
    return history;
}

void spatialRSV(inout uint seed , inout ReservoirRSV r , const uint2 center , const uint2 size , const float distance)
{
    const uint M = r.M;   // the neighbours share the color , but they are not new samples of this pixel

    [unroll] for(uint i = 0 ; i < MOX_RSV_SPATIAL ; i++)
    {
        const uint sampleID = uint(rand(seed) * 100.0f);
        float2 offset = PoissonDisk[sampleID] * MOX_RSV_SPATIAL_RADIUS;
        const float angle = rand(seed) * 2.0f * PI;
        const float2 rot = float2(cos(angle) , sin(angle));
        offset = float2(offset.x * rot.x - offset.y * rot.y , offset.x * rot.y + offset.y * rot.x);

        const int2 delta = int2(round(offset));
        if(all(delta == 0)) continue;   // the pixel itself is the temporal candidate
        const int2 pixel = delta + int2(center);
        if(any(pixel >= int2(size)) || any(pixel < 0)) continue;

        ReservoirRSV neighbour = prevRSVBuffer[bufferIndex(uint2(pixel) , size.x , size.y)];
        if(!isValidRSV(neighbour , r.valid , distance)) continue;
        neighbour.M = min(neighbour.M , MOX_RESTIR_SPATIAL_M_CAP);

        r.update(neighbour , MOX_RSV_SPATIAL_QUALITY , rand(seed));
    }

    r.M = M;
}

float3 computePixelRayDirection(const uint2 pixel , const uint2 size)
{
    float2 ndc = (float2(pixel) + 0.5f) / float2(size) * 2.0f - 1.0f;
    ndc.y = -ndc.y;

    float4 farPoint = mul(generalBuffer.invViewProj , float4(ndc , 1.0f , 1.0f));
    farPoint /= farPoint.w;

    return normalize(farPoint.xyz - generalBuffer.playerPosition);
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = uint2(generalBuffer.resolutionWidth ,generalBuffer.resolutionHeight);
    if(any(id.xy >= size)) return;

    uint32_t bufID = bufferIndex(id.xy , size.x , size.y);

    const bool isSky = pixelCheck[id.xy] == SKYBOX_PIXEL;
    if(!isSky && pixelCheck[id.xy] != COLOR_PIXEL)
    {
        ReservoirRSV a = (ReservoirRSV)0;   // M = 0 : nothing here
        RSVBuffer[bufID] = a;
        return;
    }

    uint32_t seed = initSeed(id.xy , generalBuffer.frameIndex);
    const float distance = isSky ? FOG_FAR : length(generalBuffer.playerPosition - positionImage[id.xy].xyz);
    const float D = lerp(0.01f , distance , rand(seed));
    const float3 L = isSky ? computePixelRayDirection(id.xy , size) : normalize(positionImage[id.xy].xyz - generalBuffer.playerPosition);
    const float3 direction = coneSamplingVector(seed , L , distance , 0.5f); // might change 0.5f radius later , based on my preferences

    const float3 pos = generalBuffer.playerPosition + direction * D;
    const float density = fogDensityAt(pos);
    const float sigmaT = density;
    const float3 sigmaS = density * fogBuffer.albedo;
    const float g = fogBuffer.g;

    float3 V = normalize(pos - generalBuffer.playerPosition);
    float3 L_sun = -sunBuffer.direction;
    float vis = 1.0f;
    {
        RayDesc ray;
        ray.TMax = 200.0f;
        ray.TMin = 0.1f;
        ray.Origin = pos;
        ray.Direction = -normalize(sunBuffer.direction);

        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq;
        rq.TraceRayInline(TLAS , RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH , 0x01 ,ray);
        while(rq.Proceed())
        {
            const uint instanceID = rq.CandidateInstanceID();
            const float2 bar = rq.CandidateTriangleBarycentrics();
            const uint prim = rq.CandidatePrimitiveIndex();
            if(!checkTransHit(bar , prim , instanceID)) continue;
            rq.CommitNonOpaqueTriangleHit();
        }

        if(rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            vis = 0.0f;
        }
    }
    float3 Lin = sunBuffer.diffuse  * phaseHG(dot(L_sun , V) , g) * vis * fogBuffer.dustIntensity;

    uint lightCount;
    uint lightIndices[lg::MAX_LIGHT_PER_CELL];

    findLightIndices(pos , lightIndices , lightCount);
    
    if(lightCount > 0)
    {
        [loop]
        for(uint i = 0 ; i < lightCount ; i++)
        {
            const lg::LightSource light = lightBuffer[lightIndices[i]];
            float3 L = light.position - pos;
            const float d = length(L);
            L = normalize(L);

            const float shadow = calculateShadows(pos , L , d - 0.001f);
            const float att = lightAttenuation(light , d);
            const float3 diff = light.diffuse * shadow * att;
            Lin += diff *  phaseHG(dot(L , V) , g);
        }
    }
    float3 scattered = Lin * fogBuffer.dustIntensity;
    const float SKY_VISIBLE_RANGE = 100.0f;
    const float SKY_VISIBLE_MIN = 0.1f;
    const float3 skyDirection = sampleCone(float3(0.0f , 1.0f , 0.0f) , 0.0f , seed);
    const float skyVisible = lerp(SKY_VISIBLE_MIN , 1.0f , calculateShadows(pos , skyDirection , SKY_VISIBLE_RANGE));
    scattered = Lin + fogBuffer.color * skyVisible;
    const float3 radiance = scattered * sigmaS;
    
    const float sampleT = exp(-ComputeHeightFog(generalBuffer.playerPosition , direction , D));
    const float surfaceT = exp(-ComputeHeightFog(generalBuffer.playerPosition , L , distance));
    float3 fog = radiance * (distance * sampleT);
    if(!all(isfinite(fog))) fog = float3(0.0f , 0.0f , 0.0f);

    ReservoirRSV a = (ReservoirRSV)0;
    a.M = 1;
    a.valid = isSky ? 0u : 1u;
    a.D = distance;   // the distance to the SURFACE ( the history test ) , not the sample point
    a.storeDir(direction);
    a.radiance = float4(fog , surfaceT);

    uint2 prevPixel;
    const bool reprojected = reprojectRSV(generalBuffer.playerPosition + L * distance , size , prevPixel);

    ReservoirRSV r = a;

    if(reprojected) r = temporalRSV(seed , a , prevPixel , size , distance);
    if(r.M < 8u) spatialRSV(seed , r , reprojected ? prevPixel : id.xy , size , distance);

    r.radiance.w = surfaceT;
    r.D = distance;

    RSVBuffer[bufID] = r;
}