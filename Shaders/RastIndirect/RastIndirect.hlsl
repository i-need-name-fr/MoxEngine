#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_ATMO_SCAT_INCLUDED 2
#include "../../include/moxSourceCluster/AtmoScat.hlsl"
#define MOX_TEXTURE_HUB_INCLUDED 3
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_RSP_INCLUDED 4
#include "../../include/moxSourceCluster/RSP.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_CASCADE_SHADOW_INCLUDED 5
#include "../../include/moxSourceCluster/CascadeShadow.hlsl"

#define MOX_PIXEL_PER_STEP 4.0f
#define MOX_MAX_STEPS 32
#define MOX_MIN_STEPS 4
#define MOX_BIAS 0.01f
#define MOX_NEAR_W 0.05f
#define MOX_THICKNESS 0.1f
#define MOX_THICKNESS_PER_DEPTH 0.05f   // the tolerance of the disocclusion of the history ( hitRadiance )
#define MOX_RAY_THICKNESS_PER_DEPTH 0.005f   // the thickness of a ray : the base one + 0.5 % of the depth
#define MOX_RAY_START_PIXELS 2.0f   // the first pixels of a ray are skipped : the neighbours of the start belong to the same surface
#define MOX_RAY_BIAS_PER_DEPTH 0.002f
#define MOX_RAY_MIN_DIFF_PER_DEPTH 0.002f   // the ray has to be behind the surface by this much

struct RayInfo
{
    float3 Origin;
    float3 Normal;
    float3 Destination;
    float thickness;
    uint2 pixel;
};

struct HitInfo
{
    float2 uv;
    uint2 pixel;
    bool didhit;
    float distance;
};

HitInfo traceRay(const RayInfo data)
{
    HitInfo info = (HitInfo)0;
    info.didhit = false;

    const float2 res = float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);

    // the start is moved along the normal , the farther the surface the more
    const float4 cStart = mul(generalBuffer.viewProj , float4(data.Origin , 1.0f));
    const float3 origin = data.Origin + data.Normal * (MOX_BIAS + MOX_RAY_BIAS_PER_DEPTH * max(cStart.w , 0.0f));
    float3 destination = data.Destination;

    const float4 c0 = mul(generalBuffer.viewProj , float4(origin , 1.0f));
    if(c0.w <= MOX_NEAR_W) return info;

    float4 c1 = mul(generalBuffer.viewProj , float4(destination , 1.0f));
    if(c1.w < MOX_NEAR_W)
    {
        const float t = (c0.w - MOX_NEAR_W) / max(c0.w - c1.w , 1e-6f);
        destination = lerp(origin , destination , t);
        c1 = mul(generalBuffer.viewProj , float4(destination , 1.0f));
    }

    float2 uv0 = (c0.xy / c0.w) * 0.5f + 0.5f;
    float2 uv1 = (c1.xy / c1.w) * 0.5f + 0.5f;
    uv0.y = 1.0f - uv0.y;
    uv1.y = 1.0f - uv1.y;

    const float pixelLen = length((uv1 - uv0) * res);
    if(pixelLen < 1.0f) return info;

    const float sStart = MOX_RAY_START_PIXELS / pixelLen;
    const float sEnd = min(1.0f , sStart + float(MOX_MAX_STEPS) * MOX_PIXEL_PER_STEP / pixelLen);
    if(sStart >= sEnd) return info;
    const int stepCount = clamp(int(ceil(pixelLen * (sEnd - sStart) / MOX_PIXEL_PER_STEP)) , MOX_MIN_STEPS , MOX_MAX_STEPS);

    const float jitter = randNoise();
    const float3 cameraPos = generalBuffer.playerPosition;
    float prevRayDistance = length(origin - cameraPos);

    const float invW0 = 1.0f / c0.w;
    const float invW1 = 1.0f / c1.w;

    [loop] for(int i = 0 ; i < stepCount ; i++)
    {
        const float s = sStart + (float(i) + jitter) / float(stepCount) * (sEnd - sStart);
        const float2 uv = lerp(uv0 , uv1 , s);
        const float rayDepth = 1.0f / lerp(invW0 , invW1 , s);
        const float dw = c1.w - c0.w;
        const float t = (abs(dw) > 1e-5f) ? saturate((rayDepth - c0.w) / dw) : s;
        const float3 samplePos = lerp(origin , destination , t);
        const float rayDistance = length(samplePos - cameraPos);
        const float stepDepth = max(rayDistance - prevRayDistance , 0.0f);
        prevRayDistance = rayDistance;

        const int2 signedPixel = int2(floor(uv * res));
        if(any(signedPixel < 0) || any(signedPixel >= int2(res))) return info;   // left the screen : a miss

        const uint2 pixel = uint2(signedPixel);
        if(pixelCheck[pixel] != COLOR_PIXEL) continue;   // the sky has no surface

        const float sceneDistance = length(positionImage[pixel].xyz - cameraPos);
        const float diff = rayDistance - sceneDistance;
        const float thickness = data.thickness + MOX_RAY_THICKNESS_PER_DEPTH * sceneDistance + stepDepth;

        if(diff > MOX_RAY_MIN_DIFF_PER_DEPTH * sceneDistance && diff < thickness)
        {
            info.didhit = true;
            info.pixel = pixel;
            info.uv = uv;
            info.distance = length(samplePos - data.Origin);
            return info;
        }
    }

    return info;
}

bool isSkyVisible(const float3 P , const float bias) 
{

    // sky visible cascade
    const CSM::CascadeInfo cas = cascadeInfos[3];

    const float4 clipPos = mul(cas.model , float4(P , 1.0f));
    if(clipPos.w <= 0.0f) return true;

    const float depth = clipPos.z;
    const float2 uv = (clipPos.xy / clipPos.w ) * 0.5f + 0.5f;
    if(any(uv > 1.0f) || any(uv < 0.0f)) return true;

    const float rayDepth = cascadePool.SampleLevel(txSampler , float3(uv , 3.0f) , 0 ).x;

    return depth - bias < rayDepth; // if the current depth is lower than it is in the cascade view image , then we can see the sky , otherwise no 
}


float3 hitRadiance(const uint2 hitPixel)
{
    const uint2 size = directSize();
    const float2 uv = (float2(hitPixel) + 0.5f) / float2(size);
    const float2 prevUV = uv + motionVector[hitPixel];

    if(all(prevUV >= 0.0f) && all(prevUV < 1.0f))
    {
        const uint2 prevPixel = min(uint2(prevUV * float2(size)) , size - 1u);
        const float hitDepth = depthImage[hitPixel].x;
        if(abs(prevDepthImage[prevPixel] - hitDepth) < MOX_THICKNESS_PER_DEPTH * hitDepth + MOX_THICKNESS)
        {
            return prevDiffuseImage[prevPixel].xyz * albedoImage[hitPixel].xyz;
        }
    }

    return prevDiffuseImage[hitPixel].xyz * albedoImage[hitPixel].xyz;
}


GeneralObjectInfo infoFromGBuffer(uint2 pixel){
    GeneralObjectInfo info;
    info.P = positionImage[pixel].xyz;
    info.LUT_index = uint(max(positionImage[pixel].a , 1.0f)) - 1u;
    info.N = normalImage[pixel].xyz;
    info.V = normalize(generalBuffer.playerPosition - info.P);
    info.albedo = albedoImage[pixel].xyz;
    info.roughness = roughnessImage[pixel];
    info.metallic = metallicImage[pixel];
    return info;
}

float3 sampleHemisphere(const float2 Xi)
{
    const float r = Xi.y;
    const float phi = 2.0f * PI * Xi.x;
    const float R = sqrt(r);
    return float3(cos(phi) * R , sin(phi) * R , sqrt(1.0f - r));
}

void sampleDiffuseDirection(const float2 Xi , const float3 N , out float3 L , out float pdf)
{
    float3 T , B;
    buildONB(N , T , B);
    const float3 local = sampleHemisphere(Xi);
    L = normalize(local.x * T + local.y * B + local.z * N);
    pdf = max(dot(N , L) , 0.0f) / PI;
}

float3 stretchView(const float3 V , const float a)
{
    return normalize(float3(a * V.x , V.y * a , V.z));
}

float3 sampleVNDF(float2 Xi , float3 V , float roughness)
{
    const float alpha = roughness * roughness;
    const float3 Vh = stretchView(V , alpha);

    const float3 T1 = (Vh.z < 0.9999f) ? normalize(cross(float3(0.0f , 0.0f , 1.0f) , Vh)) : float3(1.0f , 0.0f , 0.0f);
    const float3 T2 = cross(Vh , T1);

    const float r = Xi.x;
    const float R = sqrt(r);
    const float phi = 2.0f * PI * Xi.y;
    const float t1 = cos(phi) * R;
    float t2 = sin(phi) * R;
    const float s = 0.5 * (1 + Vh.z);
    t2 = (1.0f - s) * sqrt(1.0f - t1 * t1) + s * t2;
    const float z = sqrt(max(0.0f , 1.0f - t1 * t1 - t2 * t2));
    const float3 Nh = t1 * T1 + t2 * T2 + z * Vh;
    return normalize(float3(alpha * Nh.x , alpha * Nh.y , max(0.0f , Nh.z)));
}

float D_GGX_exact(float NdotH , float roughness)
{
    const float a = roughness * roughness;
    const float a2 = a * a;
    const float denum = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    return a2 / max(denum * denum * PI , 1e-20f);
}

float G1_smithGGX(float NdotV , float alpha)
{
    const float a2 = alpha * alpha;
    return 2.0f * NdotV / (NdotV + sqrt(a2 + (1.0f - a2) * NdotV * NdotV));
}

float pdfVNDF(float3 N , float3 V , float3 L , float roughness)
{
    const float NdotV = dot(N , V);
    const float NdotL = dot(N , L);
    if(NdotV <= 0.0f || NdotL <= 0.0f) return 0.0f;

    const float3 H = normalize(V + L);
    const float NdotH = dot(N , H);
    const float alpha = roughness * roughness;
    const float safeNdotV = max(NdotV , 1e-4f);
    return G1_smithGGX(safeNdotV , alpha) * D_GGX_exact(NdotH , roughness) / (4.0f * safeNdotV);
}

void sampleSpecularDirection(const float2 Xi , const float3 N , const float3 V , const float roughness , out float3 L , out float pdf)
{
    float3 T , B;
    buildONB(N , T , B);
    const float3 Vlocal = float3(dot(V , T) , dot(V , B) , dot(V , N));

    L = N;
    pdf = 0.0f;
    // a view from behind the surface ( an interpolated normal ) : no valid sample
    if(Vlocal.z <= 0.0f) return;

    const float3 Hlocal = sampleVNDF(Xi , Vlocal , roughness);
    const float3 Llocal = normalize(reflect(-Vlocal , Hlocal));
    L = normalize(Llocal.x * T + Llocal.y * B + Llocal.z * N);
    pdf = pdfVNDF(float3(0.0f , 0.0f , 1.0f) , Vlocal , Llocal , roughness);
}

float calcMultiScatterFactor(float3 F0 , float roughness){
    // average of the three channels, not their sum
    const float F0_avr = (F0.x + F0.y + F0.z) / 3.0f;
    const float Ess = MultiScatterRoughness.SampleLevel(txSampler , roughness, 0).x;
    return 1.0f + F0_avr * (1.0f / max(Ess , 0.001f) - 1.0f);
}


float3 evalBRDF(const float3 N , const float3 V , const float3 L , const float roughness, const float3 F0){
    const float NdotV = dot(N , V);
    const float NdotL = dot(N , L);
    if(NdotV <= 0.0f || NdotL <= 0.0f) return 0.0f;

    const float3 H = normalize(V + L);
    const float NdotH = dot(N , H);
    const float VdotH = dot(V , H);
    const float alpha = roughness * roughness;
    // D without the cap of D_GGX ( the cap cut the highlight for roughness < 0.27 ) , G of both directions ( the shadowing of L is a part of it )
    const float D = D_GGX_exact(NdotH , roughness);
    const float G = G1_smithGGX(NdotV , alpha) * G1_smithGGX(NdotL , alpha);
    const float3 F = F_fresnel(F0 , VdotH);
    // f * cos : the NdotL of the cosine cancels the NdotL of the denominator
    return D * G * F / max(4.0f *  NdotV , 1e-20);
}

float3 evalDiffuse(const float3 albedo , const float3 N , const float3 L  ,const float metallic){
    const float3 color = albedo / PI * (1.0f - metallic);
    const float NdotL = saturate(dot(N , L));
    return color * NdotL;
}

float3 evalDiffuse(const float3 albedo , const float3 N ,const float metallic){
    const float3 color = albedo / PI * (1.0f - metallic);
    return color;
}

float3 evalFcos(const GeneralObjectInfo info , const bool specularMode , const float3 L){
    if(specularMode){
        const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f) , info.albedo , info.metallic);
        return evalBRDF(info.N , info.V , L , info.roughness , F0) * calcMultiScatterFactor(F0 , info.roughness);
    }
    return evalDiffuse(info.albedo , info.N , L , info.metallic);
}

bool isSpecularMode(const float roughness , const float metallic){ return (metallic >= 0.7f && roughness < 0.4f); }

float3 sampleIBL(const float3 N)
{
    return IBL.SampleLevel(txSampler , N , 0).xyz * sunBuffer.intensity;
}


[shader("compute")]
[numthreads(8,  8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint2 size = indirectSize();
    if(any(id.xy >= size)) return;

    const uint2 pixel = indirectToDirectPixel(id.xy , float2(0.0f , 0.0f));

    if(pixelCheck[pixel] != COLOR_PIXEL)
    {
        indirectImage[id.xy] = 0.0f;
        indirectDistance[id.xy] = 0.0f;
        return;
    }

    initNoise(pixel , generalBuffer.frameIndex);

    GeneralObjectInfo info = infoFromGBuffer(pixel);

    float3 L;
    float pdf;
    const float maxDistance = 20.0f;   // pdf is not needed : the cosine sampling cancels it

    sampleDiffuseDirection(float2(randNoise() , randNoise()) , info.N , L , pdf );

    RayInfo ray;

    ray.Destination = maxDistance * L + info.P;
    ray.Normal = info.N;
    ray.Origin = info.P;
    ray.pixel = pixel;
    ray.thickness = MOX_THICKNESS;

    const HitInfo hit = traceRay(ray);

    float3 radiance;
    float dis;

    if(hit.didhit)
    {
        radiance = hitRadiance(hit.pixel);
        dis = hit.distance;
    }
    else if(features.RSP)
    {
        radiance = RSP::askRSP(L , info.P , info.N , dis);
    }
    else
    {
        radiance = sampleIBL(L) * (1.0f - info.metallic) * 0.1f; 
        dis = 10000.0f;
    }

    const float3 result = radiance * (1.0f - info.metallic);

    indirectImage[id.xy] = float4(result , 1.0f);
    indirectDistance[id.xy] = min(max(dis , 1.0f) , 10000.0f);
}
