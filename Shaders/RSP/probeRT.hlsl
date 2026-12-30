#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_ATMO_SCAT_INCLUDED 2
#include "../../include/moxSourceCluster/AtmoScat.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 3
#include "../../include/moxObject/VertexHeap.hlsl"
#define MOX_TEXTURE_HUB_INCLUDED 4
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_LIGHT_HUB_INCLUDED 5
#include "../../include/moxSourceCluster/LightHub.hlsl"
#define MOX_RESTIR_INCLUDED 6
#include "../../include/moxSourceCluster/SceneResTIR.hlsl"
#define MOX_RSP_INCLUDED 7
#include "../../include/moxSourceCluster/RSP.hlsl"
#define MOX_NRC_INCLUDED 8
#include "../../include/AI/CoopVec.hlsl"
#include "../../include/AI/NRC/NRC.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_LICHEN_INCLUDED 9
#include "../../include/moxSourceCluster/Lichen.hlsl"
#define MOX_MOSS_INCLUDED 10
#include "../../include/moxSourceCluster/MOSS.hlsl"


struct [raypayload] HitRayPayLoad{
    bool   didHit ;
    float3 worldPos ;
    float3 normal ;
    float3 albedo ;
    float  roughness : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    float  metallic ;
    uint   LUT_index ;
    bool   sameLUT ;
};

float calculateLightWindow(lg::LightSource light , float lightDistance)
{
    const float ratio = saturate(lightDistance / max(light.radius , 1e-4f));
    float window = saturate(1.0f - ratio * ratio * ratio * ratio);
    return window * window;
}

float lightAttenuation(lg::LightSource light , float lightDistance)
{
    const float falloff = 1.0f / (1.0f + light.Linear * lightDistance + light.Quadratic * lightDistance * lightDistance);
    return falloff * calculateLightWindow(light , lightDistance);
}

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

float calculateSunShadow(float3 position , float3 direction , float maxDistance , float fadeDistance , out float rawShadow)
{
    RayDesc ray;
    ray.Origin = position;
    ray.Direction = direction;
    ray.TMax = maxDistance;
    ray.TMin = 0.001f;

    if(fadeDistance <= 0.0f)
    {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> firstQuery;
        firstQuery.TraceRayInline(TLAS , RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH , 0xFF , ray);
        while(firstQuery.Proceed())
        {
            if(firstQuery.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                if(checkTransHit(firstQuery.CandidateTriangleBarycentrics() , firstQuery.CandidatePrimitiveIndex() , firstQuery.CandidateInstanceID()))
                {
                    firstQuery.CommitNonOpaqueTriangleHit();
                }
            }
        }
        rawShadow = (firstQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0f : 1.0f;
        return rawShadow;
    }

    // the nearest blocker : its distance is what the fade needs
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(TLAS , RAY_FLAG_NONE , 0x01 , ray);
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

    if(query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        rawShadow = 1.0f;
        return 1.0f;
    }

    rawShadow = 0.0f;
    return smoothstep(0.0f , fadeDistance , query.CommittedRayT());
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

float3 randomInSunRadius(inout uint seed , SunSource light , const float3 L)
{
    const float u = rand(seed) , v = rand(seed);
    const float z = 1.0f - 2 * u;
    const float phi = 2.0f * PI * v;
    const float r = sqrt(saturate(1.0f - z * z));
    const float x = cos(phi) * r;
    const float y = sin(phi) * r;
    float3 offset = light.sourceRadius * float3(x , y , z);
    if(dot(offset , L) > 0.0f) offset = -offset;
    return normalize(normalize(L) + offset);
}

// how much of the sky above the point is open ( 1 : all of it , 0 : closed )
float skyVisibilityAt(const float3 P , const float3 N , inout uint seed)
{
    const uint sampleCount = features.skyboxSampleCount;
    if(sampleCount == 0u) return 1.0f;

    float escaped = 0.0f;
    [loop]
    for(uint i = 0 ; i < sampleCount ; i++)
    {
        const float3 direction = sampleCone(float3(0.0f , 1.0f , 0.0f) , 0.5f , seed);
        if(calculateShadows(offsetRay(P , N , generalBuffer.playerPosition) , direction , 100.0f) == 1.0f) escaped += 1.0f;
    }
    return escaped / float(sampleCount);
}

float skyVisibilityAt(const float3 P , const float3 N , inout uint seed , out float3 dir)
{
    dir = float3(0.0f , 1.0f , 0.0f);   // nothing escaped : a defined direction , not a garbage ( it is multiplied by skyVisibility = 0 , NaN * 0 is NaN )
    const uint sampleCount = features.skyboxSampleCount;
    // no rays : nothing says that the point is covered
    if(sampleCount == 0u) return 1.0f;

    float escaped = 0.0f;
    [loop]
    for(uint i = 0 ; i < sampleCount ; i++){
        const float3 direction = sampleCone(float3(0.0f , 1.0f , 0.0f), 0.5f , seed );
        const float shadow = calculateShadows(offsetRay(P , N , generalBuffer.playerPosition) , direction , 100.0f);
        if(shadow == 1.0f) 
        {
            escaped += 1.0f;
            dir = direction;
        }
    }
    return escaped / float(sampleCount);
}

float3 sampleIBL(const float3 N)
{
    return IBL.SampleLevel(txSampler , N , 0).xyz * sunBuffer.intensity;
}

// the sky that a ray sees when it leaves the scene
float3 sampleSky(const float3 direction)
{
    return skybox.SampleLevel(txSampler , direction , 2.0f).xyz * sunBuffer.intensity;
}

// the diffuse lobe WITHOUT the albedo : kD / PI ( kD = ( 1 - F ) * ( 1 - metallic ) ) . the albedo is multiplied once , when the labels are built from the end of the path
float3 diffuseWithoutAlbedo(const GeneralObjectInfo info , const float3 L)
{
    const float3 H = normalize(info.V + L);
    const float VdotH = max(dot(info.V , H) , 0.0001f);
    const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f) , info.albedo , info.metallic);
    const float3 F = F_fresnel(F0 , VdotH);
    return (1.0f - F) * (1.0f - info.metallic) / PI;
}

#include "../../include/moxSourceCluster/LichenGeometry.hlsl"

// L and NdotL : the jittered sun ray of the caller
void sunAndSkyAt(const float3 P , const float3 N , const float3 L , const float NdotL , inout uint seed ,
                 out float skyVisibility , out float sunShadow , out float sunAffect)
{
    const float readChance = 1.0f - MOX_LICHEN_GEOMETRY_TRACE_CHANCE;

    float3 skyDir;
    skyVisibility = lichenSkyVisibility(P , N , seed , features.useLichen != 0 , readChance , skyDir);

    sunShadow = 0.0f;
    sunAffect = 0.0f;
    if(sunBuffer.intensity <= 0.0f || NdotL <= 0.0f) return;   // no ray : nothing to save

    float rawShadow;
    sunShadow = lichenSunShadow(P , N , offsetRay(P , N , generalBuffer.playerPosition) , L , 1000.0f , 200.0f , seed , features.useLichen != 0 , readChance , rawShadow);
    sunAffect = (rawShadow == 1.0f || skyVisibility > 0.0f) ? 1.0f : 0.0f;
}

float3 computeDirectAt(const GeneralObjectInfo data , inout uint seed)
{
    uint lightCount , lightIndices[lg::MAX_LIGHT_PER_CELL];
    findLightIndices(data.P , lightIndices , lightCount);

    float3 result = 0.0f;
    if(lightCount)
    {
        const uint id = (uint)(rand(seed) * lightCount);
        lg::LightSource light = lightBuffer[lightIndices[id]];
        if(light.type == MOX_AREA_LIGHT_TYPE_DISK)
        {
            float3 U , V;
            diskBasis(light.direction , U , V);
            const float A = PI * light.sourceRadius * light.sourceRadius;
            const float pdf_A = 1.0f / max(A , 1e-3f);

            const float x1 = rand(seed);
            const float x2 = rand(seed);
            const float r = sqrt(x1) * light.sourceRadius;
            const float phi = 2.0f * PI * x2;
            const float3 lightPos = light.position + r * cos(phi) * U + r * sin(phi) * V;
            float3 L = lightPos - data.P;
            const float d = length(L);
            L = normalize(L);

            const float NdotL = saturate(dot(data.N , L));
            const float DdotL = saturate(dot(-L , light.direction));
            const float shadow = (NdotL * DdotL > 0.0f) ? calculateShadows(offsetRay(data.P , data.N , generalBuffer.playerPosition) , L , d - 1e-3f) : 0.0f;
            const float window = calculateLightWindow(light , d);

            result = diffuseWithoutAlbedo(data , L) * light.diffuse * shadow * window * NdotL * DdotL * lightCount / max(pdf_A * d * d , 0.0001f);
        }
        else
        {
            float3 realL = light.position - data.P;
            const float dist = length(realL);
            realL = normalize(realL);

            const float NdotL = saturate(dot(data.N , realL));
            const float shadow = (NdotL > 0.0f) ? calculateShadows(offsetRay(data.P , data.N , generalBuffer.playerPosition) , realL , dist) : 0.0f;
            const float window = lightAttenuation(light , dist);

            result = NdotL * light.diffuse * diffuseWithoutAlbedo(data , realL) * shadow * window * lightCount;
        }
    }

    

    const float3 sunL = randomInSunRadius(seed , sunBuffer , -sunBuffer.direction);
    const float sunNdotL = saturate(dot(data.N , sunL));
    float skyVisibility , sunShadow , sunAffect;
    sunAndSkyAt(data.P , data.N , sunL , sunNdotL , seed , skyVisibility , sunShadow , sunAffect);

    [branch] if(sunBuffer.intensity > 0.0f)
    {
        result += diffuseWithoutAlbedo(data , sunL) * sunNdotL * sunBuffer.diffuse * sunShadow * sunAffect;
    }

    if(skyVisibility > 0.0f)
    {
        const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f) , data.albedo , data.metallic);
        const float3 F = F_fresnel(F0 , max(dot(data.N , data.V) , 0.0001f));
        result += sampleIBL(data.N) * (1.0f - F) * (1.0f - data.metallic) * skyVisibility;
    }

    return result;
}

struct HitSurface
{
    float3 position;
    float3 normal;
    float3 tangent;
    float3 bitangent;
    float2 uv;
};

HitSurface interpolateHit(const uint meshID , const uint primitive , const float2 barycentrics)
{
    const MeshData mesh = meshBuffer[meshID];
    const uint base = mesh.firstIndex + primitive * 3u;

    const uint i0 = mesh.firstVertex + indices[base + 0u];
    const uint i1 = mesh.firstVertex + indices[base + 1u];
    const uint i2 = mesh.firstVertex + indices[base + 2u];

    const float w0 = 1.0f - barycentrics.x - barycentrics.y;
    const float w1 = barycentrics.x;
    const float w2 = barycentrics.y;

    HitSurface surface;
    surface.position  = vertices[i0].position  * w0 + vertices[i1].position  * w1 + vertices[i2].position  * w2;
    surface.normal    = vertices[i0].normal    * w0 + vertices[i1].normal    * w1 + vertices[i2].normal    * w2;
    surface.tangent   = vertices[i0].tangent   * w0 + vertices[i1].tangent   * w1 + vertices[i2].tangent   * w2;
    surface.bitangent = vertices[i0].bitangent * w0 + vertices[i1].bitangent * w1 + vertices[i2].bitangent * w2;
    surface.uv        = vertices[i0].UV        * w0 + vertices[i1].UV        * w1 + vertices[i2].UV        * w2;
    return surface;
}

float2 calculateParallaxAtHit(const float2 currentUV , const float3 V , const int depthID)
{
    if(depthID == NON_VALID_SLOT) return currentUV;
    const uint physicalIndex = txVirtualBuffer[depthID];
    const float depth = textureHub[physicalIndex].SampleLevel(txSampler , currentUV , 0).x;
    const float height = 1.0f - depth;
    const float height_scale = 0.001f;
    const float2 p = (V.xy) / V.z * height * height_scale;
    return currentUV - float2(p.x , -p.y);
}

GeneralObjectInfo readHit(const RayQuery<RAY_FLAG_NONE> rq , const float3 rayDirection , out float objectAO)
{
    const InstanceData instance = instanceLayoutBuffer[rq.CommittedInstanceID()];
    const uint meshID = instance.meshDataIndex;
    const LUT lut = LUT_Buffer[instance.LUT_index];

    const HitSurface surface = interpolateHit(meshID , rq.CommittedPrimitiveIndex() , rq.CommittedTriangleBarycentrics());
    const float4x4 model = instanceBuffer[meshBuffer[meshID].instanceIndex];

    const float3 N = normalize(mul(normalMatrix3x3((float3x3)model) , surface.normal));
    const float3 T = normalize(mul(model , float4(surface.tangent , 0.0f)).xyz);
    const float3 B = normalize(mul(model , float4(surface.bitangent , 0.0f)).xyz);
    const float3x3 TBN = float3x3(T , B , N);

    const float3 hitPoint = mul(model , float4(surface.position , 1.0f)).xyz;
    // the direction back to the point that the ray comes from
    const float3 V = -rayDirection;
    const float2 uv = calculateParallaxAtHit(surface.uv , mul(TBN , V) , lut.depthID);

    float3 normal = N;
    if(lut.normalID != NON_VALID_SLOT)
    {
        const uint nID = txVirtualBuffer[lut.normalID];
        float3 n;
        n.xy = textureHub[nID].SampleLevel(txSampler , uv , 0).xy * 2.0f - 1.0f;
        n.z = sqrt(saturate(1.0f - dot(n.xy , n.xy)));
        n.y = (generalBuffer.normalMapOpenGL != 0u) ? n.y : -n.y;
        normal = normalize(mul(n , TBN));
    }

    float3 albedo = lut.color;
    if(lut.diffuseID != NON_VALID_SLOT)
    {
        const uint id = txVirtualBuffer[lut.diffuseID];
        albedo = textureHub[id].SampleLevel(txSampler , uv , 0).xyz;
    }

    float metallic = lut.metallic;
    if(lut.metallicTextureID != NON_VALID_SLOT)
    {
        const uint id = txVirtualBuffer[lut.metallicTextureID];
        metallic = textureHub[id].SampleLevel(txSampler , uv , 0).z;
    }

    float roughness = lut.roughness;
    if(lut.roughnessTextureID != NON_VALID_SLOT)
    {
        const uint id = txVirtualBuffer[lut.roughnessTextureID];
        roughness = textureHub[id].SampleLevel(txSampler , uv , 0).y;
    }

    // the packed PBR map ( R occlusion , G roughness , B metallic )
    if(lut.armTextureID != NON_VALID_SLOT)
    {
        const uint id = txVirtualBuffer[lut.armTextureID];
        const float3 arm = textureHub[id].SampleLevel(txSampler , uv , 0).xyz;
        roughness = arm.y;
        metallic = arm.z;
    }

    objectAO = 1.0f;
    if(lut.aoTextureID != NON_VALID_SLOT)
    {
        const uint id = txVirtualBuffer[lut.aoTextureID];
        objectAO = textureHub[id].SampleLevel(txSampler , uv , 0).x;
    }

    // the normal looks at the ray ( a back face of a thin wall )
    if(dot(normal , V) < 0.0f) normal = -normal;

    GeneralObjectInfo info = (GeneralObjectInfo)0;
    info.P = hitPoint;
    info.N = normal;
    info.V = V;
    info.albedo = albedo;
    // the GGX of a perfect mirror ( roughness 0 ) is degenerate
    info.roughness = max(saturate(roughness * features.roughnessScale) , 0.1f);
    info.metallic = metallic;
    info.LUT_index = instance.LUT_index;
    return info;
}

// ---------------------------------------------------------------- the directions of the path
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

uint bufferIndex(uint2 pixel){
    const uint2 clamped = min(pixel , uint2(generalBuffer.resolutionWidth - 1u , generalBuffer.resolutionHeight - 1u));
    return clamped.x + clamped.y * generalBuffer.resolutionWidth;
}

void computeLight(GeneralObjectInfo info , float3 L , out float3 diffuse , out float3 specular){
    const float roughness = info.roughness;
    const float metallic = info.metallic;
    const float3 V = info.V;
    const float3 N = info.N;
    const float3 albedo = info.albedo;
    const float3 H = normalize(V + L);
    const float NdotV = max(dot(N , V) , 0.0001f);
    const float VdotH = max(dot(V , H) , 0.0001f);
    const float NdotH = max(dot(N , H) , 0.0001f);
    const float NdotL = max(dot(N , L) , 0.0001f);

    const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f), albedo , metallic);
    const float D = D_GGX(NdotH , roughness);
    const float3 F = F_fresnel(F0 , VdotH);
    const float G = G_smith(NdotV , NdotL , roughness);

    float3 directSpecular = (D * G * F) / max(4.0f * NdotL * NdotV , 0.0001f);
    float multiScatter = calcMultiScatterFactor(F0 , roughness);
    specular = directSpecular * multiScatter;

    const float3 kD = (1.0f - F) * (1.0f - metallic);
    diffuse = kD * albedo / PI;
}

void computeLight(GeneralObjectInfo info , float3 L , out float3 specular){
    const float roughness = info.roughness;
    const float metallic = info.metallic;
    const float3 V = info.V;
    const float3 N = info.N;
    const float3 albedo = info.albedo;
    const float3 H = normalize(V + L);
    const float NdotV = max(dot(N , V) , 0.0001f);
    const float VdotH = max(dot(V , H) , 0.0001f);
    const float NdotH = max(dot(N , H) , 0.0001f);
    const float NdotL = max(dot(N , L) , 0.0001f);

    const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f), albedo , metallic);
    const float D = D_GGX(NdotH , roughness);
    const float3 F = F_fresnel(F0 , VdotH);
    const float G = G_smith(NdotV , NdotL , roughness);

    float3 directSpecular = (D * G * F) / max(4.0f * NdotL * NdotV , 0.0001f);
    float multiScatter = calcMultiScatterFactor(F0 , roughness);
    specular = directSpecular * multiScatter;
}

// the pixel of the G buffer that the probe looks at ( the same one as in updatePositions ) . probeCoord is the probe , NOT the atlas texel
uint2 probeToDirectPixel(const uint2 probeCoord)
{
    uint dWidth , dHeight;
    indirectFullImage.GetDimensions(dWidth , dHeight);   // the direct extent
    const uint2 dSize = uint2(dWidth , dHeight);
#if MOX_INDIRECT_POOL_REQUIRED
    const uint2 iSize = dSize;   // the training : indirectImage is the full resolution
    const float cellsPerProbe = float(MOX_RSP_PROBE_SPACING) * float(iSize.x) / float(generalBuffer.resolutionWidth);
#else
    const uint2 iSize = max(dSize / uint(MOX_INDIRECT_DIVISOR_RESOLUTION) , uint2(1u , 1u));
    const float cellsPerProbe = float(MOX_RSP_PROBE_SPACING) / float(MOX_INDIRECT_DIVISOR_RESOLUTION);
#endif
    const uint2 indirectPixel = min(uint2((float2(probeCoord) + 0.5f) * cellsPerProbe) , iSize - 1u);
    return min(uint2(float2(indirectPixel) * (float2(dSize) / float2(iSize))) , dSize - 1u);
}

bool isOnScreen(const float3 P)
{

    // since we are reading prev pixel , we need prevViewProj
    const float4 clip = mul(generalBuffer.prevViewProj , float4(P , 1.0f));
    if(clip.w < 0.0f)return false;

    float2 uv = (clip.xy / clip.w) * 0.5f + 0.5f;
    uv.y = 1.0f - uv.y;
    return (all(uv >= 0.0f) && (all(uv <= 1.0f)));
}

// the indirect light of the last frame ( after the denoiser ) at the pixel of the probe , one read without bilinear . indirectFullImage is written after RSP in the frame , so it is the previous frame here
float3 readProbeIndirect(const uint2 probeCoord)
{
    return indirectFullImage[probeToDirectPixel(probeCoord)].xyz;
}

// MOSS as the cache of RSP : the younger the reservoir of the RSP probe , the more of MOSS
float3 askRSPThenMOSS(inout uint seed , const float3 P , const float3 N , const float3 direction)
{
    float3 rsp = 0.0f;
    float t = 0.0f;   // the part of RSP
    if(isOnScreen(P))
    {
        const uint M = RSP::prevHistoryAt(P , direction);
        if(M > 0u)
        {
            float distance;
            rsp = RSP::askPrevRSP(direction , P , N , distance);
            t = saturate(float(M) / float(MOX_RSP_MIN_HISTORY_REQUIRED));
        }
    }
    if(t >= 1.0f && any(rsp > 0.0f)) return rsp;

    const float3 moss = MOSS::askMOSS(seed , P , N);
    // 0 : nothing there , no blending with black
    if(!any(rsp > 0.0f)) return moss;
    if(!any(moss > 0.0f)) return rsp;
    return lerp(moss , rsp , t);
}

#define MOX_LRSP_INDIRECT_LERP_K 0.5f
#define MOX_LRSP_CACHE_DIFF 0.7f
#define MOX_LRSP_MIN_LUMINANCE 0.001f

float3 askTrustedLRSP(inout uint seed , const float3 P,  const float3 N , const float3 direction, bool validUV)
{
    float3 result = 0.0f;
    if(Lichen::validAt(P))
    {

        if(validUV) // if its valid slot
        {

            if(isOnScreen(P))
            {

                float distance;
                float3 rspRadiance = RSP::askPrevRSP(direction , P , N , distance);
                bool valid;
                uint2 pixel = RSP::getPrevProbeIndex(P , valid);

                if(!valid)
                {
                    return Lichen::askTrustedLichen(P ,N , generalBuffer.playerPosition , direction);
                }

                const float3 cache = Lichen::askTrustedLichen(P ,N , generalBuffer.playerPosition , direction);

                // prevRSP saw nothing in this direction ( distance 0 : the sky , a hole , a probe without the history ) or it is dark : there is nothing to compare with , the cache stays
                if(distance <= 0.0f || luminance(rspRadiance) < MOX_LRSP_MIN_LUMINANCE)
                {
                    return cache;
                }

                uint2 directPixel = probeToDirectPixel(pixel);
                const float3 indirectRadiance = indirectFullImage[directPixel].xyz;
                const float3 lerped = lerp(indirectRadiance , rspRadiance ,MOX_LRSP_INDIRECT_LERP_K );   // only for the comparison

                const float diff = abs(luminance(cache) - luminance(lerped)) / (luminance(lerped) + 1e-3f);
                const float u1 = rand(seed);
                if(diff > u1 && diff > MOX_LRSP_CACHE_DIFF)
                {
                    // the cache is rewritten with the direction radiance of RSP , not with the mix : the indirect of the pixel is not the radiance of the direction
                    Lichen::writeLichenForced(seed , P , direction , generalBuffer.playerPosition , rspRadiance);
                    result = rspRadiance;
                }
                else
                {
                    result = cache;
                }
            }
            else
            {
                return Lichen::askTrustedLichen(P ,N , generalBuffer.playerPosition , direction);
            }
        }
        else
        {
            return Lichen::askTrustedLichen(P ,N , generalBuffer.playerPosition , direction);
        }

    }
    else return 0.0f;

    return result;
}

template<uint FLAGS>
HitRayPayLoad readGIHit(RayQuery<FLAGS> rq)
{
    HitRayPayLoad load = (HitRayPayLoad)0;
    const float3 rayDirection = rq.WorldRayDirection();
    const float3 rayOrigin = rq.WorldRayOrigin();
    if(rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        load.didHit    = false;
        load.albedo    = IBL.SampleLevel(txSampler , rayDirection , 0).xyz;
        load.normal    = -rayDirection;
        load.worldPos  = rayOrigin + rayDirection * 1000.0f;
        load.roughness = 1.0f;
        load.metallic  = 0.0f;
        load.sameLUT   = false;
        return load;
    }

    const InstanceData instance = instanceLayoutBuffer[rq.CommittedInstanceID()];
    const uint meshID = instance.meshDataIndex;
    const LUT lut = LUT_Buffer[instance.LUT_index];

    const HitSurface surface = interpolateHit(meshID , rq.CommittedPrimitiveIndex() , rq.CommittedTriangleBarycentrics());
    const float4x4 model = instanceBuffer[meshBuffer[meshID].instanceIndex];

    const float3 N = normalize(mul(normalMatrix3x3((float3x3)model) , surface.normal));
    const float3 T = normalize(mul(model , float4(surface.tangent , 0.0f)).xyz);
    const float3 B = normalize(mul(model , float4(surface.bitangent , 0.0f)).xyz);
    const float3x3 TBN = float3x3(T , B , N);

    const float3 hitPoint = mul(model , float4(surface.position , 1.0f)).xyz;
    const float3 V = -rayDirection;
    const float2 uv = calculateParallaxAtHit(surface.uv , mul(TBN , V) , lut.depthID);

    float3 normal = N;
    if(lut.normalID != NON_VALID_SLOT)
    {
        const uint nID = txVirtualBuffer[lut.normalID];
        float3 n;
        n.xy = textureHub[nID].SampleLevel(txSampler , uv , 0).xy * 2.0f - 1.0f;
        n.z = sqrt(saturate(1.0f - dot(n.xy , n.xy)));
        n.y = (generalBuffer.normalMapOpenGL != 0u) ? n.y : -n.y;
        normal = normalize(mul(n , TBN));
    }

    float3 albedo = lut.color;
    if(lut.diffuseID != NON_VALID_SLOT)
    {
        albedo = textureHub[txVirtualBuffer[lut.diffuseID]].SampleLevel(txSampler , uv , 0).xyz;
    }

    float metallic = lut.metallic;
    if(lut.metallicTextureID != NON_VALID_SLOT)
    {
        metallic = textureHub[txVirtualBuffer[lut.metallicTextureID]].SampleLevel(txSampler , uv , 0).z;
    }

    float roughness = lut.roughness;
    if(lut.roughnessTextureID != NON_VALID_SLOT)
    {
        roughness = textureHub[txVirtualBuffer[lut.roughnessTextureID]].SampleLevel(txSampler , uv , 0).y;
    }

    if(lut.armTextureID != NON_VALID_SLOT)
    {
        const float3 arm = textureHub[txVirtualBuffer[lut.armTextureID]].SampleLevel(txSampler , uv , 0).xyz;
        roughness = arm.y;
        metallic = arm.z;
    }

    if(dot(normal , V) < 0.0f) normal = -normal;

    load.didHit    = true;
    load.worldPos  = hitPoint;
    load.normal    = normal;
    load.albedo    = albedo;
    load.roughness = saturate(roughness * features.roughnessScale);
    load.metallic  = metallic;
    return load;
}

float3 computeDiffuseLightAt(HitRayPayLoad info, inout uint seed ,const float3 x1Pos){
    if(!info.didHit){
        return 0.0f;
    }
    uint lightCount , lightIndices[lg::MAX_LIGHT_PER_CELL];
    findLightIndices(info.worldPos , lightIndices , lightCount);

    GeneralObjectInfo data = (GeneralObjectInfo)0;
    data.albedo = info.albedo;
    data.metallic = info.metallic;
    data.roughness = info.roughness;
    data.N = info.normal;
    data.P = info.worldPos;
    
    const float3 saveAlbedo = max(info.albedo , 1e-20);

    float3 result = 0.0f ;
    if(lightCount){
        const uint id = (uint)(rand(seed) * lightCount);
        lg::LightSource light = lightBuffer[lightIndices[id]];
        if(light.type == MOX_AREA_LIGHT_TYPE_DISK)
        {
            float3 U , V;
            diskBasis(light.direction , U , V);
            const float A = PI * light.sourceRadius * light.sourceRadius;
            const float pdf_A = 1.0f / max(A , 1e-3f);

            const float x1 = rand(seed);
            const float x2 = rand(seed);
            const float r = sqrt(x1) * light.sourceRadius;
            const float phi = 2.0f * PI * x2;
            const float3 lightPos = light.position + r * cos(phi) * U + r * sin(phi) * V;
            float3 L = lightPos - data.P;
            const float d = length(L);
            const float epsilon = 1e-3f;
            L = normalize(L);
            float3 diffuse, specular;
            computeLight(data ,L , diffuse , specular );
            const float NdotL = saturate(dot(data.N , L));  
            const float DdotL = saturate(dot(-L , light.direction));
            float shadow = (NdotL > 0.0f ? calculateShadows(offsetRay(data.P , data.N , generalBuffer.playerPosition) , L , d - epsilon) : 0.0f);
            float window = calculateLightWindow(light , d);
            
            diffuse /= saveAlbedo;

            result = diffuse * light.diffuse * shadow * window * NdotL * DdotL * lightCount / max(pdf_A * d * d , 0.0001f);
        }
        else
        {
            float3 diffuse, specular;

            const float3 V = normalize(x1Pos - info.worldPos);
            data.V = V;
            float3 L = light.position - data.P;
            L = normalize(L);
            float3 lightPos = light.position;
            float3 realL = lightPos - info.worldPos;
            const float dist = length(realL);
            realL = normalize(realL);
            
            computeLight(data ,realL , diffuse , specular );

            const float NdotL = saturate(dot(data.N , realL));  
            float shadow = (NdotL > 0.0f ? calculateShadows(offsetRay(data.P , data.N , generalBuffer.playerPosition) , L , dist) : 0.0f);
            float window = lightAttenuation(light, dist);
            diffuse /= saveAlbedo;
            result = NdotL * light.diffuse * (diffuse) * shadow  * window * lightCount;
        }
    }

    const float3 sunL = randomInSunRadius(seed , sunBuffer , -sunBuffer.direction);
    float skyVisibility , sunShadow , sunAffect;
    sunAndSkyAt(data.P , data.N , sunL , saturate(dot(data.N , sunL)) , seed , skyVisibility , sunShadow , sunAffect);

    [branch] if(sunBuffer.intensity > 0.0f){
        float3 sunDiffuse = 0.0f , sunSpecular = 0.0f;
        const float3 L = sunL;
        const float NdotL =  clamp(dot(data.N , L),  0.0f , 1.0f);
        computeLight(data , L , sunDiffuse , sunSpecular);
        sunDiffuse /= saveAlbedo;
        result += (sunDiffuse) * NdotL * sunBuffer.diffuse  * sunShadow * sunAffect;
    }

    if(skyVisibility > 0.0f){
        const float3 skyV = normalize(x1Pos - data.P);
        const float3 skyF0 = lerp(float3(0.04f , 0.04f , 0.04f) , data.albedo , data.metallic);
        const float skyNdotV = max(dot(data.N , skyV) , 0.0001f);
        const float3 skyF = F_fresnel(skyF0 , skyNdotV);
        const float3 skyKD = (1.0f - skyF) * (1.0f - data.metallic);
        result += sampleIBL(data.N) * skyKD * skyVisibility * info.albedo;
    }

    [branch] if(features.NRC)
    {
        result += AI::NRC::askNRC(data.P , data.N);
    }
    else if(features.MOSSRSP)
    {
        float cachePdf;
        float3 cacheL;
        sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , data.N , cacheL , cachePdf);
        result += askRSPThenMOSS(seed , data.P , data.N , cacheL);
    }
    else
    {
        float bouncePdf;
        float3 bounceL;
        sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , data.N , bounceL , bouncePdf);
        float bounceDistance;   // the distance to the hit is not needed 
        
        // add here ask Lichen
        const float3 bounceLi = RSP::askPrevRSP(bounceL , data.P , data.N , bounceDistance);
        result += bounceLi * evalDiffuse(float3(1.0f , 1.0f , 1.0f) , data.N , bounceL , data.metallic) / max(bouncePdf , 1e-4f);
    }


    result *= saveAlbedo;   

    return result;
}

struct PTHit
{
    float3 accumulatedColor;
    float3 throughput;
};

// outputs the direct too now
// 

void computeDiffuseLightAt(HitRayPayLoad info, inout uint seed ,const float3 x1Pos , inout PTHit load){
    if(!info.didHit){
        return;
    }
    uint lightCount , lightIndices[lg::MAX_LIGHT_PER_CELL];
    findLightIndices(info.worldPos , lightIndices , lightCount);

    GeneralObjectInfo data = (GeneralObjectInfo)0;
    data.albedo = info.albedo;
    data.metallic = info.metallic;
    data.roughness = info.roughness;
    data.N = info.normal;
    data.P = info.worldPos;
    
    const float3 saveAlbedo = max(info.albedo , 1e-20);

    if(lightCount){
        const uint id = (uint)(rand(seed) * lightCount);
        lg::LightSource light = lightBuffer[lightIndices[id]];
        if(light.type == MOX_AREA_LIGHT_TYPE_DISK)
        {
            float3 U , V;
            diskBasis(light.direction , U , V);
            const float A = PI * light.sourceRadius * light.sourceRadius;
            const float pdf_A = 1.0f / max(A , 1e-3f);

            const float x1 = rand(seed);
            const float x2 = rand(seed);
            const float r = sqrt(x1) * light.sourceRadius;
            const float phi = 2.0f * PI * x2;
            const float3 lightPos = light.position + r * cos(phi) * U + r * sin(phi) * V;
            float3 L = lightPos - data.P;
            const float d = length(L);
            const float epsilon = 1e-3f;
            L = normalize(L);
            float3 diffuse, specular;
            computeLight(data ,L , diffuse , specular );
            const float NdotL = saturate(dot(data.N , L));  
            const float DdotL = saturate(dot(-L , light.direction));
            float shadow = (NdotL > 0.0f ? calculateShadows(offsetRay(data.P , data.N , generalBuffer.playerPosition) , L , d - epsilon) : 0.0f);
            float window = calculateLightWindow(light , d);
            
            diffuse /= saveAlbedo;

            load.accumulatedColor += diffuse * light.diffuse * shadow * window * NdotL * DdotL * lightCount / max(pdf_A * d * d , 0.0001f) * load.throughput;
        }
        else
        {
            float3 diffuse, specular;

            const float3 V = normalize(x1Pos - info.worldPos);
            data.V = V;
            float3 L = light.position - data.P;
            L = normalize(L);
            float3 lightPos = light.position;
            float3 realL = lightPos - info.worldPos;
            const float dist = length(realL);
            realL = normalize(realL);
            
            computeLight(data ,realL , diffuse , specular );

            const float NdotL = saturate(dot(data.N , realL));  
            float shadow = (NdotL > 0.0f ? calculateShadows(offsetRay(data.P , data.N , generalBuffer.playerPosition) , L , dist) : 0.0f);
            float window = lightAttenuation(light, dist);
            diffuse /= saveAlbedo;
            load.accumulatedColor += NdotL * light.diffuse * (diffuse) * shadow  * window * lightCount * load.throughput;
        }
    }

    const float3 sunL = randomInSunRadius(seed , sunBuffer , -sunBuffer.direction);
    float skyVisibility , sunShadow , sunAffect;
    sunAndSkyAt(data.P , data.N , sunL , saturate(dot(data.N , sunL)) , seed , skyVisibility , sunShadow , sunAffect);

    [branch] if(sunBuffer.intensity > 0.0f){
        float3 sunDiffuse = 0.0f , sunSpecular = 0.0f;
        const float3 L = sunL;
        const float NdotL =  clamp(dot(data.N , L),  0.0f , 1.0f);
        computeLight(data , L , sunDiffuse , sunSpecular);
        sunDiffuse /= saveAlbedo;
        load.accumulatedColor += (sunDiffuse) * NdotL * sunBuffer.diffuse  * sunShadow * sunAffect * load.throughput;
    }

    // if(skyVisibility > 0.0f){
    //     const float3 skyV = normalize(x1Pos - data.P);
    //     const float3 skyF0 = lerp(float3(0.04f , 0.04f , 0.04f) , data.albedo , data.metallic);
    //     const float skyNdotV = max(dot(data.N , skyV) , 0.0001f);
    //     const float3 skyF = F_fresnel(skyF0 , skyNdotV);
    //     const float3 skyKD = (1.0f - skyF) * (1.0f - data.metallic);
    //     load.accumulatedColor += sampleIBL(data.N) * skyKD * skyVisibility * info.albedo * load.throughput;
    // }

}

struct GIHit
{
    float3 radiance;
    float3 indirect;
    float3 direction;
    bool didhit;
    float distance;
    float3 hitPos;
    float3 hitNormal;   // 0 for the sky
};


GIHit GITraceRay(const float3 P , const float3 N , const float3 direction , inout uint seed)
{
    const float cosA = 1.0f - 2.0f / (float(MOX_RSP_PROBE_BUILD_SIZE) * float(MOX_RSP_PROBE_BUILD_SIZE));
    const float sinA = sqrt(saturate(1.0f - cosA * cosA));
    const float3 nextDir = coneSamplingVector(seed , direction , 1.0f , sinA);

    RayDesc ray;
    ray.Origin = offsetRay(P , N , generalBuffer.playerPosition);
    ray.Direction = nextDir;
    ray.TMax = 200.0f;
    ray.TMin = 0.01f;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(TLAS , RAY_FLAG_NONE , 0x01 , ray);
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

    const HitRayPayLoad hitData = readGIHit(query);
    if(!hitData.didHit)
    {
        GIHit info;
        info.direction = nextDir;
        info.radiance = hitData.albedo;
        info.distance = 10000.0f;
        info.didhit = false;
        info.indirect = 0.0f;
        info.hitPos = 0.0f;
        info.hitNormal = 0.0f;
        return info;
    }

    const float3 radiance = computeDiffuseLightAt(hitData , seed , P);
    GIHit info;
    info.direction = nextDir;
    info.radiance = radiance;
    info.distance = length(hitData.worldPos - P);
    info.didhit = true;
    info.indirect = 0.0f;
    info.hitPos = hitData.worldPos;
    info.hitNormal = hitData.normal;
    return info;
}

float3 pathTail(const HitRayPayLoad hit , inout uint seed)
{
    [branch] if(features.NRC)
    {
        return AI::NRC::askNRC(hit.worldPos , hit.normal) * (1.0f - hit.metallic);
    }

    float pdf;
    float3 L;
    sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , hit.normal , L , pdf);
    float distance;
    float3 Li = 0.0f;
    if(features.useLichen) Li = Lichen::askLichen(hit.worldPos , hit.normal , generalBuffer.playerPosition , L);
    if(features.MOSSRSP) Li = askRSPThenMOSS(seed , hit.worldPos , hit.normal , L);
    if(!any(Li > 0.0f)) Li = RSP::askPrevRSP(L , hit.worldPos , hit.normal , distance);
    return Li * evalDiffuse(float3(1.0f , 1.0f , 1.0f) , hit.normal , L , hit.metallic) / max(pdf , 1e-4f);
}

// needs to output direct , the direct can be earned by first bounce 


GIHit GITraceRayPT(const float3 P , const float3 N , const float3 direction , inout uint seed)
{
    const float cosA = 1.0f - 2.0f / (float(MOX_RSP_PROBE_BUILD_SIZE) * float(MOX_RSP_PROBE_BUILD_SIZE));
    const float sinA = sqrt(saturate(1.0f - cosA * cosA));
    const float3 nextDir = coneSamplingVector(seed , direction , 1.0f , sinA);

    RayDesc ray;
    ray.Origin = offsetRay(P , N , generalBuffer.playerPosition);
    ray.Direction = nextDir;
    ray.TMax = 200.0f;
    ray.TMin = 0.01f;

    HitRayPayLoad hitData;
    bool hasTail = true; // will be used for NRC or prev RSP

    PTHit load;
    load.accumulatedColor = 0.0f;
    load.throughput = 1.0f;

    float3 prevX1 = P;
    HitRayPayLoad tailHit = (HitRayPayLoad)0;

    float3 indirect = 0.0f;
    float3 direct = 0.0f;
    bool usedLichen = false;

    [unroll] for(uint32_t i = 0 ; i < MAX_PT_RAY_CAST ; i++)
    {

        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(TLAS , RAY_FLAG_NONE , 0x01 , ray);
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

        const HitRayPayLoad hit = readGIHit(query);

        if(i == 0)
        {
            hitData = hit;
        }

        if(hit.didHit)
        {
            if(i > 0) load.throughput *= hit.albedo;
            computeDiffuseLightAt(hit , seed , prevX1 , load);
            tailHit = hit;
            if(i + 1 == MAX_PT_RAY_CAST) break; 

            float3 L; float pdf;
            sampleDiffuseDirection(float2(randNoise() , randNoise()) , hit.normal , L , pdf);
            if(pdf <= 0.0f) break; 
            const float3 fcos = evalDiffuse(float3(1.0f , 1.0f , 1.0f) , hit.normal , L , hit.metallic);

            load.throughput *= (fcos / pdf);
            const float3 carried = load.throughput * hitData.albedo;
            const float chance = clamp(max(carried.x , max(carried.y , carried.z)) , 0.05f , 0.95f);

            if(chance < rand(seed))
            {
                hasTail = false; 
                break;
            }
            load.throughput /= chance;

            prevX1 = hit.worldPos;
            ray.Direction = L;
            ray.Origin = offsetRay(hit.worldPos , hit.normal , generalBuffer.playerPosition);;

            if(i == 0)
            {
                direct = load.accumulatedColor ;
            }

            if(i >= 1 && chance * 2 > rand(seed))
            {
                float3 cached = 0.0f;

                if(features.useLichen) cached = askTrustedLRSP(seed , hit.worldPos , hit.normal , ray.Direction , true); // with difference
                if(features.MOSSRSP) cached = askRSPThenMOSS(seed , hit.worldPos , hit.normal , ray.Direction);
                if(any(cached > 0.0f)) // 0 : no probe in the cell or the history of the texel is short
                {
                    indirect = load.accumulatedColor; // we want only clean data , without Lichen , therefore if we asked Lichen , we need to know what was the value before that
                    load.accumulatedColor += load.throughput * cached;
                    hasTail = false; // we dont need tail since Lichen is already multibounce
                    usedLichen = true;
                    break;
                }
            }
        }
        else
        {
            const float3 color = IBL.SampleLevel(txSampler , ray.Direction , 0).xyz * sunBuffer.intensity;
            load.accumulatedColor += color * load.throughput;
            hasTail = false;
            break;
        }
    }

    if(!hitData.didHit)
    {
        GIHit info;
        info.direction = nextDir;
        info.radiance = hitData.albedo;
        info.distance = 10000.0f;
        info.didhit = false;
        info.indirect = hitData.albedo; // the sky is what comes from this direction , Lichen has to store it
        info.hitPos = 0.0f;
        info.hitNormal = 0.0f;
        return info;
    }

    if(!usedLichen)
    {
        indirect = load.accumulatedColor; // direct + bounces , before the tail
    }

    if(hasTail)
    {
        load.accumulatedColor += load.throughput * pathTail(tailHit , seed); // we dont want to read multibounce here , since it might not also be valid , we only want PURE data
    }

    // so basically everything else in accumulated color is basically indirect 

    GIHit info;
    info.direction = nextDir;
    info.radiance = load.accumulatedColor * hitData.albedo;
    info.distance = length(hitData.worldPos - P);
    info.didhit = true;
    info.indirect = indirect * hitData.albedo; // the same scale as radiance : the light that comes to P
    info.hitPos = hitData.worldPos;
    info.hitNormal = hitData.normal;
    return info;
}

// the history of one texel : the same texel of the probes of the previous frame around the point , only the probes of the same surface
bool readProbeHistory(const RSP::Probe probe , const int2 buildTexel , out RSP::Reservoir history)
{
    history = (RSP::Reservoir)0;

    const float4 clipPos = mul(generalBuffer.prevViewProj , float4(probe.position , 1.0f));
    if(clipPos.w <= 0.0f) return false;
    float2 uv = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;
    uv.y = 1.0f - uv.y;
    if(any(uv < 0.0f) || any(uv >= 1.0f)) return false;

    const float2 probeFloat = uv * float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight) / float(MOX_RSP_PROBE_SPACING) - 0.5f;
    const int2 probeBase = int2(floor(probeFloat));
    const float2 probeFrac = probeFloat - float2(probeBase);
    const int radius = int(MOX_RSP_TEMPORAL_PROBE_RADIUS);

    float3 radiance = 0.0f;
    float weights = 0.0f;
    float weightSum = 0.0f;
    float W = 0.0f;
    float M = 0.0f;
    float best = 0.0f;   // the distance and didHit can not be mixed : they are taken from the closest probe

    [loop] for(int y = 1 - radius ; y <= radius ; y++)
    [loop] for(int x = 1 - radius ; x <= radius ; x++)
    {
        const int2 coord = probeBase + int2(x , y);
        if(any(coord < 0) || any(coord >= int2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY))) continue;

        const float2 offset = abs(float2(x , y) - probeFrac);
        const float w = saturate(1.0f - offset.x / float(radius)) * saturate(1.0f - offset.y / float(radius));
        if(w <= 0.0f) continue;

        const RSP::Probe prevProbe = RSP::prevProbeBuffer[uint(coord.y) * RSP::RSPGeneral.probesPerX + uint(coord.x)];
        const bool sameSurface = prevProbe.valid
                                 && dot(prevProbe.normal , probe.normal) > 0.9f
                                 && abs(dot(probe.position - prevProbe.position , prevProbe.normal)) < historyPositionTolerance(probe.position);   // the requirement falls with the distance to the camera ( the same tolerance as the disocclusion test of PT )
        if(!sameSurface) continue;

        const uint2 prevId = uint2(coord) * uint(MOX_RSP_PROBE_BUILD_SIZE) + uint2(buildTexel);   // the same direction of the octahedron
        const RSP::Reservoir r = RSP::prevReservoirBuffer[prevId.y * RSP::RSPGeneral.atlasWidth + prevId.x];
        if(r.M == 0u || any(!isfinite(r.radiance))) continue;

        radiance += r.radiance.xyz * w;
        weightSum += r.weightSum * w;
        W += r.W * w;
        M += float(r.M) * w;
        weights += w;

        if(w > best)
        {
            best = w;
            history.radiance.w = r.radiance.w;
            history.didHit = r.didHit;
        }
    }

    if(weights <= 0.0f) return false;

    history.radiance.xyz = radiance / weights;
    history.weightSum = weightSum / weights;
    history.W = W / weights;
    history.M = max(1u , uint(M / weights + 0.5f));
    return true;
}

// dispatch is made within extent of atlas image itself

bool checkDisocclusion(const GeneralObjectInfo main , const GeneralObjectInfo neighbour , const float4 neighbourPosition)
{
    if(neighbourPosition.w == 0.0f) return false;
    if(dot(neighbour.N , main.N) < 0.8f) return false;
    const float tolerance = max(0.1f , 0.03f * length(main.P - generalBuffer.playerPosition));
    return abs(dot(main.P - neighbour.P , neighbour.N)) <= tolerance;
}

GeneralObjectInfo readPrevBuffer(GeneralObjectInfo current , uint2 prevDirectPixel)
{
    GeneralObjectInfo a = current;

    a.P = prevPositionImage[prevDirectPixel].xyz;
    a.N = prevNormalImage[prevDirectPixel].xyz;

    return a;
}


[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    initNoise(id.xy , generalBuffer.frameIndex);
    uint2 size = uint2(RSP::RSPGeneral.atlasWidth , RSP::RSPGeneral.atlasHeight);
    if(any(id.xy >= size)) return;
    
    const uint2 probeCoord = id.xy / uint(MOX_RSP_PROBE_BUILD_SIZE);
    const int2 buildTexel = id.xy - (probeCoord * uint(MOX_RSP_PROBE_BUILD_SIZE));
    // since if we overwrite the board  , it will cause artefacts
    float2 buildUV = float2(buildTexel+ 0.5f) / float(MOX_RSP_PROBE_BUILD_SIZE);
    const float3 dir = octahedralDecode(buildUV);

    const uint probeID = probeCoord.y * RSP::RSPGeneral.probesPerX + probeCoord.x; 
    if(probeID >= RSP::RSPGeneral.probesPerX * RSP::RSPGeneral.probesPerY) return;
    const RSP::Probe probe = RSP::probeBuffer[probeID];

    const uint index = id.y * RSP::RSPGeneral.atlasWidth + id.x;
    if(!probe.valid)
    {
        RSP::reservoirBuffer[index] = (RSP::Reservoir)0;
        return;
    }

    RSP::Reservoir prev;
    const bool validUV = readProbeHistory(probe , buildTexel , prev);

    // a trusted cache : no rays for this texel . the distance and didHit are taken from the history , and nothing is written to Lichen ( the cache must not learn from itself )
    [branch] if(features.useLichen && validUV)
    {
        uint cacheSeed = initSeed(id.xy , generalBuffer.frameIndex) + 31337u;
        if(rand(cacheSeed) >= MOX_LICHEN_REFRESH_CHANCE)
        {
            const float cosA = 1.0f - 2.0f / (float(MOX_RSP_PROBE_BUILD_SIZE) * float(MOX_RSP_PROBE_BUILD_SIZE));
            const float3 cacheDir = coneSamplingVector(cacheSeed , dir , 1.0f , sqrt(saturate(1.0f - cosA * cosA)));
            const float quality = saturate(dot(dir , cacheDir)) * saturate(dot(probe.normal , cacheDir));

            // check here , since the cache might not be valid , and since the position is based , 
            const float3 cached = askTrustedLRSP(cacheSeed , probe.position , probe.normal , cacheDir , validUV);


            if(quality > 0.0f && any(cached > 0.0f))
            {
                RSP::Reservoir c;
                c.radiance = float4(cached , prev.radiance.w);
                c.M = 1;
                c.didHit = prev.didHit;
                c.weightSum = 0.0f;
                c.W = luminance(cached);

                RSP::Reservoir reused = prev;
                reused.update(c , c.W , quality , randNoise());
                reused.W = (reused.weightSum > 0.0f) ? reused.weightSum / max(luminance(reused.radiance.xyz) , 1e-3f) : 0.0f;
                RSP::reservoirBuffer[index] = reused;
                return;
            }
        }
    }

    float3 radiance = 0.0f;
    float weightSum = 0.0f;
    float hit = 0.0f;
    float miss = 0.0f;
    float hitWeight = 0.0f;
    float missWeight = 0.0f;
    float missCount = 0.0f;

    float3 indirect = 0.0f;
    GIHit lastRay = (GIHit)0;   // the geometry of one ray of the texel , for the write of Lichen

    [unroll]
    for(uint32_t i  = 0 ; i < MOX_RSP_RAY_CAST_REQUIRED ; i++)
    {
        uint seed = initSeed(id.xy , generalBuffer.frameIndex) + i * 93458u;
        GIHit info;

        [branch] if(features.RSPPT)
        {
            info = GITraceRayPT(probe.position , probe.normal , dir , seed);
        }
        else
        {
            info = GITraceRay(probe.position , probe.normal , dir , seed);
        }

        const float normalW = saturate(dot(probe.normal , info.direction));
        const float dirW = saturate(dot(dir , info.direction));
        const float w = dirW * normalW;
        radiance += info.radiance * w;
        lastRay = info;
        indirect += info.indirect * w; // we wont check if its RSPPT or not , since if it will be 0.0f
        // it still will be devided by weightSum = 0.0f
        weightSum += w;

        if(info.didhit)
        {
            hit += info.distance * w;
            hitWeight += w;
        }
        else
        {
            missCount += 1.0f;
            miss += info.distance * w;
            missWeight += w;
        }
    }
    const bool texelHit = (float(missCount) <= float(MOX_RSP_RAY_CAST_REQUIRED) * 0.5f) && (hitWeight > 0.0f);
    float distance = texelHit ? hit / max(hitWeight , 1e-3f) : miss / max(missWeight , 1e-3f);

    radiance /= max(weightSum , 1e-4f);
    indirect /= max(weightSum , 1e-4f);

    RSP::Reservoir a;
    a.radiance = float4(radiance , distance);
    a.M = 1;
    a.didHit = texelHit ? 1 : 0;
    a.weightSum = 0.0f;
    a.W = luminance(a.radiance.xyz);

    RSP::Reservoir finalR;
    if(validUV)
    {

        finalR = prev;
        finalR.update(a , a.W , saturate(weightSum / float(MOX_RSP_RAY_CAST_REQUIRED)) , randNoise());  
        finalR.W = (finalR.weightSum > 0.0f) ? finalR.weightSum / max(luminance(finalR.radiance.xyz) , 1e-3f) : 0.0f;
    }
    else
    {
        finalR = a;
    }

    RSP::reservoirBuffer[index] = finalR;

    // now we update the information in Lichen , we wont be using Reservoir.radiance as a filtered and denoised example , since the Reservoir.radiance might contain Lichen
    // and we want only CLEAN 
    if(weightSum <= 0.0f) return;   // the rays went under the surface of the probe : their 0 is not a sample

    uint lichenSeed = initSeed(id.xy , generalBuffer.frameIndex) + 7919u;
    // RSP PT : indirect ( without the tail ) , basic RSP : radiance
    const float3 clean = features.RSPPT ? indirect : radiance;
    if(features.useLichen) Lichen::writeLichen(lichenSeed , probe.position , lastRay.direction , generalBuffer.playerPosition , clean);
}
