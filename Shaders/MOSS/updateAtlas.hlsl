#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_ATMO_SCAT_INCLUDED 3
#include "../../include/moxSourceCluster/AtmoScat.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 4
#include "../../include/moxObject/VertexHeap.hlsl"
#define MOX_TEXTURE_HUB_INCLUDED 5
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_LIGHT_HUB_INCLUDED 6
#include "../../include/moxSourceCluster/LightHub.hlsl"
#define MOX_RESTIR_INCLUDED 7
#include "../../include/moxSourceCluster/SceneResTIR.hlsl"
#define MOX_NRC_INCLUDED 8
#include "../../include/AI/CoopVec.hlsl"
#include "../../include/AI/NRC/NRC.hlsl"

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


float mossSkyVisibility(const float3 P , const float3 N , inout uint seed , const float readChance , out float3 dir)
{
    dir = float3(0.0f , 1.0f , 0.0f);

    if(rand(seed) < readChance)
    {
        bool open;
        float3 cachedDir;
        if(MOSS::readSky(seed , P , N , open , cachedDir))
        {
            if(open) dir = cachedDir;
            return open ? 1.0f : 0.0f;
        }
    }

    const float visibility = skyVisibilityAt(P , N , seed , dir);
    MOSS::saveSky(P , N , dir , visibility > 0.0f);
    return visibility;
}

// origin and L : the ray of the caller . the cache is keyed by the direction of the sun itself
float mossSunShadow(const float3 P , const float3 N , const float3 origin , const float3 L , const float maxDistance , const float fadeDistance ,
                    inout uint seed , const float readChance , out float rawShadow)
{
    if(rand(seed) < readChance)
    {
        float cached;
        if(MOSS::readSun(seed , P , N , sunBuffer.direction , cached))
        {
            rawShadow = cached;
            return cached;
        }
    }

    const float shadow = calculateSunShadow(origin , L , maxDistance , fadeDistance , rawShadow);
    MOSS::saveSun(P , N , sunBuffer.direction , shadow);
    return shadow;
}

// L and NdotL : the jittered sun ray of the caller
void sunAndSkyAt(const float3 P , const float3 N , const float3 L , const float NdotL , inout uint seed ,
                 out float skyVisibility , out float sunShadow , out float sunAffect)
{
    const float readChance = 1.0f - MOX_LICHEN_GEOMETRY_TRACE_CHANCE;

    uint cacheSeed = seed ^ 0x9E3779B9u;   // a cache hit takes less numbers than a trace , the path must not move
    rand(seed);

    float3 skyDir;
    skyVisibility = mossSkyVisibility(P , N , cacheSeed , readChance , skyDir);

    sunShadow = 0.0f;
    sunAffect = 0.0f;
    if(sunBuffer.intensity <= 0.0f || NdotL <= 0.0f) return;   // no ray : nothing to save

    float rawShadow;
    sunShadow = mossSunShadow(P , N , offsetRay(P , N , generalBuffer.playerPosition) , L , 1000.0f , 200.0f , cacheSeed , readChance , rawShadow);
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

#define MOX_MOSS_MIN_POSITION_DIFF 0.01f   // per metre of the distance to the player
#define MOX_MOSS_SCREEN_CHANCE 0.5f        // 0 : the screen is never read
#define MOX_MOSS_SCREEN_MAX 50.0f          // against fireflies , the value goes back into the cache

bool validPrevDiffuse(HitRayPayLoad info, out float3 diffuse)
{
    diffuse = 0.0f;
    const float4 clipPos = mul(generalBuffer.prevViewProj , float4(info.worldPos , 1.0f));
    if(clipPos.w <= 0.0f) return false;

    float2 uv = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;
    uv.y = 1.0f - uv.y;

    if(any(uv >= 1.0f) || any(uv < 0.0f)) return false;

    const uint2 pixel = uvToDirectPixel(uv);

    const float4 prevP = prevPositionImage[pixel];
    if(prevP.w == 0.0f) return false;   // the sky
    const float dist = length(info.worldPos - generalBuffer.playerPosition);
    if(length(prevP.xyz - info.worldPos) >= MOX_MOSS_MIN_POSITION_DIFF * max(dist , 1.0f)) return false;

    const float3 prevDiffuse = prevDiffuseImage[pixel].xyz;
    if(any(!isfinite(prevDiffuse))) return false;
    diffuse = min(prevDiffuse , MOX_MOSS_SCREEN_MAX) * info.albedo;   // the image is divided by the albedo
    return true;
}

bool screenRadiance(const HitRayPayLoad hit , inout uint seed , const bool canUseScreen , out float3 radiance)
{
    radiance = 0.0f;
    if(!canUseScreen || !hit.didHit || rand(seed) >= MOX_MOSS_SCREEN_CHANCE) return false;
    return validPrevDiffuse(hit , radiance);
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
    else
    {
        float bouncePdf;
        float3 bounceL;
        sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , data.N , bounceL , bouncePdf);
        float bounceDistance;   // the distance to the hit is not needed 

        const float3 emission = MOSS::askMOSS(seed , data.P , data.N);

        result += emission * evalDiffuse(float3(1.0f , 1.0f , 1.0f) , data.N , bounceL , data.metallic) / max(bouncePdf , 1e-4f);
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
    float3 direction;
    bool didhit;
    float distance;
    float3 hitPos;
    float3 hitNormal;   // 0 for the sky
};


GIHit GITraceRay(const float3 P , const float3 N ,inout uint seed , const bool canUseScreen)
{
    const float cosA = 1.0f - 2.0f / (float(MOX_RSP_PROBE_BUILD_SIZE) * float(MOX_RSP_PROBE_BUILD_SIZE));
    const float sinA = sqrt(saturate(1.0f - cosA * cosA));
    float pdf;
    float3 nextDir = 0.0f;
    sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , N , nextDir , pdf);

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
        info.hitPos = 0.0f;
        info.hitNormal = 0.0f;
        return info;
    }

    float3 radiance;
    if(!screenRadiance(hitData , seed , canUseScreen , radiance)) radiance = computeDiffuseLightAt(hitData , seed , P);
    GIHit info;
    info.direction = nextDir;
    info.radiance = radiance;
    info.distance = length(hitData.worldPos - P);
    info.didhit = true;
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
    float3 Li = MOSS::askMOSS(seed , hit.worldPos , hit.normal);
    return Li * evalDiffuse(float3(1.0f , 1.0f , 1.0f) , hit.normal , L , hit.metallic) / max(pdf , 1e-4f);
}

// needs to output direct , the direct can be earned by first bounce 


GIHit GITraceRayPT(const float3 P , const float3 N , inout uint seed , const bool canUseScreen)
{
    const float cosA = 1.0f - 2.0f / (float(MOX_RSP_PROBE_BUILD_SIZE) * float(MOX_RSP_PROBE_BUILD_SIZE));
    const float sinA = sqrt(saturate(1.0f - cosA * cosA));
    float pdf;
    float3 nextDir = 0.0f;
    sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , N , nextDir , pdf);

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

            float3 cached;
            if(screenRadiance(hit , seed , canUseScreen , cached))   // the first hit is on the screen : no path is needed
            {
                GIHit info;
                info.direction = nextDir;
                info.radiance = cached;
                info.distance = length(hit.worldPos - P);
                info.didhit = true;
                info.hitPos = hit.worldPos;
                info.hitNormal = hit.normal;
                return info;
            }
        }

        if(hit.didHit)
        {
            if(i > 0) load.throughput *= hit.albedo;
            computeDiffuseLightAt(hit , seed , prevX1 , load);
            tailHit = hit;
            if(i + 1 == MAX_PT_RAY_CAST) break; 

            float3 L; float pdf;
            sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , hit.normal , L , pdf);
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

            if(i >= 1 && chance * 2 > rand(seed))
            {
                const float3 cached = MOSS::askMOSS(seed , hit.worldPos , hit.normal);

                if(any(cached > 0.0f)) // 0 : no probe in the cell or no geometry in the texel
                {
                    load.accumulatedColor += load.throughput * cached;
                    hasTail = false; // we dont need tail since MOSS is already multibounce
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
        info.hitPos = 0.0f;
        info.hitNormal = 0.0f;
        return info;
    }

    if(hasTail)
    {
        load.accumulatedColor += load.throughput * pathTail(tailHit , seed); // we dont want to read multibounce here , since it might not also be valid , we only want PURE data
    }

    GIHit info;
    info.direction = nextDir;
    info.radiance = load.accumulatedColor * hitData.albedo;
    info.distance = length(hitData.worldPos - P);
    info.didhit = true;
    info.hitPos = hitData.worldPos;
    info.hitNormal = hitData.normal;
    return info;
}

groupshared MOSS::TexelReservoir sharedTexels[64]; // will be used for spatial accumulation

struct LumDiff__
{
    uint32_t newL;
    uint32_t oldL;
};

groupshared LumDiff__ sharedDiff;

#define MOX_MOSS_MIN_RATIO_W 0.8f
#define MOX_MOSS_MAX_RATIO_W 1.25f
#define MOX_MOSS_CONVERGED_M 64.0f    
#define MOX_MOSS_CHANCE 0.5f           // the chance to be traced after that ( the replay phases 0 and 1 are always traced )

static const uint2 atlasSize = uint2(MOSS::generalBuffer[0].width , MOSS::generalBuffer[0].height); // for reading it once
static const int32_t probeCountPerRow = MOSS::generalBuffer[0].probePerRow;

#define MOX_MOSS_INHERIT_M 16.0f     // at most this history is taken from another cascade
#define MOX_MOSS_INHERIT_MIN_M 6.0f  // and only from a texel that has at least this much

bool inheritHistory(inout MOSS::TexelReservoir a , const float3 P , const float3 N , const int32_t cascadeIndex)
{
    static const int32_t offsets[4] = {1 , -1 , 2 , -2};   // the coarser one is asked first

    for(uint32_t i = 0 ; i < 4u ; i++)
    {
        const int32_t other = cascadeIndex + offsets[i];
        if(other < 0 || other >= int32_t(MOX_MOSS_CASCADE_COUNT)) continue;

        bool valid;
        const int32_t index = MOSS::getAtlasPixel(P , N , other , valid);
        if(!valid) continue;

        MOSS::TexelReservoir source = MOSS::atlasBuffer[index];
        if(source.valid == 0u || source.getM() < MOX_MOSS_INHERIT_MIN_M) continue;

        a.accumulatedRadiance = source.accumulatedRadiance;
        a.setM(min(source.getM() , MOX_MOSS_INHERIT_M));
        a.setNoAccumulationStatus(1);
        return true;
    }

    return false;
}

MOSS::TexelReservoir readReservoir( inout uint32_t seed , const uint2 thread , uint32_t probeSlot , bool outOfRange)
{
    MOSS::TexelReservoir a = (MOSS::TexelReservoir)0;

    if(all(thread == 0u)) { sharedDiff.newL = 0; sharedDiff.oldL = 0; }
    GroupMemoryBarrierWithGroupSync(); 

    a.valid = 0;
    [branch] if(!outOfRange)
    {
        const uint2 probePixel = uint2(probeSlot % probeCountPerRow , probeSlot  / probeCountPerRow) * uint(MOX_MOSS_BASE_BUILD_SIZE);
        const uint2 atlasPixel = probePixel + thread;

        bool inRange = all(atlasPixel < atlasSize);
        float3 radiance = 0.0f;
        float oldL = 0.0f;
        bool usedTemporalSeed = false;
        bool storeSeed = false;
        bool traceTexel = false;
        float randomValue = 0.0f;
        uint32_t startSeed = 0u;
        [branch] if(inRange)
        {
            a = MOSS::atlasBuffer[atlasPixel.y * atlasSize.x + atlasPixel.x ];
            // here we will be also doing tracing 

            [branch] if(a.valid != 0u)
            {
                const MOSS::Probe probe = MOSS::probeBuffer[probeSlot];
                const float cellSize = MOSS::cascadeBuffer[probe.cascadeIndex].cellSize;

                const float3 N = a.getNormal();
                const float3 P = MOSS::getTexelPosition(thread , probe.position , a.unpack(probe.normal) , cellSize);
                const float3 origin =  P + N * (cellSize);
                const uint32_t phase = (generalBuffer.frameIndex + thread.x + thread.y * MOX_MOSS_BASE_BUILD_SIZE + probeSlot) % 16u;
                usedTemporalSeed = a.seed != 0u && phase == 0u;
                storeSeed = phase == 1u;   // a new ray for the next replay

                const bool converged = a.getM() >= MOX_MOSS_CONVERGED_M;

                traceTexel = !converged || phase <= 1u || rand(seed) <= MOX_MOSS_CHANCE;

                [branch] if(traceTexel)
                {
                    randomValue = rand(seed);
                    uint32_t traceSeed = usedTemporalSeed ? a.seed : seed;
                    startSeed = traceSeed;   // the trace changes traceSeed

                    // a ray that is replayed ( or becomes the base ) must not depend on the camera : the detector would fire
                    const bool canUseScreen = !usedTemporalSeed && !storeSeed && a.getSettedBase() != 0u;

                    [branch] if(features.MOSSPT)
                    {
                        radiance = GITraceRayPT(origin , N , traceSeed , canUseScreen).radiance;
                    }
                    else
                    {
                        radiance = GITraceRay(origin , N , traceSeed , canUseScreen).radiance;
                    }
                    oldL = luminance(a.unpackRadiance(a.baseRadiance));

                    // the ray of this frame becomes the base , and update() adds it to the inherited history
                    [branch] if(a.getSettedBase() == 0u && inheritHistory(a , P , N , probe.cascadeIndex))
                    {
                        a.seed = startSeed;
                        a.baseRadiance = a.packRadiance(radiance , randomValue);
                        a.setSettedBase(1);
                    }
                }
            }
        }

        const float lumRadiance = luminance(radiance);
        GroupMemoryBarrierWithGroupSync();
        InterlockedAdd(sharedDiff.newL , usedTemporalSeed ? uint(min(lumRadiance , 1000.0f) * 1024.0f) : 0);
        InterlockedAdd(sharedDiff.oldL , usedTemporalSeed ? uint(min(oldL , 1000.0f) * 1024.0f) : 0);
        GroupMemoryBarrierWithGroupSync();

        [branch] if(inRange) 
        {
            [branch] if(a.valid != 0u && traceTexel)   // a skipped texel stays as it is
            {
                const float sumOldL = float(sharedDiff.oldL) / 1024.0f;
                const float sumNewL = float(sharedDiff.newL) / 1024.0f;
                float ratio = sumOldL > 0.05f ? sumNewL / sumOldL : 1.0f;
                ratio = clamp(ratio , MOX_MOSS_MIN_RATIO_W , MOX_MOSS_MAX_RATIO_W);
                // ratio = 1.0f;
                a.update(startSeed, ratio , radiance , 128.0f , randomValue , usedTemporalSeed , storeSeed);

                const uint32_t atlasIndex = atlasPixel.y * atlasSize.x + atlasPixel.x;
                MOSS::atlasBuffer[atlasIndex].baseRadiance = a.baseRadiance;
                MOSS::atlasBuffer[atlasIndex].accumulatedRadiance = a.accumulatedRadiance;
                MOSS::atlasBuffer[atlasIndex].seed = a.seed;
                InterlockedOr(MOSS::atlasBuffer[atlasIndex].visibleSky , a.visibleSky & (MOX_MOSS_NO_ACCUMULATION_BIT | MOX_MOSS_SETTED_BASE_BIT));

                MOSS::storeHistory(atlasIndex , a.getM());
            }
        }
    }

    return a;
}

int32_t getProbeSlot(const uint32_t probeIndex , const bool outOfRange)
{

    [branch] if(outOfRange)
    {
        return -1;
    }
    return MOSS::frustumBuffer[probeIndex];
}

[shader("compute")]
[numthreads( 64 , 1 , 1)] // is from frustum buffer 
void main(uint3 id : SV_DispatchThreadID , uint3 DTid : SV_GroupThreadID , uint linearThread : SV_GroupIndex)
{
    const bool outOfRange = MOSS::generalBuffer[0].frustumCount <= id.y;
    const int32_t probeSlot = getProbeSlot(id.y , outOfRange);
    const uint2 texel = uint2(linearThread % 8u , linearThread / 8u);
    uint32_t seed = initSeed(id.xy , generalBuffer.frameIndex);
    MOSS::TexelReservoir reservoir = readReservoir(seed , texel , probeSlot , outOfRange);
    sharedTexels[linearThread] = reservoir;

    GroupMemoryBarrierWithGroupSync();

    if(outOfRange || !reservoir.valid) return;

    if(reservoir.getM() >= 4.0f) return;

    const float3 N = reservoir.getNormal();
    float3 sum = 0.0f;
    float weightSum = 0.0f;

    for(int32_t y = -2 ; y <= 1 ; y++)
    for(int32_t x = -2 ; x <= 1 ; x++)
    {
        const int2 q = int2(texel) + int2(x , y);
        if(any(q < 0) || any(q >= int(MOX_MOSS_BASE_BUILD_SIZE))) continue;

        const MOSS::TexelReservoir neighbour = sharedTexels[q.y * MOX_MOSS_BASE_BUILD_SIZE + q.x];
        if(neighbour.valid == 0u) continue;

        reservoir.update(neighbour , N , sum , weightSum);
    }

    if(reservoir.applySpatial(sum , weightSum , rand(seed)))
    {
        const uint2 atlasPixel = uint2(probeSlot % probeCountPerRow , probeSlot / probeCountPerRow) * uint(MOX_MOSS_BASE_BUILD_SIZE) + texel;
        MOSS::atlasBuffer[atlasPixel.y * atlasSize.x + atlasPixel.x].accumulatedRadiance = reservoir.accumulatedRadiance;
    }
}
