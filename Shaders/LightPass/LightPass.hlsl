#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_ATMO_SCAT_INCLUDED 2
#include "../../include/moxSourceCluster/AtmoScat.hlsl"
#define MOX_TEXTURE_HUB_INCLUDED 3
#include "../../include/moxSourceCluster/TextureHub.hlsl"
#define MOX_LIGHT_HUB_INCLUDED 4
#include "../../include/moxSourceCluster/LightHub.hlsl"
#define MOX_CASCADE_SHADOW_INCLUDED 5
#include "../../include/moxSourceCluster/CascadeShadow.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

#define MOX_PIXEL_PER_STEP 4.0f
#define MOX_MAX_STEPS 32
#define MOX_MIN_STEPS 4
#define MOX_BIAS 0.01f
#define MOX_NEAR_W 0.05f
#ifndef MOX_TRACE_DEPTH_DEBUG
#define MOX_TRACE_DEPTH_DEBUG 0   // 1 : the diffuse image shows the difference of clip.w and depthImage ( see the end of main )
#endif
#define MOX_THICKNESS 0.1f
#define MOX_THICKNESS_PER_DEPTH 0.05f   // the tolerance of the disocclusion of the history ( hitRadiance , hitHDR )
#define MOX_RAY_THICKNESS_PER_DEPTH 0.005f   // the thickness of a ray : the base one + 0.5 % of the depth ( a thin object must not make a shadow of a meter )
#define MOX_RAY_START_PIXELS 2.0f   // the first pixels of a ray are skipped : the neighbours of the start belong to the same surface ( the self shadow on a wall that is seen at a grazing angle )
#define MOX_RAY_BIAS_PER_DEPTH 0.002f
#define MOX_RAY_MIN_DIFF_PER_DEPTH 0.002f   // the ray has to be behind the surface by this much , the depth of the same surface is not exact

float calcMultiScatterFactor(float3 F0 , float roughness){
    // average of the three channels, not their sum
    const float F0_avr = (F0.x + F0.y + F0.z) / 3.0f;
    const float Ess = MultiScatterRoughness.SampleLevel(txSampler , roughness, 0).x;
    return 1.0f + F0_avr * (1.0f / max(Ess , 0.001f) - 1.0f);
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

    // the start is moved along the normal , the farther the surface the more ( its depth is rougher )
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

    // the ray is covered to its END : the ray is short in the world ( the contact shadow ) , so when it is long on the screen ( the surface is near ) the stride grows instead of the ray being cut
    const float sStart = MOX_RAY_START_PIXELS / pixelLen;
    const float sEnd = 1.0f;
    if(sStart >= sEnd) return info;
    const int stepCount = clamp(int(ceil(pixelLen * (sEnd - sStart) / MOX_PIXEL_PER_STEP)) , MOX_MIN_STEPS , MOX_MAX_STEPS);

    const float jitter = randNoise();
    // the comparison is by the DISTANCE from the camera ( as in PE1 ) : the point of the ray against the point of the G buffer , no linear depth and no depth bias involved
    const float3 cameraPos = generalBuffer.playerPosition;
    float prevRayDistance = length(origin - cameraPos);

    const float invW0 = 1.0f / c0.w;
    const float invW1 = 1.0f / c1.w;

    [loop] for(int i = 0 ; i < stepCount ; i++)
    {
        const float s = sStart + (float(i) + jitter) / float(stepCount) * (sEnd - sStart);
        const float2 uv = lerp(uv0 , uv1 , s);
        const float rayDepth = 1.0f / lerp(invW0 , invW1 , s);
        // how much deeper the ray went since the last sample : a surface between the two samples is at most that far in front of the ray . without it a long stride of an oblique ray
        // jumps over the thin window of the thickness and the ray never hits anything
        // the point of the ray in the WORLD : s is linear in pixels , the world parameter t is found from w ( w is linear along the ray in the world )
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
            return prevDiffuseImage[prevPixel].xyz;
        }
    }

    return prevDiffuseImage[hitPixel].xyz;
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

float3 sampleIBL(const float3 N)
{
    return IBL.SampleLevel(txSampler , N , 0).xyz * sunBuffer.intensity;
}

float lightAttenuation(lg::LightSource light , float lightDistance){
    const float falloff = 1.0f / (1.0f + light.Linear * lightDistance + light.Quadratic * lightDistance * lightDistance);
    const float ratio = saturate(lightDistance / max(light.radius , 1e-4f));
    float window = saturate(1.0f - ratio * ratio * ratio * ratio);
    window *= window;
    return falloff * window;
}


static const float SUN_ANGULAR_RADIUS = 0.00465f;
static const float SUN_DISC_BRIGHTNESS = 100.0f;
static const float SUN_DISC_MAX = 60000.0f;

float3 sunTransmittanceToCamera(){
    const float u = skyBuffer.sunCosZenith * 0.5f + 0.5f;
    const float v = saturate(skyBuffer.cameraHeight / (ATMOSPHERE_RADIUS - PLANET_RADIUS));
    return txTransmissionLUT.SampleLevel(txSampler , float2(u , v) , 0).rgb;
}

static const float DIRECT_BLUR_DISTANCE = 1.5f;

float3 AddSunDisc(float3 skyColor , float3 rayDir){
    rayDir = normalize(rayDir);
    const float lightLength = length(sunBuffer.direction);
    if(lightLength < 1e-5f) return skyColor;
    const float3 toSun = -sunBuffer.direction / lightLength;

    // nothing under the horizon
    if(rayDir.y < 0.0f) return skyColor;

    // the angle of one pixel from the projection ( projOnly[1][1] is 1 / tan( fov / 2 ) )
    const float pixelAngle = 2.0f / (max(generalBuffer.projOnly[1][1] , 1e-3f) * float(max(generalBuffer.resolutionHeight , 1u)));
    const float cosAngle = dot(rayDir , toSun);
    if(cosAngle < cos(SUN_ANGULAR_RADIUS + pixelAngle)) return skyColor;

    const float angle = acos(clamp(cosAngle , -1.0f , 1.0f));
    const float coverage = saturate((SUN_ANGULAR_RADIUS + 0.5f * pixelAngle - angle) / pixelAngle);

    const float3 disc = min(sunBuffer.diffuse * SUN_DISC_BRIGHTNESS * sunTransmittanceToCamera() , float3(SUN_DISC_MAX , SUN_DISC_MAX , SUN_DISC_MAX));
    return skyColor + disc * coverage;
}

float3 randomInLightRadius(inout uint seed  , lg::LightSource light , const float3 L){
    const float u = rand(seed) , v = rand(seed);
    const float z = 1.0f - 2 * u;
    const float phi = 2.0f * PI * v;
    const float r = sqrt(saturate(1.0f - z * z));
    const float x = cos(phi) * r;
    const float y = sin(phi) * r;
    const float R = light.sourceRadius;
    float3 offset = R * float3(x ,y ,z);
    const float facing = dot(offset , L);
    if(facing > 0.0f) offset = -offset;
    return light.position + offset;
}

// sky visible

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


uint getCascadeIndex(const float3 P ) 
{

    const float3 toPlayer = generalBuffer.playerPosition - P;
    const float dist2 = dot(toPlayer , toPlayer);

    uint chosenIndex = 2; // since if the distance is too far , the index for cascade will be 2 as the max 

    [unroll]
    for( uint32_t i = 0 ; i < 3 ; i++)
    {   

        const CSM::CascadeInfo cas = cascadeInfos[i];
        const float cascadeDist2 = cas.distance * cas.distance;

        if(dist2 <= cascadeDist2) // if the distant**2 is bigger than the distance to player**2, then it is in the range of cascade N
        // otherwise it would continue to look until it satisfies the condition
        {
            chosenIndex = i;
            break;
        }
    }

    return chosenIndex;
}

// the contact shadow of a lamp : the screen space ray is SHORT , its length is a part of the reach of the lamp ( light.radius : how far it shines at all ) , not the whole way to the lamp ( the screen does not
// see behind the objects , and a screen space ray that is long in the world is cut off by the screen ) . the rest of the way is not checked : it is lit
//   LIGHT_CONTACT_FRACTION : the part of light.radius , LIGHT_CONTACT_MIN / MAX : the limits in meters
// the end is also moved away from the lamp by its radius + a margin : the lamp has a mesh ( the shade ) in the depth buffer , a ray that ends INSIDE of it would always hit it
static const float LIGHT_CONTACT_FRACTION = 0.1f;
static const float LIGHT_CONTACT_MIN = 0.5f;
static const float LIGHT_CONTACT_MAX = 5.0f;

float3 lightRayDestination(const float3 P , const float3 lightPos , const lg::LightSource light)
{
    const float3 toLight = lightPos - P;
    const float d = length(toLight);
    const float reach = max(d - (light.sourceRadius + 0.3f) , 0.0f);
    const float contact = clamp(light.radius * LIGHT_CONTACT_FRACTION , LIGHT_CONTACT_MIN , LIGHT_CONTACT_MAX);
    return P + toLight * (min(reach , contact) / max(d , 1e-4f));
}

// calculate shadow

float calculateShadow(inout uint seed , GeneralObjectInfo main , const lg::LightSource light , uint2 pixel , const float thickness)
{       

    const float3 randomPos = randomInLightRadius(seed , light , normalize(light.position - main.P));
    RayInfo info;

    info.Origin = main.P;
    info.Normal = main.N;
    info.Destination = lightRayDestination(main.P , randomPos , light);
    info.pixel = pixel;
    info.thickness = thickness;

    HitInfo hit = traceRay(info);
    return hit.didhit ? 0.0f : 1.0f;
}


// calculate sun shadow
float calculateSunShadow(const float3 P , const float bias)
{
    uint id = getCascadeIndex(P);

    const CSM::CascadeInfo cas = cascadeInfos[id];

    const float4 clipPos = mul(cas.model , float4(P , 1.0f));
    if(clipPos.w <= 0.0f) return 1.0f;

    const float depth = clipPos.z;
    const float2 uv = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;

    if(any(uv > 1.0f) || any(uv < 0.0f)) return true;

    const float rayDepth = cascadePool.SampleLevel(txSampler , float3(uv , float(id)) , 0 ).x;

    return (depth - bias < rayDepth) ? 1.0f : 0.0f;
}

float calculateSunShadow(const float3 P , const float3 N , const float3 L , const float bias)
{
    const uint id = getCascadeIndex(P);
    const CSM::CascadeInfo cas = cascadeInfos[id];

    const float texelWorld = 2.0f * cas.distance / float(MOX_CSM_RESOLUTION);
    const float NdotL = saturate(dot(N , L));
    const float3 offsetP = P + N * (texelWorld * (1.0f + 2.0f * (1.0f - NdotL)));

    const float4 clipPos = mul(cas.model , float4(offsetP , 1.0f));
    if(clipPos.w <= 0.0f) return 1.0f;

    const float depth = clipPos.z;
    if(depth > 1.0f) return 1.0f;   // behind the far plane of the cascade : nothing can cover it4к5апвап
    const float2 uv = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;
    if(any(uv > 1.0f) || any(uv < 0.0f)) return 1.0f;

    uint width , height , layers;
    cascadePool.GetDimensions(width , height , layers);

    const int2 center = int2(floor(uv * float2(width , height)));
    const int2 maxPixel = int2(width , height) - 1;

    float lit = 0.0f;
    [unroll]
    for(int y = -1 ; y <= 1 ; y++)
    {
        [unroll]
        for(int x = -1 ; x <= 1 ; x++)
        {
            const int2 pixel = clamp(center + int2(x , y) , int2(0 , 0) , maxPixel);
            const float rayDepth = cascadePool.Load(int4(pixel , id , 0)).x;
            lit += (depth - bias < rayDepth) ? 1.0f : 0.0f;
        }
    }

    return lit / 9.0f;
}

// ---------------------------------------------------------------- the helpers of the pass

static const float MOTION_TOLERANCE = 8.0f;
static const float LIGHT_SHADOW_THICKNESS = 0.2f;
// the bias of the depth of the cascade is in the units of the depth ( 0 .. 1 over height + distance meters ) : tune it by the eye
static const float SUN_SHADOW_BIAS = 0.0003f;
static const float SKY_SHADOW_BIAS = 0.0015f;

float calculateLightWindow(lg::LightSource light , float lightDistance)
{
    const float ratio = saturate(lightDistance / max(light.radius , 1e-4f));
    float window = saturate(1.0f - ratio * ratio * ratio * ratio);
    return window * window;
}

float3 sampleCone(const float3 axis , const float cosAlpha , inout uint seed){
    const float phi = 2.0f * PI * rand(seed);
    const float rand2 = rand(seed);

    const float cosTheta = lerp(cosAlpha , 1.0f , rand2);
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(axis , tangent , bitangent);
    return localDir.x * tangent + localDir.y * bitangent + localDir.z * axis;
}

float3 randomInSunRadius(inout uint seed  , SunSource light , const float3 L){
    const float u = rand(seed) , v = rand(seed);
    const float z = 1.0f - 2 * u;
    const float phi = 2.0f * PI * v;
    const float r = sqrt(saturate(1.0f - z * z));
    float3 offset = light.sourceRadius * float3(cos(phi) * r , sin(phi) * r , z);
    if(dot(offset , L) > 0.0f) offset = -offset;
    return normalize(normalize(L) + offset);
}

float2 skyMotionVector(const float3 dir , const uint2 pixel){
    const float2 size = float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);
    const float2 uv = (float2(pixel) + 0.5f) / size;
    const float4 clip = mul(generalBuffer.prevViewProj , float4(dir , 0.0f));
    if(clip.w <= 1e-6f) return float2(0.0f , 0.0f);
    float2 prevUV = (clip.xy / clip.w) * 0.5f + 0.5f;
    prevUV.y = 1.0f - prevUV.y;
    return prevUV - uv;
}

// the shadow of a point of a light ( a disk light ) : the screen space ray to it
float screenShadow(const GeneralObjectInfo main , const float3 lightPos , const lg::LightSource light , const uint2 pixel)
{
    RayInfo info;
    info.Origin = main.P;
    info.Normal = main.N;
    info.Destination = lightRayDestination(main.P , lightPos , light);
    info.pixel = pixel;
    info.thickness = LIGHT_SHADOW_THICKNESS;
    return traceRay(info).didhit ? 0.0f : 1.0f;
}

float skyVisibility(const float3 P , const float3 N , inout uint seed , out float3 dir)
{
    dir = sampleCone(float3(0.0f , 1.0f , 0.0f) , 0.5f , seed);
    [branch] if(!features.CSM) return 1.0f;   // the cascades are not drawn : nothing says that the point is covered
    return isSkyVisible(offsetRay(P , N , generalBuffer.playerPosition) , SKY_SHADOW_BIAS) ? 1.0f : 0.0f;
}

float3 hitHDR(const uint2 hitPixel)
{
    const float2 size = float2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);
    const float3 P = positionImage[hitPixel].xyz;
    const float4 clip = mul(generalBuffer.prevViewProj , float4(P , 1.0f));

    if(clip.w > 1e-4f)
    {
        float2 prevUV = (clip.xy / clip.w) * 0.5f + 0.5f;
        prevUV.y = 1.0f - prevUV.y;

        if(all(prevUV >= 0.0f) && all(prevUV < 1.0f))
        {
            const uint2 prevPixel = min(uint2(prevUV * size) , uint2(size) - 1u);
            if(abs(prevDepthImage[prevPixel] - clip.w) < MOX_THICKNESS_PER_DEPTH * clip.w + MOX_THICKNESS)
            {
                return prevHDRImage[prevPixel].xyz;
            }
        }
    }

    return prevHDRImage[hitPixel].xyz;
}

float3 reflectionTrace(uint2 pixel , GeneralObjectInfo main , out float dis, bool visibleLight)
{
    float3 L;
    float pdf;
    dis = 10.0f;   // an invalid sample of the lobe is not a hit at the surface

    sampleSpecularDirection(float2(randNoise() , randNoise()) , main.N , main.V , main.roughness , L , pdf);
    float3 result;

    const float maxD = 10.0f;
    if(pdf <= 0.0f || dot(main.N , L) <= 0.0f) return 0.0f;
    const float3 destination = maxD * L + main.P;
    
    RayInfo ray;

    ray.Origin = main.P;
    ray.Normal = main.N;
    ray.Destination = destination;
    ray.thickness = 0.1f;
    ray.pixel = pixel;

    HitInfo hit = traceRay(ray);

    if(hit.didhit)
    {
        dis = hit.distance;
        result = hitHDR(hit.pixel);
    }
    else
    {
        dis = 10000.0f;
        result = visibleLight ? sampleIBL(L) : 0.0f;
    }

    const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f) , main.albedo , main.metallic);
    const float NdotV = saturate(dot(main.N , main.V));
    result *= F_fresnel(F0 , NdotV);

    if(any(isnan(result)) || any(isinf(result))) result = 0.0f;
    return result;
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint2 pixel = id.xy;
    const uint2 size = uint2(generalBuffer.resolutionWidth , generalBuffer.resolutionHeight);
    if(any(pixel >= size)) return;

    const float2 uv = (float2(pixel) + 0.5f) / float2(size);

    uint seed = initSeed(pixel , generalBuffer.frameIndex);
    initNoise(pixel , generalBuffer.frameIndex);

    float3 outDiffuse = 0.0f;
    float3 outSpecular = 0.0f;
    float outShadow = 1.0f;
    float outDiffuseDistance = 10000.0f;
    float outSpecularDistance = 10000.0f;
    float2 outMotion = 0.0f;
    float3 outView = 0.0f;
    float outPixelType = SKYBOX_PIXEL;

    if(pixelCheck[pixel] != COLOR_PIXEL)
    {
        float2 ndc = uv * 2.0f - 1.0f;
        ndc.y = -ndc.y;

        const float4 pos = mul(generalBuffer.inverseProj , float4(ndc , 1.0f , 1.0f));
        const float3 worldDir = normalize(mul((float3x3)generalBuffer.inverseView , pos.xyz).xyz);
        const float3 color = skybox.SampleLevel(txSampler , worldDir , 0).xyz;

        outDiffuse = AddSunDisc(color , worldDir);
        outMotion = skyMotionVector(worldDir , pixel);
        outView = worldDir;
    }
    else
    {
        const GeneralObjectInfo info = infoFromGBuffer(pixel);

        float3 totalDiffuse = 0.0f;
        float3 totalSpecular = 0.0f;
        float sunShadow = 1.0f;
        float lightShadow = 1.0f;
        float sunLuminance = 0.0f;
        float lightLuminance = 0.0f;

        const float indirectHit = indirectDistance[directToIndirectPixel(pixel)];

        float4 clipPos = mul(generalBuffer.prevViewProj , float4(info.P , 1.0f));
        const float3 prevNdc = clipPos.xyz / clipPos.w;
        float2 prevUV = prevNdc.xy * 0.5f + 0.5f;
        prevUV.y = 1.0f - prevUV.y;
        const bool validUV = (prevUV.x >= 0.0f && prevUV.x <= 1.0f && prevUV.y >= 0.0f && prevUV.y <= 1.0f);
        const uint2 prevPixel = min(uint2(max(prevUV * float2(size) , 0.0f)) , size - 1u);

        const float2 motion = prevUV - uv;
        const float motionDist = length(motion * float2(size));
        const float motionW = smoothstep(0.0f , MOTION_TOLERANCE , motionDist);

        uint tileLightCount , tileLightOffset;
        findLightIndices(pixel , tileLightOffset , tileLightCount);

        const bool needSpecular = isSpecularMode(info.roughness , info.metallic);
        const float objectAmbient = pow(objectAOImage[pixel].x , features.AO_intens);
        float3 skyDir;
        const float skyVis = skyVisibility(info.P , info.N , seed , skyDir);

        float3 reflectedSpecular = 0.0f;
        // 0 would tell the denoiser that the specular hit is at the surface ( the strongest blur ) : the pixels without a reflection have the distance of the indirect light
        float reflectionDistance = indirectHit * 1.5f;
        if(needSpecular)
        {
            reflectedSpecular = reflectionTrace(id.xy , info , reflectionDistance , skyVis > 0.0f);
        }


        [branch] if(sunBuffer.intensity > 0.0f)
        {
            const float3 L = randomInSunRadius(seed , sunBuffer , -sunBuffer.direction);
            const float sunNdotL = saturate(dot(info.N , L));
            float3 diffuse = 0.0f;
            float3 specular = 0.0f;

            sunLuminance = luminance(sunBuffer.diffuse) * smoothstep(0.0f , 0.7f , dot(L , info.N)) * skyVis;
            computeLight(info , L , diffuse , specular);

            if(sunNdotL > 0.0f)
            {
                sunShadow = features.CSM ? calculateSunShadow(info.P , info.N , L , SUN_SHADOW_BIAS) : 1.0f;
            }
            else sunShadow = 0.0f;

            totalDiffuse += diffuse * sunBuffer.diffuse * sunNdotL * sunShadow;
            totalSpecular += specular * sunBuffer.diffuse * sunNdotL * sunShadow;
        }
        else sunShadow = 1.0f;

        if(skyVis > 0.0f)
        {
            const float skyNdotL = saturate(dot(skyDir , info.N)) * skyVis;
            float3 skyDiffuse , skySpecular;
            computeLight(info , skyDir , skyDiffuse , skySpecular);   // the BRDF : the colour of the sky is not in it
            const float3 skyColor = IBL.SampleLevel(txSampler , skyDir , 0).xyz * MOX_AMBIENT_IBL_MULTIPLIER;
            totalDiffuse += skyDiffuse * skyColor * skyNdotL;
            totalSpecular += skySpecular * skyColor * skyNdotL;
        }

        if(tileLightCount > 0)
        {
            float3 totalLightSpecular = 0.0f;
            float3 totalLightDiffuse = 0.0f;

            float weightSum = 0.0f;
            float visibleSum = 0.0f;

            [loop]
            for(uint i = 0 ; i < tileLightCount ; i++)
            {
                const uint lightID = tileLightIndices[i + tileLightOffset];
                const lg::LightSource light = lightBuffer[lightID];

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

                    float3 L = lightPos - info.P;
                    const float d = length(L);
                    L = normalize(L);

                    float3 diffuse , specular;
                    computeLight(info , L , diffuse , specular);

                    const float NdotL = saturate(dot(info.N , L));
                    const float DdotL = saturate(dot(-L , light.direction));
                    const float window = calculateLightWindow(light , d);

                    const float reach = lightShadowReach(d , light.radius , features.lightShadowFade);
                    const float falloff = 1.0f / (1.0f + light.Linear * d + light.Quadratic * d * d);
                    const float weight = luminance(light.diffuse) * falloff * NdotL * reach;
                    if(reach <= 0.0f || weight <= 0.0f || NdotL <= 0.0f) continue;

                    float shadow = screenShadow(info , lightPos , light , pixel);
                    const float emissionSHadow = shadow;
                    shadow = lerp(1.0f , shadow , reach);

                    const float3 emission = light.diffuse * emissionSHadow * DdotL * NdotL * window / max(pdf_A * d * d , 0.0001f);

                    weightSum += weight;
                    visibleSum += weight * shadow;
                    lightLuminance += weight;

                    totalLightDiffuse += diffuse * emission;
                    totalLightSpecular += specular * emission;
                }
                else
                {
                    const float3 lightPos = randomInLightRadius(seed , light , normalize(light.position - info.P));
                    float3 L = lightPos - info.P;
                    const float d = length(L);
                    L = normalize(L);

                    const float NdotL = saturate(dot(info.N , L));
                    const float reach = lightShadowReach(d , light.radius , features.lightShadowFade);
                    const float falloff = 1.0f / (1.0f + light.Linear * d + light.Quadratic * d * d);
                    const float weight = luminance(light.diffuse) * falloff * NdotL * reach;
                    if(reach <= 0.0f || weight <= 0.0f || NdotL <= 0.0f) continue;

                    float3 diffuse , specular;
                    computeLight(info , L , diffuse , specular);

                    float shadow = calculateShadow(seed , info , light , pixel , LIGHT_SHADOW_THICKNESS);
                    const float emissionSHadow = shadow;
                    shadow = lerp(1.0f , shadow , reach);

                    const float3 emission = light.diffuse * lightAttenuation(light , d) * NdotL * emissionSHadow;

                    weightSum += weight;
                    visibleSum += weight * shadow;
                    lightLuminance += weight;

                    totalLightDiffuse += diffuse * emission;
                    totalLightSpecular += specular * emission;
                }
            }

            if(weightSum > 0.0f) lightShadow = visibleSum / weightSum;

            totalDiffuse += totalLightDiffuse;
            totalSpecular += totalLightSpecular;
        }
        else lightShadow = 1.0f;

        const float totalWeight = sunLuminance + lightLuminance;
        float totalShadow = (totalWeight > 1e-6f) ? (sunLuminance * sunShadow + lightLuminance * lightShadow) / totalWeight : 1.0f;

        if(validUV)
        {
            // fShadowImage is the picture of the PREVIOUS frame after the bilateral filter ( it is written at the end of the frame , so here it is the old one ) . it can hold a garbage on the first frames : only a finite value is a history
            const float prevShadowData = fShadowImage[prevPixel];
            const bool prevValid = isfinite(prevShadowData);
            const float prevShadow = prevValid ? saturate(prevShadowData) : totalShadow;
            // the counter of ReBLUR is 0 on the sky , on the new pixels and on the first frames : 1 / 0 = inf , and an inf or a NaN in the history is spread by the filter over the whole screen as black squares
            const float count = max(float(diffuseHistoryImage[prevPixel].r) , 1.0f);
            const float baseAlpha = 1.0f / count;
            totalShadow = prevValid ? lerp(prevShadow , totalShadow , baseAlpha) : totalShadow;
        }

        const float3 albedoSafe = max(info.albedo , 0.02f);

        outDiffuse = (totalDiffuse * objectAmbient) / albedoSafe;
        outSpecular = totalSpecular * objectAmbient + reflectedSpecular;
        outShadow = totalShadow;
        outDiffuseDistance = indirectHit;
        outSpecularDistance = min(reflectionDistance , 10000.0f);
        outMotion = motion;
        outView = info.V;
        outPixelType = COLOR_PIXEL;

#if MOX_TRACE_DEPTH_DEBUG
        // THE TEST of the units of the depth : clip.w of the point against depthImage of its pixel . they have to be the same ( meters ) : the difference is the error of the comparison in traceRay
        //   black = the same , the colour = the difference ( red : 1 cm .. , it is multiplied by 100 ) . if the picture is not black the two depths are NOT in the same units
        const float rayDepthOfPixel = mul(generalBuffer.viewProj , float4(info.P , 1.0f)).w;
        const float depthError = abs(rayDepthOfPixel - depthImage[pixel].x);
        outDiffuse = float3(depthError * 100.0f , rayDepthOfPixel * 0.01f , depthImage[pixel].x * 0.01f);
#endif
    }

    diffuseImage[pixel] = float4(outDiffuse , 1.0f);
    diffuseDistance[pixel] = outDiffuseDistance;
    specularImage[pixel] = float4(outSpecular , 1.0f);
    specularDistance[pixel] = outSpecularDistance;
    shadowImage[pixel] = outShadow;
    viewImage[pixel] = float4(outView , 1.0f);
    motionVector[pixel] = outMotion;
    pixelCheck[pixel] = outPixelType;
}
