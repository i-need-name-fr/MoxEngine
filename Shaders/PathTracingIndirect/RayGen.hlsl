// ReSTIR PT of the INDIRECT light : its own pass ( ray tracing pipeline , the recursion of the secondary bounces needs it ) with its own resolution ( see IndirectPixels.hlsl ) .
// the hit and the miss shaders of the pipeline are the ones of Shaders/PathTracing , the sbt is the same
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
#define MOX_NRC_INCLUDED 7
#include "../../include/AI/CoopVec.hlsl"
#include "../../include/AI/NRC/NRC.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"
#define MOX_JDU_INCLUDED 8
#include "../../include/AI/JDU/JDU.hlsl"
#define MOX_RSP_INCLUDED 9
#include "../../include/moxSourceCluster/RSP.hlsl"
#define MOX_LICHEN_INCLUDED 10
#include "../../include/moxSourceCluster/Lichen.hlsl"
#define MOX_MOSS_INCLUDED 11
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/MOSSScreen.hlsl"


#define RT_SHADOW_MISS 0
#define RT_SHADOW_HIT 0
#define RT_GI_HIT 1
#define RT_GI_MISS 1
#define RT_REFLECTION_HIT 2
#define RT_REFLECTION_MISS 2
#define RT_SECONDARY_BOUNCE_HIT 3
#define RT_SECONDARY_BOUNCE_MISS 3


struct [raypayload] ShadowRayPayLoad{
    bool inShadow : read(closesthit , miss, caller) : write(closesthit , miss , caller);
    float depth : read(closesthit , miss, caller) : write(closesthit , miss , caller);
};

struct [raypayload] HitRayPayLoad{
    bool   didHit : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    float3 worldPos : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    float3 normal : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    float3 albedo : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    float  roughness : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    float  metallic : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    // the LUT index of the surface that the ray starts from : the caller writes it , the closesthit compares it with the one of the hit
    uint   LUT_index : write(caller,closesthit , miss) : read(caller,closesthit , miss);
    // true if the hit has the same LUT_index as the caller ( the closesthit writes it , the miss writes false )
    bool   sameLUT : write(caller,closesthit , miss) : read(caller,closesthit , miss);
};

struct [raypayload] RayPayLoad_primary_
{
    uint seed : write(caller , closesthit , miss) : read(caller , closesthit , miss);
};

struct [raypayload] RayPayLoad_secondary_
{
    float3 throughput : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    float3 accumulatedColor : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    float3 hitPoint : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    float3 normal : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    float hitDistance : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    uint depth : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    uint seed : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    bool firstBounce : write(caller , closesthit , miss) : read(caller , closesthit , miss);
    bool didHit  : write(caller , closesthit , miss) : read(caller , closesthit , miss);
}; 

typedef RayPayLoad_secondary_ RayPayLoadSecondary;


// the ray of the visibility ( ReSTIR PT temporal reuse )
float calcMultiScatterFactor(float3 F0 , float roughness){
    // average of the three channels, not their sum
    const float F0_avr = (F0.x + F0.y + F0.z) / 3.0f;
    const float Ess = MultiScatterRoughness.SampleLevel(txSampler , roughness, 0).x;
    return 1.0f + F0_avr * (1.0f / max(Ess , 0.001f) - 1.0f);
}

// shadow calc
float calculateShadows(float3 position , float3 direction , float maxDistance){
    RayDesc ray;
    ray.Origin = position;
    ray.Direction = direction;
    ray.TMax = maxDistance;
    ray.TMin = 0.001f;

    ShadowRayPayLoad shadow;
    shadow.inShadow = true;
    shadow.depth = maxDistance;
    TraceRay(TLAS, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH , 0x01 , RT_SHADOW_HIT , 0 , RT_SHADOW_MISS , ray, shadow);
    const float data = (shadow.inShadow )? 0.0f  : 1.0f;
    return data;
}

float3 stretchView(const float3 V , const float a){
    return normalize(float3(a  * V.x , V.y * a , V.z));
}

float3 sampleHemisphere(const float2 Xi){
    const float r = Xi.y;
    const float phi = 2.0f * PI * Xi.x;
    const float R = sqrt(r);
    const float t1 = cos(phi) * R;
    const float t2 = sin(phi) * R;
    const float z=  sqrt(1.0f - r);
    return float3(t1 , t2 , z);
}

float3 sampleVNDF(float2 Xi , float3 V , float roughness){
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
    const float z=  sqrt(max(0.0f , 1.0f - t1 * t1 - t2 * t2));
    const float3 Nh = t1 * T1 + t2 * T2 + z * Vh;
    return normalize(float3(alpha * Nh.x , alpha * Nh.y , max(0.0f , Nh.z)));
}

float D_GGX_exact(float NdotH , float roughness){
    const float a = roughness * roughness;
    const float a2 = a * a;
    const float denum = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    return a2 / max(denum * denum * PI , 1e-20f);
}

float G1_smithGGX(float NdotV , float alpha){
    const float a2 = alpha * alpha;
    return 2.0f * NdotV / (NdotV + sqrt(a2 + (1.0f - a2) * NdotV * NdotV));
}

float pdfVNDF(float3 N , float3 V , float3 L , float roughness){
    const float NdotV = dot(N , V);
    const float NdotL = dot(N , L);
    if(NdotV <= 0.0f || NdotL <= 0.0f) return 0.0f;

    const float3 H = normalize(V + L);
    const float NdotH = dot(N , H);
    const float alpha = roughness * roughness;
    const float safeNdotV = max(NdotV , 1e-4f);
    return G1_smithGGX(safeNdotV , alpha) * D_GGX_exact(NdotH , roughness) / (4.0f * safeNdotV);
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

void sampleDiffuseDirection(const float2 Xi , const float3 N , out float3 L , out float pdf){
    float3 T , B;
    buildONB(N , T , B);
    const float3 local = sampleHemisphere(Xi);
    L = normalize(local.x * T + local.y * B + local.z * N);
    pdf = max(dot(N , L) , 0.0f) / PI;
}

void sampleSpecularDirection(const float2 Xi , const float3 N , const float3 V , const float roughness , out float3 L , out float pdf){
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
    // pdfVNDF works in any space as long as N , V and L are in the same one : the tangent one here ( it is 0 for L under the surface )
    pdf = pdfVNDF(float3(0.0f , 0.0f , 1.0f) , Vlocal , Llocal , roughness);
}

float3 evalFcos(const GeneralObjectInfo info , const bool specularMode , const float3 L){
    if(specularMode){
        const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f) , info.albedo , info.metallic);
        return evalBRDF(info.N , info.V , L , info.roughness , F0) * calcMultiScatterFactor(F0 , info.roughness);
    }
    return evalDiffuse(info.albedo , info.N , L , info.metallic);
}

RayPayLoadSecondary makeBounce(const uint seed)
{
    RayPayLoadSecondary bounce = (RayPayLoadSecondary)0;
    bounce.throughput = 1.0f;
    bounce.accumulatedColor = 0.0f;
    bounce.hitDistance = 0.0f;
    bounce.firstBounce = true;
    bounce.depth = 1u;
    bounce.seed = seed;
    return bounce;
}



namespace ReSTIRPT
{
    float3 shiftedDirection(const ReservoirPT r , const float3 P)
    {
        return (r.normal.w == MOX_RESTIR_PT_HIT_COMMITTED) ? normalize(r.position - P) : r.nextDir;
    }

    float targetFunction(const ReservoirPT r , GeneralObjectInfo info , const float3 L)
    {
        float3 fcos;
        if(isSpecularMode(info.roughness , info.metallic))
        {
            const float3 F0 = lerp(0.04 , info.albedo , info.metallic);
            fcos = evalBRDF(info.N , info.V , L , info.roughness , F0);
        }
        else
        {
            fcos = evalDiffuse(info.albedo , info.N , L , info.metallic);
        }
        static const float PT_TARGET_MAX_CHANNEL = 1.0f;
        const float3 v = r.radiance * fcos;
        return (PT_TARGET_MAX_CHANNEL > 0.5f) ? max(v.x , max(v.y , v.z)) : luminance(v);
    }

    // the same , the direction is the one from x1 of info to x2 of the sample ( the shift )
    float targetFunction(const ReservoirPT r , GeneralObjectInfo info)
    {
        return targetFunction(r , info , shiftedDirection(r , info.P));
    }

    // prevDirectCoord : a pixel of the G buffer of the last frame ( the full resolution )
    GeneralObjectInfo readPrevBuffer(const GeneralObjectInfo current , const uint2 prevDirectCoord)
    {
        GeneralObjectInfo infoB = current;
        infoB.P = prevPositionImage[prevDirectCoord].xyz;
        infoB.N = prevNormalImage[prevDirectCoord].xyz;
        return infoB;
    }

    ReservoirPT generateCandidate(GeneralObjectInfo info , inout uint seed)
    {
        ReservoirPT r = (ReservoirPT)0;
        
        float pdf = 0.0f;
        float3 L = 0.0f;
        float3 fcos = 0.0f;

        r.normal.w = MOX_RESTIR_PT_NON_HIT_COMMITTED;

        const bool spec = isSpecularMode(info.roughness , info.metallic);

        [branch] if(features.RSP && features.RSPPT && !spec)
        {
            sampleDiffuseDirection(float2(randNoise() , randNoise()) , info.N , L , pdf);
            if(pdf <= 0.0f)
            {
                r.hD = 990ul;
                return r;
            }

            float distance;
            r.radiance = RSP::askRSP(L , info.P , info.N , distance);
            r.hD = min(990.0f , distance);
            r.position = info.P + L * distance;
            r.normal.xyz = -L;
        }
        else [branch] if(!spec)
        {
            sampleDiffuseDirection(float2(randNoise() , randNoise()), info.N , L , pdf);
            if(pdf > 0.0f)
            {
                RayDesc ray;
                ray.Origin = offsetRay(info.P , info.N , generalBuffer.playerPosition);
                ray.Direction = L;
                ray.TMax = 1000.0f;
                ray.TMin = 0.001f;
                RayPayLoadSecondary bounce = makeBounce(seed);
                TraceRay(TLAS , RAY_FLAG_NONE , 0x01 , RT_SECONDARY_BOUNCE_HIT , 0 , RT_SECONDARY_BOUNCE_MISS , ray , bounce);
                fcos = evalDiffuse(info.albedo, info.N , L , info.metallic);
                r.radiance = bounce.accumulatedColor;
                r.hD = min(990.0f , bounce.hitDistance);
                r.normal.w = (bounce.didHit ? MOX_RESTIR_PT_HIT_COMMITTED : MOX_RESTIR_PT_NON_HIT_COMMITTED);
                r.normal.xyz = bounce.normal.xyz;
                r.position = bounce.hitPoint;
            }
            else
            {
                r.radiance = 0.0f;
                r.hD = 999.0f;
            }
            if(pdf <= 0.0f) return r;
        }
        else
        {
            sampleSpecularDirection( float2(randNoise() , randNoise()) ,info.N , info.V , info.roughness , L ,pdf);
            if(pdf > 0.0f)
            {
                float3 F0 = lerp(0.04 , info.albedo , info.metallic);
                RayDesc ray;
                ray.Origin = offsetRay(info.P , info.N , generalBuffer.playerPosition);
                ray.Direction = L;
                ray.TMax = 1000.0f;
                ray.TMin = 0.001f;
                RayPayLoadSecondary bounce = makeBounce(seed);
                TraceRay(TLAS , RAY_FLAG_NONE , 0x01 , RT_SECONDARY_BOUNCE_HIT , 0 , RT_SECONDARY_BOUNCE_MISS , ray , bounce);
                fcos = evalBRDF(info.N , info.V , L , info.roughness , F0);
                r.radiance = bounce.accumulatedColor;
                r.hD = min(990ul , bounce.hitDistance);
                r.normal.w = (bounce.didHit ? MOX_RESTIR_PT_HIT_COMMITTED : MOX_RESTIR_PT_NON_HIT_COMMITTED);
                r.normal.xyz = bounce.normal.xyz;
                r.position = bounce.hitPoint;
            }
            else
            {
                r.radiance = 0.0f;
                r.hD = 990ul;
            }
            if(pdf <= 0.0f) return r;

        }

        r.nextDir = L;
        r.M = 1ul;
        float  p_hat = targetFunction(r , info);
        r.weightSum = p_hat / pdf;
        r.W = 1.0f / pdf;    

        return r;
    }

    // the reuse : spatial and temporal accumulation with update2
    float shiftJacobian(const float3 Q , const float3 Q_normal , const float3 nP , const float3 P)
    {
        const float3 dirFromQ = Q - nP;
        const float distN = length(dirFromQ);
        const float cosN = abs(dot(normalize(-dirFromQ) , Q_normal));
        const float3 dirFromMine = Q - P;
        const float distMine = length(dirFromMine);
        const float cosMine = abs(dot(normalize(-dirFromMine) , Q_normal));
        return (cosMine * distN * distN) / max(cosN * distMine * distMine , 1e-20);
    }

    // moves the sample of another pixel ( its x1 is nP ) to our x1 . false : the move is too big , the sample is not taken
    bool shiftSample(inout ReservoirPT s , const float3 nP , const float3 P , out float jacobian)
    {
        jacobian = 1.0f;
        // a miss is only a direction : nothing changes
        if(s.normal.w != MOX_RESTIR_PT_HIT_COMMITTED) return all(isfinite(s.radiance));

        static const float JACOBIAN_MIN = 0.25f;
        static const float JACOBIAN_MAX = 4.0f;
        jacobian = shiftJacobian(s.position , s.normal.xyz , nP , P);
        if(!(jacobian >= JACOBIAN_MIN && jacobian <= JACOBIAN_MAX)) return false;

        const float3 newDir = normalize(s.position - P);
        s.radiance *= saturate(dot(newDir , normalize(s.position - nP)));
        s.nextDir = newDir;
        return all(isfinite(s.radiance));
    }

    float spatialRadius(const float viewDist)
    {
#if MOX_RESTIR_DISTANCE_RADIUS == 1
        return min(MOX_RESTIR_DISTANCE_BASE_RADIUS * (1.0f + log(max(viewDist , 1.0f))) , MOX_RESTIR_DISTANCE_MAX_RADIUS);
#else
        return MOX_RESTIR_RADIUS;
#endif
    }

    bool checkNeighbour(const GeneralObjectInfo main , const GeneralObjectInfo neighbour , const float4 neighbourPosition)
    {
        if(neighbourPosition.w == 0.0f) return false;
        const float viewDist = length(main.P - generalBuffer.playerPosition);
#if MOX_RESTIR_DISTANCE_RADIUS == 1
        const float farT = saturate((viewDist - 5.0f) / 45.0f);
        if(dot(neighbour.N , main.N) < lerp(0.8f , 0.6f , farT)) return false;
        const float tolerance = max(0.1f , lerp(0.03f , 0.08f , farT) * viewDist);
#else
        if(dot(neighbour.N , main.N) < 0.8f) return false;
        const float tolerance = max(0.1f , 0.03f * viewDist);
#endif
        return abs(dot(main.P - neighbour.P , neighbour.N)) <= tolerance;
    }

    void processSpatial(inout uint seed , inout ReservoirPT a , GeneralObjectInfo main , const uint2 prevPixel , const bool noHistory)
    {
        // for the diffuse lobe only ( a reflection of a neighbour would blur ours )
        if(isSpecularMode(main.roughness , main.metallic)) return;

        const uint2 iSize = indirectSize();

        ReservoirPT start = a;
        start.weightSum = targetFunction(start , main);

        const float radius = spatialRadius(length(main.P - generalBuffer.playerPosition)) * (noHistory ? MOX_RESTIR_NO_HISTORY_RADIUS : 1.0f);
        const uint count = noHistory ? MOX_RESTIR_SPATIAL_NO_HISTORY : MOX_RESTIR_SPATIAL;

        uint found = 0u;

        [loop] for(uint i = 0 ; i < count ; i++)
        {
            const uint id = uint(rand(seed) * 100.0f);
            float2 offset = PoissonDisk[id] * radius;
            const float angle = rand(seed) * 2 * PI;
            const float2 rot = float2(cos(angle) , sin(angle));
            offset = float2(offset.x * rot.x - offset.y * rot.y , offset.x * rot.y + offset.y * rot.x);
            const int2 delta = int2(round(offset));
            if(!noHistory && all(delta == 0)) continue;   // the pixel itself is the temporal candidate
            const int2 pixel = delta + int2(prevPixel);

            if(any(pixel >= int2(iSize)) || any(pixel < 0)) continue;

            ReservoirPT neighbour = prevReSTIRPTBuffer[bufferIndex(pixel , iSize.x , iSize.y)];
            if(neighbour.M == 0u) continue;
            neighbour.M = min(neighbour.M , MOX_RESTIR_SPATIAL_M_CAP);
            const uint2 directPixel = prevDirectPixelOf(pixel);

            if(pixelCheck[directPixel] != COLOR_PIXEL) continue;

            const GeneralObjectInfo prev = readPrevBuffer(main , directPixel);
            if(!checkNeighbour(main , prev , prevPositionImage[directPixel])) continue;

            float jacobian;
            if(!shiftSample(neighbour , prev.P , main.P , jacobian)) continue;

            const float w_p = targetFunction(neighbour , main) * jacobian;
            start.update2(neighbour , w_p , 1.0f , rand(seed));
            found++;
        }

        // the same as in the RSP of Ray Tracing : no history and not one neighbour of the last frame , the world cache answers instead of them
        // with NRC its answer replaces the reservoir completely
        const bool useCache = noHistory && found == 0u && features.RSP && features.RSPPT;
        if(useCache && features.NRC)
        {
            const float3 cached = AI::NRC::askNRC(main.P , main.N);
            if(all(isfinite(cached)))
            {
                if(dot(main.N , start.nextDir) <= 0.0f) start.nextDir = main.N;
                start.normal = float4(0.0f , 0.0f , 0.0f , MOX_RESTIR_PT_NON_HIT_COMMITTED);
                start.radiance = cached;
                start.M = MOX_RESTIR_SPATIAL_M_CAP;
            }
        }
        else if(useCache)
        {
            [loop] for(uint i = 0 ; i < MOX_RESTIR_SPATIAL ; i++)
            {
                float pdf;
                float3 L;
                sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , main.N , L , pdf);
                float3 lichen = 0.0f;
                if(features.useLichen) lichen = Lichen::askLichen(main.P , main.N , generalBuffer.playerPosition , L);
                if(!any(lichen > 0.0f)) continue;

                ReservoirPT cached = (ReservoirPT)0;
                cached.nextDir = L;
                cached.normal.w = MOX_RESTIR_PT_NON_HIT_COMMITTED;
                cached.radiance = lichen;
                cached.hD = a.hD;
                cached.M = MOX_RESTIR_SPATIAL_M_CAP;
                if(any(!isfinite(cached.radiance))) continue;

                const float w = targetFunction(cached , main);
                if(w <= 0.0f) continue;
                start.update2(cached , w , 1.0f , rand(seed));
            }
        }

        a = start;
    }

    static const float MOTION_TOLERANCE = 8.0f;

    ReservoirPT temporalReuse(inout uint seed , ReservoirPT current , const uint2 prevIndirectCoord , const uint2 prevDirectCoord , GeneralObjectInfo info , const float motionW)
    {
        const uint2 iSize = indirectSize();
        ReservoirPT p = prevReSTIRPTBuffer[bufferIndex(prevIndirectCoord , iSize.x , iSize.y)];
        if(p.M == 0u) return current;

        const uint M_CAP = 10u;
        p.M = min(p.M , M_CAP * max(current.M , 1u));

        float jacobian;
        if(!shiftSample(p , prevPositionImage[prevDirectCoord].xyz , info.P , jacobian)) return current;

        const float w_c = targetFunction(current , info);
        const float w_p = targetFunction(p , info) * jacobian;

        ReservoirPT r = (ReservoirPT)0;
        r.update2(current , w_c , 1.0f , rand(seed));
        r.update2(p , w_p , 0.5f , rand(seed));

        if(!all(isfinite(r.radiance))) return current;
        return r;
    }
}

bool checkDisocclusion(uint2 pixel , uint2 prevPixel){

    const float3 centerPosition = positionImage[pixel].xyz;
    const float3 centerNormal = normalImage[pixel].xyz;

    const float4 prevPositionSample = prevPositionImage[prevPixel];
    const float3 nNormal = prevNormalImage[prevPixel].xyz;   

    // w == 0 marks a sky texel written by the miss shader
    if(prevPositionSample.w == 0.0f) return false;

    const float positionDiff = length(centerPosition - prevPositionSample.xyz);
    if(positionDiff > historyPositionTolerance(centerPosition)) return false;

    const float normalDot = dot(centerNormal , nNormal);
    if(normalDot < 0.9f) return false;
    
    return true;
}

GeneralObjectInfo infoFromGBuffer(uint2 directPixel)
{
    GeneralObjectInfo info = (GeneralObjectInfo)0;
    info.P = positionImage[directPixel].xyz;
    info.LUT_index = uint(max(positionImage[directPixel].a , 1.0f)) - 1u;
    info.N = normalImage[directPixel].xyz;
    info.V = normalize(generalBuffer.playerPosition - info.P);
    info.albedo = albedoImage[directPixel].xyz;
    info.roughness = roughnessImage[directPixel];
    info.metallic = metallicImage[directPixel];
    return info;
}

[shader("raygeneration")]
void main()
{
    const uint2 indirectPixel = DispatchRaysIndex().xy;
    const uint2 iSize = indirectSize();
    if(any(indirectPixel >= iSize)) return;

    uint seed = initSeed(indirectPixel , generalBuffer.frameIndex);
    initNoise(indirectPixel , generalBuffer.frameIndex);
    const uint2 directPixel = indirectToDirectPixel(indirectPixel , indirectJitter(indirectPixel , generalBuffer.frameIndex));
    GeneralObjectInfo info = (GeneralObjectInfo)0;
    float3 totalIndirect = 0.0f;
    float dHit = 10000.0f;
    ReservoirPT pt = (ReservoirPT)0;
    MOSS::ScreenReservoir moss = (MOSS::ScreenReservoir)0;
    const bool useMOSS = features.MOSS || features.MOSSPT;

    // not a pixel of a surface ( the sky ) : there is no indirect result to calculate
    if(pixelCheck[directPixel] == COLOR_PIXEL)
    {
        dHit = 0.0f;
        info = infoFromGBuffer(directPixel);

        [branch] if(useMOSS)
        {
            moss = MOSS::newSample(seed , info.P , info.N);
            const MOSS::ScreenHistory history = MOSS::temporalStage(seed , moss , info.P , info.N , indirectPixel);
            MOSS::spatialReuse(seed , moss , info.P , info.N , history);
            totalIndirect = MOSS::resolve(moss) * info.albedo * (1.0f - info.metallic);
            dHit = 10.0f;
        }
        else [branch] if(features.PT)
        {
            pt = ReSTIRPT::generateCandidate(info , seed);
            bool spatialDone = false;
            uint2 spatialCenter = indirectPixel;

            const float4 clipPos = mul(generalBuffer.prevViewProj , float4(info.P , 1.0f));
            if(clipPos.w > 0.0f)
            {
                float2 prevUV = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;
                prevUV.y = 1.0f - prevUV.y;
                const bool validUV = (prevUV.x >= 0.0f && prevUV.x < 1.0f && prevUV.y >= 0.0f && prevUV.y < 1.0f);
                spatialCenter = uvToIndirectPixel(clamp(prevUV , 0.0f , 0.9999f));
                if(validUV)
                {
                    const uint2 prevIndirect = uvToIndirectPixel(prevUV);
                    const uint2 prevDirect = prevDirectPixelOf(prevIndirect);
                    if(checkDisocclusion(directPixel , prevDirect))
                    {
                        const float2 dSize = float2(directSize());
                        const float2 currentUV = (float2(directPixel) + 0.5f) / dSize;
                        const float motionW = smoothstep(0.0f , ReSTIRPT::MOTION_TOLERANCE , length((prevUV - currentUV) * dSize));
                        pt = ReSTIRPT::temporalReuse(seed , pt , prevIndirect , prevDirect , info , motionW);   // temporal first , then spatial
                        ReSTIRPT::processSpatial(seed , pt , info , prevIndirect , false);
                        spatialDone = true;
                    }
                }
            }
            if(!spatialDone) ReSTIRPT::processSpatial(seed , pt , info , spatialCenter , true);

            if(pt.M > 0u && dot(info.N , pt.nextDir) > 0.0f)
            {
                if(isSpecularMode(info.roughness , info.metallic))
                {
                    const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f) , info.albedo , info.metallic);
                    const float3 F = F_fresnel(F0 , max(dot(info.N , info.V) , 0.0001f));
                    totalIndirect = pt.radiance * F * calcMultiScatterFactor(F0 , info.roughness);
                }
                else
                {
                    totalIndirect = pt.radiance * info.albedo * (1.0f - info.metallic);
                }
            }

            [branch] if(features.RSP && features.useLichen && (!spatialDone || pt.M <= MOX_LICHEN_NEW_HISTORY) && !isSpecularMode(info.roughness , info.metallic))
            {
                float3 sum = 0.0f;
                uint found = 0u;
                [loop] for(uint i = 0 ; i < MOX_LICHEN_NEW_SAMPLES ; i++)
                {
                    float pdf;
                    float3 L;
                    sampleDiffuseDirection(float2(rand(seed) , rand(seed)) , info.N , L , pdf);
                    const float3 lichen = Lichen::askLichen(info.P , info.N , generalBuffer.playerPosition , L);
                    if(!any(lichen > 0.0f) || any(!isfinite(lichen))) continue;
                    sum += lichen;
                    found++;
                }
                if(found > 0u) totalIndirect = sum / float(found) * info.albedo * (1.0f - info.metallic);
            }
            if(pt.M > 0u)
            {
                dHit = (pt.normal.w == MOX_RESTIR_PT_HIT_COMMITTED) ? length(pt.position - info.P) : pt.hD;
            }
        }
    }

    const float3 albedoSafe = max(info.albedo , 0.02f);
    indirectImage[indirectPixel] = float4(totalIndirect / albedoSafe , 1.0f);
    indirectDistance[indirectPixel] = min(max(dHit , 2.0f) , 10000.0f);
    ReSTIRPTBuffer[bufferIndex(indirectPixel , iSize.x , iSize.y)] = pt;
    [branch] if(useMOSS) MOSS::screenBuffer[MOSS::screenIndex(indirectPixel)] = moss;
    AI::JDU::writePoolSample(directPixel , totalIndirect / albedoSafe , min(max(dHit , 2.0f) , 10000.0f));
}
