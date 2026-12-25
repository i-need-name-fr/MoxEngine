#pragma once
// screen reservoirs of MOSS : temporal + spatial , the same scheme as RSP . shared by the RT and the PT indirect passes
// include after MOSS.hlsl and IndirectPixels.hlsl

#if defined(MOX_MOSS_INCLUDED) && defined(MOX_SCENE_BUFFERS_INCLUDED) && defined(MOX_SCENE_IMAGES_INCLUDED) && defined(MOX_INDIRECT_PIXELS_INCLUDED)

namespace MOSS
{

struct ScreenHistory
{
    bool found;     // the own history of the pixel was taken
    bool readPrev;  // center is on the last frame
    uint2 center;   // the indirect pixel of the last frame
};

uint32_t screenIndex(const uint2 pixel)
{
    return pixel.y * indirectSize().x + pixel.x;
}

// M above the cap : garbage of a buffer that nobody has written
bool validReservoir(const ScreenReservoir r)
{
    return r.M > 0u && r.M <= MOX_RESTIR_MAX_M;
}

float targetOf(ScreenReservoir r)
{
    return luminance(r.getRadiance());
}

float3 resolve(ScreenReservoir r)
{
    return r.M > 0u ? r.getRadiance() : float3(0.0f , 0.0f , 0.0f);
}

// M = 0 : the cache has nothing here , it must not darken the others
ScreenReservoir newSample(inout uint32_t seed , const float3 P , const float3 N)
{
    ScreenReservoir res = (ScreenReservoir)0;
    const float3 radiance = askMOSS(seed , P , N);
    if(!any(radiance > 0.0f) || any(!isfinite(radiance))) return res;

    res.storeDir(N);
    res.storeRadiance(radiance , rand(seed));
    res.M = 1u;
    res.weightSum = luminance(radiance);
    return res;
}

bool sameSurface(const float3 P , const float3 N , const float4 otherP , const float3 otherN)
{
    if(otherP.w == 0.0f) return false;   // the sky
    if(dot(N , otherN) < 0.8f) return false;
    const float viewDist = length(P - ::generalBuffer.playerPosition);
    return abs(dot(P - otherP.xyz , N)) <= max(0.1f , 0.03f * viewDist);
}

float screenRadius(const float viewDist)
{
#if MOX_RESTIR_DISTANCE_RADIUS == 1
    return min(MOX_RESTIR_DISTANCE_BASE_RADIUS * (1.0f + log(max(viewDist , 1.0f))) , MOX_RESTIR_DISTANCE_MAX_RADIUS);
#else
    return MOX_RESTIR_RADIUS;
#endif
}

// a point of the Poisson disk around center , rotated . false : outside of the image
bool pickNeighbour(inout uint32_t seed , const uint2 center , const float radius , out int2 pixel)
{
    const uint id = uint(rand(seed) * 100.0f);
    float2 offset = PoissonDisk[id] * radius;
    const float angle = rand(seed) * 2.0f * PI;
    const float2 rot = float2(cos(angle) , sin(angle));
    offset = float2(offset.x * rot.x - offset.y * rot.y , offset.x * rot.y + offset.y * rot.x);
    pixel = int2(round(offset)) + int2(center);
    return !(any(pixel >= int2(indirectSize())) || any(pixel < 0));
}

// the new sample + the history of the pixel itself
ScreenHistory temporalStage(inout uint32_t seed , inout ScreenReservoir res , const float3 P , const float3 N , const uint2 indirectPixel)
{
    ScreenHistory history;
    history.found = false;
    history.readPrev = false;
    history.center = indirectPixel;

    const float4 clipPos = mul(::generalBuffer.prevViewProj , float4(P , 1.0f));
    if(clipPos.w <= 0.0f) return history;

    float2 uv = (clipPos.xy / clipPos.w) * 0.5f + 0.5f;
    uv.y = 1.0f - uv.y;
    history.readPrev = all(uv >= 0.0f) && all(uv < 1.0f);
    history.center = uvToIndirectPixel(clamp(uv , 0.0f , 0.9999f));
    if(!history.readPrev) return history;

    const uint2 prevDirect = prevDirectPixelOf(history.center);
    const float4 prevPosition = prevPositionImage[prevDirect];
    if(prevPosition.w == 0.0f || length(P - prevPosition.xyz) > 0.05f) return history;

    history.found = true;
    ScreenReservoir prevR = prevScreenBuffer[screenIndex(history.center)];
    if(!validReservoir(prevR)) return history;

    const uint M_CAP = 10u;
    prevR.M = min(prevR.M , M_CAP * max(res.M , 1u));

    ScreenReservoir r = (ScreenReservoir)0;
    r.update2(res , targetOf(res) , 1.0f , rand(seed));
    r.update2(prevR , targetOf(prevR) , 0.5f , rand(seed));
    res = r;
    return history;
}

// the neighbours of the last frame . no history and not one neighbour : the cache is asked at the places of the neighbours
void spatialReuse(inout uint32_t seed , inout ScreenReservoir a , const float3 P , const float3 N , const ScreenHistory history)
{
    const bool noHistory = !history.found;

    ScreenReservoir start = a;
    if(start.M > 0u) start.weightSum = targetOf(start);

    const float radius = screenRadius(length(P - ::generalBuffer.playerPosition)) * (noHistory ? MOX_RESTIR_NO_HISTORY_RADIUS : 1.0f);
    const uint count = noHistory ? MOX_RESTIR_SPATIAL_NO_HISTORY : MOX_RESTIR_SPATIAL;
    uint found = 0u;

    [loop] for(uint i = 0 ; i < (history.readPrev ? count : 0u) ; i++)
    {
        int2 pixel;
        if(!pickNeighbour(seed , history.center , radius , pixel)) continue;
        if(!noHistory && all(pixel == int2(history.center))) continue;   // the pixel itself is the temporal candidate

        ScreenReservoir neighbour = prevScreenBuffer[screenIndex(pixel)];
        if(!validReservoir(neighbour)) continue;
        neighbour.M = min(neighbour.M , MOX_RESTIR_SPATIAL_M_CAP);

        const uint2 directPixel = prevDirectPixelOf(pixel);
        if(pixelCheck[directPixel] != COLOR_PIXEL) continue;
        if(!sameSurface(P , N , prevPositionImage[directPixel] , prevNormalImage[directPixel].xyz)) continue;

        start.update2(neighbour , targetOf(neighbour) , 1.0f , rand(seed));
        found++;
    }

    if(noHistory && found == 0u && start.M == 0u)
    {
        [loop] for(uint i = 0 ; i < MOX_RESTIR_SPATIAL ; i++)
        {
            int2 pixel;
            if(!history.readPrev || !pickNeighbour(seed , history.center , radius , pixel)) continue;

            const uint2 directPixel = prevDirectPixelOf(pixel);
            if(pixelCheck[directPixel] != COLOR_PIXEL) continue;
            const float4 position = prevPositionImage[directPixel];
            const float3 normal = prevNormalImage[directPixel].xyz;
            if(!sameSurface(P , N , position , normal)) continue;

            ScreenReservoir cached = newSample(seed , position.xyz , normal);
            if(cached.M == 0u) continue;
            start.update2(cached , targetOf(cached) , 1.0f , rand(seed));
        }
    }

    a = start;
}

}

#endif
