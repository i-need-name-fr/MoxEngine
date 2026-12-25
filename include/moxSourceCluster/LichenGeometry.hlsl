#pragma once
// sky visibility and sun shadow through the Lichen cache , the same for every ray pass
// include after Lichen.hlsl and the calculateSunShadow of the pass

#if defined(MOX_LICHEN_INCLUDED) && defined(MOX_SHADER_STRUCTURES) && defined(MOX_SCENE_BUFFERS_INCLUDED)
float calculateSunShadow(float3 position , float3 direction , float maxDistance , float fadeDistance , out float rawShadow);
float skyVisibilityAt(const float3 P , const float3 N , inout uint seed , out float3 dir);

// enabled : the pass may use Lichen . readChance : how often it asks the cache , everything else is traced and saved
float lichenSkyVisibility(const float3 P , const float3 N , inout uint seed , const bool enabled , const float readChance , out float3 dir)
{
    dir = float3(0.0f , 1.0f , 0.0f);

    if(enabled && rand(seed) < readChance)
    {
        bool open;
        float3 cachedDir;
        if(Lichen::readSky(seed , P , N , open , cachedDir))
        {
            if(open) dir = cachedDir;
            return open ? 1.0f : 0.0f;
        }
    }

    const float visibility = skyVisibilityAt(P , N , seed , dir);
    if(enabled) Lichen::saveSky(P , N , dir , visibility > 0.0f);
    return visibility;
}

// origin and L : the ray of the caller . the cache is keyed by the direction of the sun itself
float lichenSunShadow(const float3 P , const float3 N , const float3 origin , const float3 L , const float maxDistance , const float fadeDistance ,
                      inout uint seed , const bool enabled , const float readChance , out float rawShadow)
{
    if(enabled && rand(seed) < readChance)
    {
        float cached;
        if(Lichen::readSun(seed , P , N , sunBuffer.direction , cached))
        {
            rawShadow = cached;
            return cached;
        }
    }

    const float shadow = calculateSunShadow(origin , L , maxDistance , fadeDistance , rawShadow);
    if(enabled) Lichen::saveSun(P , N , sunBuffer.direction , shadow);
    return shadow;
}
#endif
