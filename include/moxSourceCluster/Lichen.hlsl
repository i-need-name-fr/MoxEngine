#pragma once
// #include "../../include/moxSourceCluster/Lichen.hlsl"
#if defined(MOX_LICHEN_INCLUDED) && defined(MOX_SHADER_STRUCTURES)
namespace Lichen
{
[[vk::binding(0 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<Probe> probeBuffer;
[[vk::binding(1 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<Shape> requestBuffer;
[[vk::binding(2 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<uint> freeBuffer;
[[vk::binding(3 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<GeneralInfo> generalBuffer;
[[vk::binding(4 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<Reservoir> atlasBuffer;   // buildSize^2 texels per probe
[[vk::binding(5 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<int> hashBuffer;
[[vk::binding(6 , MOX_LICHEN_INCLUDED)]] RWStructuredBuffer<uint> indirectBuffer;   // x , y , z

int getHashIndex(const float3 P)
{
    const float T = float(MOX_LICHEN_HASH_GRID_SIZE);
    const float Tu = int(T);
    float3 q = P % T;

    if(q.x < 0.0f) q.x += T;
    if(q.y < 0.0f) q.y += T;
    if(q.z < 0.0f) q.z += T;

    const uint3 base = uint3(floor(q));
    const uint index = base.z * Tu * Tu + base.y * Tu  +base.x;
    return index;
}

bool validAt(const float3 P)
{
    const float T = float(MOX_LICHEN_HASH_GRID_SIZE);
    const float Tu = int(T);

    const int index = getHashIndex(P);

    const uint maxSize =  Tu * Tu * Tu;
    if(index >= maxSize) return false;
    return hashBuffer[index] != -1;
}


bool reachable(const float3 Origin , const float3 player)
{
    const float d = length(player - Origin);
    const float T = float(MOX_LICHEN_MIN_DISTANCE);
    return d < T;
}

uint toAtlasIndex(const int probeID , const float3 direction)
{
    const int build  = int(generalBuffer[0].buildSize);
    const int2 texel = min(int2(octahedralEncode(direction) * float(build)) , build - 1);

    return uint(probeID * build * build + texel.y * build + texel.x);
}

// the texel of the probe of the cell of P . w = 0 : no probe or the history of the texel is shorter than minM
float4 readCell(const float3 P , const float3 Direction , const float minM)
{
    const int probeID = hashBuffer[getHashIndex(P)];
    if(probeID < 0) return 0.0f;

    Reservoir data = atlasBuffer[toAtlasIndex(probeID , Direction)];
    if(float(data.M) < minM) return 0.0f;

    return float4(data.unpackRadiance(data.radiance) , 1.0f);
}

float3 readLichen(const float3 Origin , const float3 Normal , const float3 Direction , const float minM)
{
#if MOX_LICHEN_BILINEAR
    // the two axes of the grid that are the most along the surface
    const float3 n = abs(Normal);
    float3 axisU = float3(1.0f , 0.0f , 0.0f);
    float3 axisV = float3(0.0f , 0.0f , 1.0f);
    if(n.x >= n.y && n.x >= n.z) axisU = float3(0.0f , 1.0f , 0.0f);
    else if(n.z >= n.y) axisV = float3(0.0f , 1.0f , 0.0f);

    const float2 f = frac(float2(dot(Origin , axisU) , dot(Origin , axisV)) - 0.5f);

    float3 sum = 0.0f;
    float weight = 0.0f;
    [unroll] for(int y = 0 ; y < 2 ; y++)
    [unroll] for(int x = 0 ; x < 2 ; x++)
    {
        const float w = (x == 1 ? f.x : 1.0f - f.x) * (y == 1 ? f.y : 1.0f - f.y);
        const float4 cell = readCell(Origin + axisU * (float(x) - f.x) + axisV * (float(y) - f.y) , Direction , minM);
        sum += cell.xyz * (w * cell.w);
        weight += w * cell.w;
    }
    return (weight > 1e-4f) ? sum / weight : 0.0f;
#else
    return readCell(Origin , Direction , minM).xyz;
#endif
}

float3 askLichen(const float3 Origin , const float3 Normal , const float3 player , const float3 Direction)
{
    if(!reachable(Origin , player)) return 0.0f;

    return readLichen(Origin , Normal , Direction , 1.0f);
}

float3 askTrustedLichen(const float3 Origin , const float3 Normal , const float3 player , const float3 Direction)
{
    if(!reachable(Origin , player)) return 0.0f;

    return readLichen(Origin , Normal , Direction , MOX_LICHEN_TRUSTED_M);
}

// write cache

void writeLichen(inout uint seed , const float3 Origin , const float3 Direction , const float3 player , const float3 radiance)
{
    if(!reachable(Origin , player)) return;

    const int probeID = hashBuffer[getHashIndex(Origin)];

    if(probeID < 0) return;   

    const uint index = toAtlasIndex(probeID , Direction);

    Reservoir data = atlasBuffer[index];

    float M = float(data.M);
    const float3 rad = data.unpackRadiance(data.radiance);

    // its going to be same EMA system with biased blending
    // same won condition ( WSR type but without WSR )
    const bool noHistory = (M < 1.0f);

    const float3 lumK = float3(0.2126f , 0.7152f , 0.0722f);
    const float lumOld = dot(rad , lumK);
    const float lumNew = dot(radiance , lumK);
    const float d = saturate(length(rad - radiance) / (lumOld + lumNew + 0.01f));

    if(!noHistory && M < float(MOX_RESTIR_TRUSTED_HISTORY))
    {
        const float noise = rsqrt(M);
        const float t = smoothstep(noise , noise + 0.35f , d);
        const float k = lerp(1.0f , 1.0f / M , t);
        M = max(1.0f , floor(M * k + 0.5f));
    }

    const float base = 1.0f / (M + 1.0f);   // one new sample
    const float alpha = noHistory ? 1.0f : min(1.0f , max(max(base , MOX_RSP_MIN_HISTORY) , MOX_RSP_LOSE_BLEND * d));

    float3 candidate = radiance;
    if(M >= float(MOX_RSP_OUTLIER_MIN_M))
    {
        const float maxLum = lumOld * MOX_RSP_OUTLIER_K + MOX_RSP_OUTLIER_ADD;
        if(lumNew > maxLum) candidate *= maxLum / max(lumNew , 1e-4f);
    }

    const float newM = noHistory ? 1.0f : min(M + 1.0f , MOX_LICHEN_MAX_M);
    // only the radiance fields : the rest of the texel has its own writers
    atlasBuffer[index].radiance = data.packRadiance(noHistory ? candidate : lerp(rad , candidate , alpha) , rand(seed));
    atlasBuffer[index].M = uint(newM);
}

void writeLichenForced(inout uint seed , const float3 Origin , const float3 Direction , const float3 player , const float3 radiance)
{
    if(!reachable(Origin , player)) return;

    const int probeID = hashBuffer[getHashIndex(Origin)];

    if(probeID < 0) return;   

    const uint index = toAtlasIndex(probeID , Direction);

    Reservoir data = atlasBuffer[index];

    atlasBuffer[index].radiance = data.packRadiance(radiance , rand(seed));
    atlasBuffer[index].M = uint(float(MOX_LICHEN_TRUSTED_M));
}

uint getPositionIndex(const int probeID , const float3 P , const float3 N)
{
    const int build = int(generalBuffer[0].buildSize);
    const float3 f = frac(P);
    const float3 n = abs(N);

    float2 uv = f.xz;                                  // пол и потолок
    if(n.x >= n.y && n.x >= n.z) uv = f.yz;            // стена по X
    else if(n.z >= n.y) uv = f.xy;                     // стена по Z

    const int2 texel = min(int2(uv * float(build)) , build - 1);
    return uint(probeID * build * build + texel.y * build + texel.x);
}

// sun / sky history of a position . sunShadow : 0 unknown , 1 lit , 2 shadowed . skyVisible : 0 unknown , 1 open , 2 closed
uint getFace(const float3 N)
{
    const float3 n = abs(N);
    if(n.x >= n.y && n.x >= n.z) return N.x > 0.0f ? 1u : 2u;
    if(n.z >= n.y) return N.z > 0.0f ? 5u : 6u;
    return N.y > 0.0f ? 3u : 4u;
}

// false : no probe , or the texel holds another side of the cell
bool findGeometry(const float3 P , const float3 N , out uint index)
{
    index = 0u;

    const int probeID = hashBuffer[getHashIndex(P)];
    if(probeID < 0) return false;

    index = getPositionIndex(probeID , P , N);
    return atlasBuffer[index].face == getFace(N);
}

// the whole texel ( savedGeometry too ) is zeroed when its probe is allocated : Lichen/selection.hlsl
bool trustedAt(const float3 P , const float3 N)
{
    uint index;
    if(!findGeometry(P , N , index)) return false;

    Reservoir res = atlasBuffer[index];
    return res.savedSky() && res.savedSun();
}

// false : there is no cache , trace the ray ( and save it )
bool readSun(inout uint seed , const float3 P , const float3 N , const float3 sunDirection , out float shadow)
{
    shadow = 1.0f;

    uint index;
    if(!findGeometry(P , N , index)) return false;

    Reservoir res = atlasBuffer[index];
    if(res.sunShadow == 0u) return false;
    if(dot(res.unpack(res.sunDirection) , sunDirection) < 0.99f) return false;

    shadow = res.sunShadow == 1u ? 1.0f : 0.0f;
    return true;
}

// false : there is no cache , trace the ray ( and save it ) . direction is valid only when visible
bool readSky(inout uint seed , const float3 P , const float3 N , out bool visible , out float3 direction)
{
    visible = false;
    direction = 0.0f;

    uint index;
    if(!findGeometry(P , N , index)) return false;

    Reservoir res = atlasBuffer[index];
    if(res.skyVisible == 0u) return false;

    visible = res.skyVisible == 1u;
    if(visible) direction = res.unpack(res.skyDir);
    return true;
}

// the texel goes to the side of N , the history of the other side is dropped
bool claimGeometry(const float3 P , const float3 N , out uint index)
{
    index = 0u;

    const int probeID = hashBuffer[getHashIndex(P)];
    if(probeID < 0) return false;

    index = getPositionIndex(probeID , P , N);
    const uint face = getFace(N);
    if(atlasBuffer[index].face != face)
    {
        atlasBuffer[index].sunShadow = 0u;
        atlasBuffer[index].skyVisible = 0u;
        atlasBuffer[index].savedGeometry = 0u;
        atlasBuffer[index].face = face;
    }
    return true;
}

void saveSun(const float3 P , const float3 N , const float3 sunDirection , const float shadow)
{
    uint index;
    if(!claimGeometry(P , N , index)) return;

    Reservoir res = atlasBuffer[index];
    atlasBuffer[index].sunDirection = res.pack(sunDirection);
    atlasBuffer[index].sunShadow = shadow == 1.0f ? 1u : 2u;
    res.setSunStatus(true);
    atlasBuffer[index].savedGeometry = res.savedGeometry;
}

void saveSky(const float3 P , const float3 N , const float3 direction , const bool visible)
{
    uint index;
    if(!claimGeometry(P , N , index)) return;

    Reservoir res = atlasBuffer[index];
    if(visible)
    {
        atlasBuffer[index].skyDir = res.pack(direction);
        atlasBuffer[index].skyVisible = 1u;
    }
    // a blocked ray closes the texel only if nothing is open , or it went along the open direction
    else if(res.skyVisible != 1u || dot(res.unpack(res.skyDir) , direction) > 0.99f)
    {
        atlasBuffer[index].skyVisible = 2u;
    }
    res.setSkyStatus(true);
    atlasBuffer[index].savedGeometry = res.savedGeometry;
}

}
#endif
