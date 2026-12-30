#pragma once
// #include "../../include/moxSourceCluster/MOSS.hlsl"

#if defined(MOX_MOSS_INCLUDED) && defined(MOX_SHADER_STRUCTURES)

namespace MOSS
{

[[vk::binding(0 , MOX_MOSS_INCLUDED)]] globallycoherent RWStructuredBuffer<int32_t> hashBuffer;            // probe index per cell , -1 : empty
[[vk::binding(1 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<Cascade> cascadeBuffer;     // MOX_MOSS_CASCADE_COUNT
[[vk::binding(2 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> indirectBuffer;       // x , y , z
[[vk::binding(3 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<TexelReservoir> atlasBuffer; // build^2 texels per probe
[[vk::binding(4 , MOX_MOSS_INCLUDED)]] globallycoherent RWStructuredBuffer<Probe> probeBuffer;
[[vk::binding(5 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<GeneralInfo> generalBuffer;
[[vk::binding(6 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> freeBuffer;
[[vk::binding(7 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<RequestedShape> requestBuffer;
[[vk::binding(8 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> frustumBuffer;
[[vk::binding(9 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> frameBuffer;
[[vk::binding(10 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<ScreenReservoir> screenBuffer;
[[vk::binding(11 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<ScreenReservoir> prevScreenBuffer;

static const float Ranges[MOX_MOSS_CASCADE_COUNT] = {cascadeBuffer[0].minDistanceToCamera
                                                    ,cascadeBuffer[1].minDistanceToCamera
                                                    ,cascadeBuffer[2].minDistanceToCamera
                                                    ,cascadeBuffer[3].minDistanceToCamera
                                                    ,cascadeBuffer[4].minDistanceToCamera
                                                    ,cascadeBuffer[5].minDistanceToCamera};


#if defined(MOX_SCENE_BUFFERS_INCLUDED)

int32_t getCascadeIndex(const float3 P)
{
    const float dist = length(P - ::generalBuffer.playerPosition);

    [unroll]
    for(uint32_t i = 0 ; i < MOX_MOSS_CASCADE_COUNT ; i++)
    {
        if(dist < Ranges[i])
        {
            return i; 
        }
    }

    return 5;
}

uint32_t getFace(const float3 N)
{
    const float3 a = abs(N);
    const uint32_t axis = a.x > a.y ? (a.x > a.z ? 0u : 2u) : (a.y > a.z ? 1u : 2u);
    return axis * 2u + (N[axis] < 0.0f ? 1u : 0u);
}

uint32_t pcg(uint32_t v)
{
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

uint32_t hashKey(const int3 cell , const uint32_t face , const uint32_t cascade)
{
    return pcg(uint32_t(cell.x) + pcg(uint32_t(cell.y) + pcg(uint32_t(cell.z) + pcg(cascade * 6u + face))));
}

int32_t getHashIndex(const float3 P , const float3 N , const int32_t cascadeIndex , out float3 f)
{
    const float3 q = (P - N * MOX_MOSS_SURFACE_EPS) / cascadeBuffer[cascadeIndex].cellSize;
    const int3 cell = int3(floor(q));
    f = frac(q);
    uint capacity , stride;
    hashBuffer.GetDimensions(capacity , stride);
    return int32_t(hashKey(cell , getFace(N) , cascadeIndex) % capacity);
}

int32_t getHashIndex(const float3 P , const float3 N , out float3 f)
{
    return getHashIndex(P , N , getCascadeIndex(P) , f);
}

int3 getCell(const float3 P , const float3 N , const int32_t cascadeIndex)
{
    return int3(floor((P - N * MOX_MOSS_SURFACE_EPS) / cascadeBuffer[cascadeIndex].cellSize));
}

uint32_t getHashSlot(const uint32_t h , const uint32_t i)
{
    uint capacity , stride;
    hashBuffer.GetDimensions(capacity , stride);
    return (h + i) % capacity;
}

bool sameKey(const int32_t probeIndex , const int3 cell , const uint32_t face , const int32_t cascadeIndex)
{
    Probe probe = probeBuffer[probeIndex];
    if(probe.cascadeIndex != cascadeIndex) return false;

    const float3 N = probe.unpack(probe.normal);
    if(getFace(N) != face) return false;

    return all(getCell(probe.position , N , cascadeIndex) == cell);
}

int32_t findProbe(const int3 cell , const uint32_t face , const int32_t cascadeIndex)
{
    const uint32_t h = hashKey(cell , face , cascadeIndex);

    for(uint32_t i = 0 ; i < MOX_MOSS_HASH_SEARCH ; i++)
    {
        const int32_t probeIndex = hashBuffer[getHashSlot(h , i)];
        if(probeIndex >= 0 && sameKey(probeIndex , cell , face , cascadeIndex)) return probeIndex;
    }
    return NON_VALID_SLOT;
}

int32_t getProbeIndex(const float3 P , const float3 N)
{
    const int32_t cascadeIndex = getCascadeIndex(P);
    return findProbe(getCell(P , N , cascadeIndex) , getFace(N) , cascadeIndex);
}

int32_t getProbeIndex(const float3 P , const float3 N , const int32_t cascadeIndex)
{
    return findProbe(getCell(P , N , cascadeIndex) , getFace(N) , cascadeIndex);
}


bool isHashFull(const float3 P , const float3 N)
{
    const int32_t cascadeIndex = getCascadeIndex(P);
    const uint32_t h = hashKey(getCell(P , N , cascadeIndex) , getFace(N) , cascadeIndex);

    for(uint32_t i = 0 ; i < MOX_MOSS_HASH_SEARCH ; i++)
    {
        if(hashBuffer[getHashSlot(h , i)] == NON_VALID_SLOT) return false;
    }
    return true;
}

void removeProbe(const int32_t probeIndex , const float3 P , const float3 N , const int32_t cascadeIndex)
{
    const uint32_t h = hashKey(getCell(P , N , cascadeIndex) , getFace(N) , cascadeIndex);

    for(uint32_t i = 0 ; i < MOX_MOSS_HASH_SEARCH ; i++)
    {
        int previous;
        InterlockedCompareExchange(hashBuffer[getHashSlot(h , i)] , probeIndex , NON_VALID_SLOT , previous);
    }
}

uint2 getTexel(const float3 P , const float3 N)
{
    float3 f;
    getHashIndex(P , N , f);

    const uint32_t axis = getFace(N) / 2u;
    const uint32_t u = (axis + 1u) % 3u;
    const uint32_t v = (axis + 2u) % 3u;

    const uint2 texel = min(uint2(float2(f[u] , f[v]) * 8.0f) , 7u);
    return texel;
}

uint2 getTexel(const float3 P , const float3 N, const int32_t cascadeIndex)
{
    float3 f;
    getHashIndex(P , N ,cascadeIndex , f);

    const uint32_t axis = getFace(N) / 2u;
    const uint32_t u = (axis + 1u) % 3u;
    const uint32_t v = (axis + 2u) % 3u;

    const uint2 texel = min(uint2(float2(f[u] , f[v]) * 8.0f) , 7u);
    return texel;
}


float3 getTexelPosition(const uint2 texel , const float3 probeP , const float3 probeN , const float cellSize)
{
    const float2 local = (float2(texel) + 0.5f) / 8.0f;

    const uint32_t axis = getFace(probeN) / 2u;
    const uint32_t u = (axis + 1u) % 3u;
    const uint32_t v = (axis + 2u) % 3u;

    const float3 cellMin = floor((probeP - probeN * MOX_MOSS_SURFACE_EPS) / cellSize) * cellSize;

    float3 P;
    P[u] = cellMin[u] + local.x * cellSize;
    P[v] = cellMin[v] + local.y * cellSize;
    P[axis] = probeP[axis] - (probeN[u] * (P[u] - probeP[u]) + probeN[v] * (P[v] - probeP[v])) / probeN[axis];
    return P;
}

int32_t getAtlasPixel( const float3 P , const float3 N , out bool valid)
{
    valid = false;
    const int32_t probeIndex = getProbeIndex(P , N);
    if(probeIndex == NON_VALID_SLOT) return -1;
    const int32_t T = generalBuffer[0].probePerRow;
    const int2 probePixel = int2(probeIndex % T , probeIndex / T) * MOX_MOSS_BASE_BUILD_SIZE;

    const int2 texel = getTexel( P , N);
    const int2 atlasPixel = texel + probePixel;

    if(any(atlasPixel >= int2(generalBuffer[0].width , generalBuffer[0].height))) return -1;

    valid = true;
    return atlasPixel.y *generalBuffer[0].width + atlasPixel.x ;
}

int32_t getAtlasPixel( const float3 P , const float3 N , const int32_t cascadeID , out bool valid)
{
    valid = false;
    const int32_t probeIndex = getProbeIndex(P , N , cascadeID);
    if(probeIndex == NON_VALID_SLOT) return -1;
    const int32_t T = generalBuffer[0].probePerRow;
    const int2 probePixel = int2(probeIndex % T , probeIndex / T) * MOX_MOSS_BASE_BUILD_SIZE;

    const int2 texel = getTexel( P , N, cascadeID);
    const int2 atlasPixel = texel + probePixel;

    if(any(atlasPixel >= int2(generalBuffer[0].width , generalBuffer[0].height))) return -1;

    valid = true;
    return atlasPixel.y *generalBuffer[0].width + atlasPixel.x ;
}

int32_t getAtlasPixel( int32_t probeIndex,  int2 texel , out bool valid)
{
    valid = false;
    const int32_t T = generalBuffer[0].probePerRow;
    const int2 probePixel = int2(probeIndex % T , probeIndex / T) * MOX_MOSS_BASE_BUILD_SIZE;

    const int2 atlasPixel = texel + probePixel;

    if(any(atlasPixel >= int2(generalBuffer[0].width , generalBuffer[0].height))) return -1;

    valid = true;
    return atlasPixel.y *generalBuffer[0].width + atlasPixel.x ;
}

bool validTexelAt(const float3 P , const float3 N)
{
    bool valid;
    const int32_t atlasIndex = getAtlasPixel(P , N , valid);
    if(!valid) return false;
    return atlasBuffer[atlasIndex].valid;
}

float3 unpack(const uint32_t data)
{
    const float2 octUV = float2(float(data & 0xFFFFu) , float(data >> 16)) * (1.0f / 65535.0f);
    return octahedralDecode(octUV);
}

uint32_t pack(float3 data)
{
    const float2 octUV = saturate(octahedralEncode(data));
    return uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
}

void writeGeometry(const float3 P , const float3 N)
{
    bool valid;
    const int32_t atlasIndex = getAtlasPixel(P , N , valid);
    [branch] if(!valid) return ;

    uint previous;
    InterlockedCompareExchange(atlasBuffer[atlasIndex].valid , 0u , 1u , previous);
    if(previous != 0u) return;
    atlasBuffer[atlasIndex].normal = pack(N);
}

// false : no probe , or the texel has no geometry yet . the side of the surface is already in the hash key
bool findGeometry(const float3 P , const float3 N , out int32_t index)
{
    bool valid;
    index = getAtlasPixel(P , N , valid);
    if(!valid) return false;
    return atlasBuffer[index].valid != 0u;
}

bool trustedAt(const float3 P , const float3 N)
{
    int32_t index;
    if(!findGeometry(P , N , index)) return false;

    TexelReservoir res = atlasBuffer[index];
    return res.savedSky() && res.savedSun();
}

// false : there is no cache , trace the ray ( and save it )
bool readSun(inout uint32_t seed , const float3 P , const float3 N , const float3 sunDirection , out float shadow)
{
    shadow = 1.0f;

    int32_t index;
    if(!findGeometry(P , N , index)) return false;

    TexelReservoir res = atlasBuffer[index];
    if(!res.savedSun()) return false;
    if(dot(res.getSunDirection() , sunDirection) < 0.99f) return false;

    shadow = res.sunLit() ? 1.0f : 0.0f;
    return true;
}

// false : there is no cache , trace the ray ( and save it ) . direction is valid only when visible
bool readSky(inout uint32_t seed , const float3 P , const float3 N , out bool visible , out float3 direction)
{
    visible = false;
    direction = 0.0f;

    int32_t index;
    if(!findGeometry(P , N , index)) return false;

    TexelReservoir res = atlasBuffer[index];
    if(!res.savedSky()) return false;

    visible = res.skyOpen();
    if(visible) direction = res.getSkyDirection();
    return true;
}

void storeSunState(const int32_t index , const uint32_t state)
{
    const uint32_t old = atlasBuffer[index].sunShadow;
    uint32_t original;
    InterlockedCompareExchange(atlasBuffer[index].sunShadow , old , (old & ~3u) | state , original);
}

void storeSkyState(const int32_t index , const uint32_t state)
{
    const uint32_t old = atlasBuffer[index].visibleSky;
    uint32_t original;
    InterlockedCompareExchange(atlasBuffer[index].visibleSky , old , (old & ~3u) | state , original);
}

void storeHistory(const int32_t index , const float M )
{
    for(uint32_t i = 0 ; i < 4u ; i++)
    {
        const uint32_t old = atlasBuffer[index].sunShadow;
        uint32_t original;
        InterlockedCompareExchange(atlasBuffer[index].sunShadow , old , (asuint(M) & ~3u) | (old & 3u) , original);
        if(original == old) break;
    }
}

void saveSun(const float3 P , const float3 N , const float3 sunDirection , const float shadow)
{
    int32_t index;
    if(!findGeometry(P , N , index)) return;

    atlasBuffer[index].sunDirection = pack(sunDirection);
    storeSunState(index , shadow == 1.0f ? 1u : 2u);
}

void saveSky(const float3 P , const float3 N , const float3 direction , const bool visible)
{
    int32_t index;
    if(!findGeometry(P , N , index)) return;

    TexelReservoir res = atlasBuffer[index];
    if(visible)
    {
        atlasBuffer[index].skyDirection = pack(direction);
        storeSkyState(index , 1u);
    }
    // a blocked ray closes the texel only if nothing is open , or it went along the open direction
    else if(!res.skyOpen() || dot(res.getSkyDirection() , direction) > 0.99f)
    {
        storeSkyState(index , 2u);
    }
}

#define MOX_MOSS_NORMAL_MIN_W 1e-3f
#define MOX_MOSS_NORMAL_W_REQUIRED 1
#define MOX_MOSS_SPATIAL_W_REQUIRED 1

#if (MOX_MOSS_SPATIAL_W_REQUIRED + MOX_MOSS_NORMAL_W_REQUIRED) < 1
    #error "at least one of the weights for askMOSS should be used"
#endif

// the 4 texels around the point of one probe . f : the place of the point inside the cell , 0 .. 1
float3 bilinearMOSS(const float2 f , const int32_t probeIndex , const float3 N)
{
    const float2 local = f * float(MOX_MOSS_BASE_BUILD_SIZE) - 0.5f;   // in texels , from the center
    const int2 base = int2(floor(local));
    const float2 t = local - float2(base);

    float3 result = 0.0f;
    float weight = 0.0f;

    [unroll] for(int32_t y = 0 ; y < 2 ; y++)
    {
        [unroll] for(int32_t x = 0 ; x < 2 ; x++)
        {
            const int2 texel = base + int2(x , y);
            if(any(texel < 0) || any(texel >= int(MOX_MOSS_BASE_BUILD_SIZE))) continue;   // the texels of another probe in the atlas

            bool valid;
            const int32_t atlasPixel = getAtlasPixel(probeIndex , texel , valid);
            if(!valid) continue;

            TexelReservoir a = atlasBuffer[atlasPixel];
            if(!a.valid || a.getM() == 0.0f) continue;

            #if MOX_MOSS_SPATIAL_W_REQUIRED
                const float2 bw = lerp(1.0f - t , t , float2(x , y));
                const float spatialW = bw.x * bw.y;   // bilinear
            #else
                const float spatialW = 1.0f;
            #endif

            #if MOX_MOSS_NORMAL_W_REQUIRED
                const float nW = max(saturate(dot(a.getNormal() , N)) , MOX_MOSS_NORMAL_MIN_W);
            #else
                const float nW = 1.0f;
            #endif

            const float w = spatialW * nW;
            result += a.getTexelRadiance() * w;
            weight += w;
        }
    }

    return weight > 0.0f ? result / weight : float3(0.0f , 0.0f , 0.0f);
}

#define MOX_MOSS_CASCADE_SEARCH 2u
#define MOX_MOSS_TRUSTED_HISTORY 14.0f

float3 askMOSS(inout uint32_t seed , const float3 P , const float3 N)
{
    const uint32_t axis = getFace(N) / 2u;
    const uint32_t u = (axis + 1u) % 3u;
    const uint32_t v = (axis + 2u) % 3u;

    // a random offset of up to half a texel along the surface : the borders of texels and probes are smeared
    const int32_t cascadeID = getCascadeIndex(P);
    const MOSS::Cascade cas = cascadeBuffer[cascadeID];
    const float texelSize = cas.texelBase;
    float3 query = P;
    query[u] += (rand(seed) - 0.5f) * texelSize;
    query[v] += (rand(seed) - 0.5f) * texelSize;

#if MOX_MOSS_BILINEAR_READ
    const int32_t probeIndex = getProbeIndex(query , N);

    if(probeIndex == NON_VALID_SLOT)
    {
        // const uint32_t axes[3] = {u , v , axis};
        // const float cellSize = cascadeBuffer[getCascadeIndex(P)].cellSize;

        // [unroll]
        // for(uint32_t D = 0 ; D < 3 ; D++)
        // {
        //     [unroll]
        //     for(int32_t i = -1 ; i < 2 ; i += 2) // 2 since we want it either be -1 or 1 , -1 + 2 = 1 and its the last one
        //     {
        //         float3 newOrigin = P;
        //         newOrigin[axes[D]] += float(i) * cellSize;

        //         const int32_t probe = getProbeIndex(newOrigin , N);
        //         if(probe == NON_VALID_SLOT) continue;

        //         // the point in the cell of the neighbour , pressed to its edge
        //         const float3 cellMin = floor((newOrigin - N * MOX_MOSS_SURFACE_EPS) / cellSize) * cellSize;
        //         const float3 edge = saturate((P - cellMin) / cellSize);

        //         const float3 result = bilinearMOSS(float2(edge[u] , edge[v]) , probe , N);
        //         if(any(result > 0.0f)) return result;
        //     }
        // }

        return 0.0f;
    }

    float3 f;
    getHashIndex(query , N , f);
    return bilinearMOSS(float2(f[u] , f[v]) , probeIndex , N);
#else

    float3 result = 0.0f;    
    bool founded = false;
    float3 firstResult = 0.0f;

    [unroll]
    for(int32_t slot = 0 ; slot <= MOX_MOSS_CASCADE_SEARCH ; slot++ )
    {
        [branch] if(slot == 0)
        {
            bool valid;
            const int32_t index = getAtlasPixel(query , N , valid);
            [branch] if (!valid || index == NON_VALID_SLOT) continue;
            const MOSS::TexelReservoir a = atlasBuffer[index];
            firstResult = a.getTexelRadiance();
            [branch] if(a.getM() >= MOX_MOSS_TRUSTED_HISTORY) 
            {
                result = firstResult;
                founded = true;
                break;
            }
        }
        [unroll]
        for(int32_t direction = -1 ; direction < 2 ; direction +=2 )
        {
            const int32_t cascadeOffset = direction * slot;
            const int32_t localCascadeID = clamp(cascadeID + cascadeOffset , 0 , MOX_MOSS_CASCADE_COUNT - 1);

            [branch] if(localCascadeID == cascadeID) continue;
            bool valid;
            const int32_t index = getAtlasPixel(query , N ,localCascadeID ,  valid);
            [branch] if (!valid || index == NON_VALID_SLOT) continue;
            const MOSS::TexelReservoir a = atlasBuffer[index];
            [branch] if(a.getM() < MOX_MOSS_TRUSTED_HISTORY || !a.valid) continue;
            result = a.getTexelRadiance();
            founded = true;
            break;
        }

        [branch] if(founded) break;
    }

    return founded ? result : firstResult;
#endif
}

void writeRadiance(inout uint32_t seed ,const float3 P , const float3 N , const float3 radiance , const uint32_t frameIndex)
{   
    bool valid;
    const int32_t atlasIndex = getAtlasPixel( P , N, valid );
    [branch] if(atlasIndex == NON_VALID_SLOT || !valid) return; // the probe hasnt been founded , even within the search
    const uint32_t phase = (frameIndex + uint32_t(atlasIndex)) % 16u;
    const bool usedTemporalSeed = phase == 0u; // compare with the base
    const bool storeSeed = phase == 1u;        // remember a new base
    atlasBuffer[atlasIndex].update(seed , 1.0f , radiance , 128.0f , rand(seed) , usedTemporalSeed , storeSeed);
}

#endif

}

#endif
