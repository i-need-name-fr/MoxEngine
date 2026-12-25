#pragma once
// #include "../../include/moxSourceCluster/MOSS.hlsl"

#if defined(MOX_MOSS_INCLUDED) && defined(MOX_SHADER_STRUCTURES)

namespace MOSS
{

[[vk::binding(0 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<int32_t> hashBuffer;            // probe index per cell , -1 : empty
[[vk::binding(1 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<Cascade> cascadeBuffer;     // MOX_MOSS_CASCADE_COUNT
[[vk::binding(2 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<uint32_t> indirectBuffer;       // x , y , z
[[vk::binding(3 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<TexelReservoir> atlasBuffer; // build^2 texels per probe
[[vk::binding(4 , MOX_MOSS_INCLUDED)]] RWStructuredBuffer<Probe> probeBuffer;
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


// here will be functions required for MOSS 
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

// which of the 6 sides the surface looks at
uint32_t getFace(const float3 N)
{
    const float3 a = abs(N);
    const uint32_t axis = a.x > a.y ? (a.x > a.z ? 0u : 2u) : (a.y > a.z ? 1u : 2u);
    return axis * 2u + (N[axis] < 0.0f ? 1u : 0u);
}

int32_t getHashIndex(const float3 P , const float3 N , const int32_t cascadeIndex , out float3 f)
{
    const float3 q = (P - N * MOX_MOSS_SURFACE_EPS) / cascadeBuffer[cascadeIndex].cellSize;
    const float3 cell = q % float(MOX_MOSS_HASH_GRID_SIZE);
    int3 base = int3(floor(cell));

    f = frac(q);

    if(base.x < 0) base.x += MOX_MOSS_HASH_GRID_SIZE;
    if(base.y < 0) base.y += MOX_MOSS_HASH_GRID_SIZE;
    if(base.z < 0) base.z += MOX_MOSS_HASH_GRID_SIZE;

    const int32_t cellIndex = base.z * MOX_MOSS_HASH_GRID_SIZE * MOX_MOSS_HASH_GRID_SIZE + base.y * MOX_MOSS_HASH_GRID_SIZE + base.x;
    return cellIndex * MOX_MOSS_FACE_COUNT + getFace(N) + cascadeBuffer[cascadeIndex].hashOffset;
}

int32_t getHashIndex(const float3 P , const float3 N , out float3 f)
{
    return getHashIndex(P , N , getCascadeIndex(P) , f);
}

// a probe keeps its cascade : the camera can be already at another distance
int32_t getHashIndex(const float3 P , const float3 N , const int32_t cascadeIndex)
{
    float3 f;
    return getHashIndex(P , N , cascadeIndex , f);
}

int32_t getHashIndex(const float3 P , const float3 N)
{
    float3 f;
    return getHashIndex(P , N , f);
}

int32_t getProbeIndex(const float3 P , const float3 N)
{
    return hashBuffer[getHashIndex(P , N)];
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

#endif

}

#endif
