#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 1
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_MOSS_INCLUDED 2
#include "../../include/moxSourceCluster/MOSS.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

float3 ScreenToViewDirection(float2 ndc , float4x4 invProj){
    float4 viewSpacePos = mul(invProj , float4(ndc , 1.0f , 1.0f));
    viewSpacePos /= viewSpacePos.w;
    return normalize(viewSpacePos.xyz);
}

float4 computePlane(float3 p0 , float3 p1 , float3 p2){
    float3 v1 = p1 - p0;
    float3 v2 = p2 - p0;
    float3 normal = normalize(cross(v1 , v2));
    float d = -dot(normal , p0);
    return float4(normal ,d);
}

struct TileFrustum{
    float4 planes[4];
};

TileFrustum buildTileFrustum(float4x4 invProj){
    float2 tileMinNDC = float2(-1.0f , -1.0f);
    float2 tileMaxNDC = float2(1.0f , 1.0f);

    float3 corners[4];
    corners[0] = ScreenToViewDirection(float2(tileMinNDC.x, tileMinNDC.y), invProj);
    corners[1] = ScreenToViewDirection(float2(tileMaxNDC.x, tileMinNDC.y), invProj);
    corners[2] = ScreenToViewDirection(float2(tileMaxNDC.x, tileMaxNDC.y), invProj);
    corners[3] = ScreenToViewDirection(float2(tileMinNDC.x, tileMaxNDC.y), invProj);

    TileFrustum frustum;
    // каждая плоскость строится через ДВА соседних угла и начало координат (позиция камеры в view space = 0,0,0)
    frustum.planes[0] = computePlane(float3(0,0,0), corners[0], corners[3]);   // левая грань
    frustum.planes[1] = computePlane(float3(0,0,0), corners[2], corners[1]);   // правая грань
    frustum.planes[2] = computePlane(float3(0,0,0), corners[1], corners[0]);   // нижняя грань ( corners[0..1] - нижний край тайла )
    frustum.planes[3] = computePlane(float3(0,0,0), corners[3], corners[2]);   // верхняя грань ( corners[2..3] - верхний край тайла )
    return frustum;
}


bool inFrustum(const float3 P , const float r)
{
    // cullView : the view of the culling camera ( frozen by F ) , viewOnly is the real one
    const float3 viewPos = mul(generalBuffer.cullView , float4(P , 1.0f)).xyz;
    static TileFrustum frustum = buildTileFrustum(generalBuffer.inverseProj);

    [unroll]
    for(uint i = 0 ; i < 4 ; i++)
    {
        float distance = dot(frustum.planes[i].xyz, viewPos) + frustum.planes[i].w;
        if (distance < -r)
            return false;
    }

    return true;
}

void GetAABBCorners(float3 boxMin, float3 boxMax , inout float3 corners[8]) {

    corners[0] = float3(boxMin.x, boxMin.y, boxMin.z);
    corners[1] = float3(boxMax.x, boxMin.y, boxMin.z);
    corners[2] = float3(boxMin.x, boxMax.y, boxMin.z);
    corners[3] = float3(boxMax.x, boxMax.y, boxMin.z);
    corners[4] = float3(boxMin.x, boxMin.y, boxMax.z);
    corners[5] = float3(boxMax.x, boxMin.y, boxMax.z);
    corners[6] = float3(boxMin.x, boxMax.y, boxMax.z);
    corners[7] = float3(boxMax.x, boxMax.y, boxMax.z);

}

uint computeMipLevel(float2 screenMin , float2 screenMax , uint2 baseSize , uint maxMip ){
    float2 sizeInPixels = (screenMax - screenMin) * float2(baseSize);
    float maxDimensions = max(sizeInPixels.x ,sizeInPixels.y );

    if(maxDimensions < 1.0f) return 0;

    const uint mip = uint(ceil(log2(maxDimensions)));
    return min(mip , maxMip);
}

uint maxMips(uint width , uint height){
    return (uint)(floor(log2(max(width , height))));
}

bool ProjectAABBToScreen(float3 boxMax , float3 boxMin , float4x4 vp , out float2 screenMin , out float2 screenMax , out float objectClosestDepth){
    objectClosestDepth = 1e9;
    screenMin = float2(1e9 , 1e9);
    screenMax = float2(-1e9 , -1e9);

    float3 corners[8];
    GetAABBCorners(boxMin  ,boxMax , corners);

    for(uint i = 0 ; i < 8 ; i++){

        const float4 clipPos = mul(vp , float4(corners[i] , 1.0f));

        if(clipPos.w <= 0.0001f) return false;

        float3 ndc = clipPos.xyz / clipPos.w;

        ndc.y = -ndc.y;

        float2 screenPos = ndc.xy * 0.5f + 0.5f;

        screenMin = min(screenPos , screenMin);
        screenMax = max(screenPos , screenMax);
        objectClosestDepth = min(objectClosestDepth , ndc.z);
    }

    screenMax = saturate(screenMax);
    screenMin = saturate(screenMin);

    return true;
}

static const float distances[4] = {100.0f * 100.0f , 50.0f * 50.0f , 20.0f * 20.0f , 5.0f * 5.0f};
uint32_t getLOD(const float3 P)
{

    const float3 dist = generalBuffer.playerPosition - P;
    const float distSq = dot(dist , dist);

    [unroll]
    for(int32_t i = 3 ; i >= 0 ; i--)
    {
        if(distSq <= distances[i]) return i + 1;
    }

    return 1;
}

static const int MAX_OCCLUSION_TEXELS = 4;
static const float OCCLUSION_BIAS = 1e-6f;

bool needsToBeOccluded(MeshData object){

    float2 screenMax , screenMin;
    float objectClosestDepth;

    if(!ProjectAABBToScreen(object.boxMax , object.boxMin , generalBuffer.hizViewProj , screenMin , screenMax , objectClosestDepth)) return false;

    uint width , height , levels;
    HiZImage.GetDimensions(0 , width , height , levels);

    const uint mip = computeMipLevel(screenMin , screenMax , uint2(width , height) , levels - 1);

    const int2 mipSize = int2(max(1u , width >> mip) , max(1u , height >> mip));
    const int2 lo = clamp(int2(floor(screenMin * float2(mipSize))) , int2(0 , 0) , mipSize - 1);
    const int2 hi = clamp(int2(floor(screenMax * float2(mipSize))) , int2(0 , 0) , mipSize - 1);

    if(any((hi - lo) >= MAX_OCCLUSION_TEXELS)) return false;

    float occDepth = 0.0f;
    for(int y = lo.y ; y <= hi.y ; y++)
    {
        for(int x = lo.x ; x <= hi.x ; x++)
        {
            occDepth = max(occDepth ,HiZImage.Load(int3(x , y , mip)).x);
        }
    }

    return objectClosestDepth > occDepth + OCCLUSION_BIAS;
}

bool needsToBeOccluded(const float4 sphere){

    float2 screenMax , screenMin;
    float objectClosestDepth;

    const float3 boxMax = sphere.xyz + sphere.w;
    const float3 boxMin = sphere.xyz - sphere.w;

    if(!ProjectAABBToScreen(boxMax , boxMin , generalBuffer.hizViewProj , screenMin , screenMax , objectClosestDepth)) return false;

    uint width , height , levels;
    HiZImage.GetDimensions(0 , width , height , levels);

    const uint mip = computeMipLevel(screenMin , screenMax , uint2(width , height) , levels - 1);

    const int2 mipSize = int2(max(1u , width >> mip) , max(1u , height >> mip));
    const int2 lo = clamp(int2(floor(screenMin * float2(mipSize))) , int2(0 , 0) , mipSize - 1);
    const int2 hi = clamp(int2(floor(screenMax * float2(mipSize))) , int2(0 , 0) , mipSize - 1);

    if(any((hi - lo) >= MAX_OCCLUSION_TEXELS)) return false;

    float occDepth = 0.0f;
    for(int y = lo.y ; y <= hi.y ; y++)
    {
        for(int x = lo.x ; x <= hi.x ; x++)
        {
            occDepth = max(occDepth , HiZImage.Load(int3(x , y , mip)).x);
        }
    }

    return objectClosestDepth > occDepth + OCCLUSION_BIAS;
}

// ALL THE PROBES THAT ARE HERE ARE NOT IN HASH GRID 

#define MOX_MOSS_MAX_AGE 500u
#define MOX_MOSS_NEAR_DISTANCE 6.0f   // probes this close to the player are always updated , behind the camera too

[shader("compute")]
[numthreads(128, 1 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if(id.x >= MOSS::generalBuffer[0].totalProbeCount) return;

    const MOSS::Probe probe = MOSS::probeBuffer[id.x];
    if(probe.valid == 0) return; 
    const MOSS::Cascade cas = MOSS::cascadeBuffer[probe.cascadeIndex];

    // the position of a probe is a point of its cell , not the centre : the radius of the frustum test is 2 cells
    const bool nearby = length(probe.position - generalBuffer.playerPosition) <= MOX_MOSS_NEAR_DISTANCE;
    const bool visibleProbe = nearby
        || (inFrustum(probe.position , cas.cellSize * 2.0f) && !needsToBeOccluded(float4(probe.position , cas.cellSize)));

    if(visibleProbe)
    {
        uint32_t slot;
        InterlockedAdd(MOSS::generalBuffer[0].frustumCount , 1 , slot);
        MOSS::frustumBuffer[slot] = id.x;
        MOSS::probeBuffer[id.x].lastSeenFrame = int(generalBuffer.frameIndex);
        return;
    }

    const uint age = generalBuffer.frameIndex - uint(probe.lastSeenFrame);
    if(age < MOX_MOSS_MAX_AGE) return;     

    if(MOSS::generalBuffer[0].freeCount >= MOSS::generalBuffer[0].requestedCount) return;
    MOSS::probeBuffer[id.x].valid = 0;                             // so it is not freed twice
    MOSS::Probe old = probe;
    MOSS::removeProbe(int(id.x) , probe.position , old.unpack(old.normal) , probe.cascadeIndex);

    uint slot;
    InterlockedAdd(MOSS::generalBuffer[0].freeCount , 1u , slot);

    MOSS::freeBuffer[slot] = id.x;

    // now we clean the atlas
    const uint2 probeCoord = uint2(id.x % MOSS::generalBuffer[0].probePerRow , id.x / MOSS::generalBuffer[0].probePerRow);

    const uint2 atlasSize = uint2(MOSS::generalBuffer[0].width , MOSS::generalBuffer[0].height );

    [unroll]
    for(uint32_t y = 0 ; y < 8 ; y++)
    [unroll]
    for(uint32_t x = 0 ; x < 8 ; x++)
    {

        const uint2 texel = uint2(x , y);
        const uint2 atlasPixel = texel + probeCoord * MOX_MOSS_BASE_BUILD_SIZE;
        [branch] if(any(atlasSize <= atlasPixel)) continue;
        MOSS::TexelReservoir r = (MOSS::TexelReservoir)0;

        r.normal = -1;
        r.valid = 0;
        r.setNoAccumulationStatus(0);
        r.setSettedBase(0);
        MOSS::atlasBuffer[atlasPixel.y * MOSS::generalBuffer[0].width + atlasPixel.x] = r;
    }   
}
