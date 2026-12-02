#include "../../include/ShaderStructures/ShaderStructure.h"

#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_VERTEX_HEAP_INCLUDED 2
#include "../../include/moxObject/VertexHeap.hlsl"

// per each 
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

static const uint TASK_GROUP_SIZE = 32;   // the same as in taskShader.hlsl : the meshlets in a group of the task shader

[[vk::push_constant]] struct
{
    uint32_t max;        // the instances of the layout ( the groups of this dispatch : one group = one instance )
    uint32_t capacity;   // the slots of slotsBuffer ( VertexHeap::getSlotsCapacity ) : the culling must not write more
    uint32_t groups;     // the groups of this dispatch : the LAST one to finish makes the draw command
} push;

[shader("compute")]
[numthreads(TASK_GROUP_SIZE , 1 , 1)]
void main(uint3 groupID : SV_GroupID , uint threadIndex : SV_GroupIndex)
{
    const uint instanceLayoutIndex = groupID.x;

    bool objectVisible = false;
    MeshData data = (MeshData)0;
    ms::GeometryData geom = (ms::GeometryData)0;
    float4x4 model = (float4x4)0;

    if(instanceLayoutIndex < push.max)
    {
        const InstanceData layout = instanceLayoutBuffer[instanceLayoutIndex];
        if(layout.needsToBeDraw)
        {
            data = meshBuffer[layout.meshDataIndex];
            geom = geometryBuffer[data.geometryIndex];
            model = instanceBuffer[data.instanceIndex];
            objectVisible = !needsToBeOccluded(data) && inFrustum(data.boxCenter , data.boxRadius);
        }
    }

    if(objectVisible)
    {
        for(uint i = threadIndex ; i < geom.meshletCount ; i += TASK_GROUP_SIZE)
        {
            const uint32_t meshletID = geom.meshletOffset + i;

            const ms::MeshletBound bound = boundBuffer[meshletID];

            const float3 center = mul(model , float4(bound.sphere.xyz , 1.0f)).xyz;
            const float3 axis = normalize(mul(model , float4(bound.cone.xyz , 0.0f)).xyz);
            const float scaleX = length(float3(model[0][0] , model[1][0] , model[2][0]));
            const float scaleY = length(float3(model[0][1] , model[1][1] , model[2][1]));
            const float scaleZ = length(float3(model[0][2] , model[1][2] , model[2][2]));
            const float radius = bound.sphere.w * max(scaleX , max(scaleY , scaleZ));
            const float cutoff = bound.cone.w;

            const float3 toMeshlet = center - generalBuffer.playerPosition;
            const bool backFacing = dot(toMeshlet , axis) >= cutoff * length(toMeshlet) + radius;

            if(inFrustum(center , radius) && !needsToBeOccluded(float4(center , radius)) && !backFacing)
            {
                uint slot;
                InterlockedAdd(indirectBuffer[1].groupCountX , 1 , slot);
                if(slot < push.capacity)
                {
                    VisibleMeshlet visible;
                    visible.instanceLayoutIndex = instanceLayoutIndex;
                    visible.meshletID = meshletID;
                    slotsBuffer[slot] = visible;
                }
            }
        }
    }

    // the visible instances for the report ( indirectBuffer[ 1 ].groupCountZ ) : BEFORE the barrier , so the last group sees all of them
    if(threadIndex == 0 && objectVisible) InterlockedAdd(indirectBuffer[1].groupCountZ , 1);

    DeviceMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();

    if(threadIndex == 0)
    {
        uint finished;
        InterlockedAdd(indirectBuffer[1].groupCountY , 1 , finished);
        if(finished + 1 == push.groups)
        {
            uint count;
            InterlockedAdd(indirectBuffer[1].groupCountX , 0 , count);
            const uint overflow = (count > push.capacity) ? (count - push.capacity) : 0u;   // the meshlets that did not fit into the slots
            count = min(count , push.capacity);                       // more than the slots can not be drawn

            uint instances;
            InterlockedAdd(indirectBuffer[1].groupCountZ , 0 , instances);
            indirectBuffer[2].groupCountX = count;                    // the visible meshlets
            indirectBuffer[2].groupCountY = instances;                // the visible instances ( the object passed the culling )
            indirectBuffer[2].groupCountZ = overflow;                 // > 0 : slotsBuffer is too small

            indirectBuffer[1].groupCountX = count;                    // the task shader reads it
            indirectBuffer[0].groupCountX = (count + TASK_GROUP_SIZE - 1) / TASK_GROUP_SIZE;
        }
    }
}
