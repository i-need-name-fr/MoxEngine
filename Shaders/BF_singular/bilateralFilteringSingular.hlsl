#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_BUFFERS_INCLUDED 0
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#define MOX_SCENE_IMAGES_INCLUDED 1
#include "../../include/moxSourceCluster/SceneImages.hlsl"

// the weight of the normals : pow( dot( N , N' ) , p ) . p is made from the ANGLE at which the weight is 0.5 : cos( theta ) ^ p = 0.5  ->  p = ln( 0.5 ) / ln( cos( theta ) ) .
// the farther the pixel , the bigger the area that it covers , and the normals of the neighbours of a curved surface differ more : the angle grows with the depth , so p falls
//   t = 1 - exp( -depth / REF ) : 0 near , -> 1 far . theta = lerp( NEAR , FAR , t ) . ( 20 degrees : p = 11 , 32 degrees : p = 4.2 )
static const float NORMAL_DEPTH_REF = 20.0f;               // meters : at this depth t = 0.63
static const float NORMAL_ANGLE_NEAR = 20.0f * PI / 180.0f;
static const float NORMAL_ANGLE_FAR = 32.0f * PI / 180.0f;

[[vk::push_constant]] struct{
    int isAO;
} push;

// SPIR-V cannot select a resource ( image ) at runtime through a local variable ( OpPhi of OpTypeImage is invalid )
// so we select the PIXEL , not the image
float readInput(int2 p)
{
    if(push.isAO) return ambientImage[p];
    return shadowImage[p];
}

void writeOutput(int2 p , float value)
{
    if(push.isAO) fAmbientImage[p] = value;
    else fShadowImage[p] = value;
}

struct Shape
{
    float3 normal;
    float3 position;
    float data;
    float depth;
    bool isSkybox;
};

groupshared Shape sharedShapes[144];

Shape readShape(const uint2 pixel , const bool outOfBorder) 
{
    Shape shape = (Shape)0;
    shape.isSkybox = outOfBorder;   // outside of the screen : the same as the sky , phase 2 skips it

    [branch] if(!outOfBorder)
    {
        if(pixelCheck[pixel] == COLOR_PIXEL)
        {
            shape.normal = normalImage[pixel].xyz;
            shape.position = positionImage[pixel].xyz;
            shape.depth = depthImage[pixel];
            shape.data = readInput(pixel);
        }
        else
        {
            shape.isSkybox = true;
        }
    }

    return shape;
}

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID , uint3 threadID : SV_GroupThreadID , uint linearThread : SV_GroupIndex){
    uint width , height;
    // all the screen images have the same size
    ambientImage.GetDimensions(width , height);
    bool outofBorder = false;
    if(id.x >= width || id.y >= height) outofBorder = true;   // >=, the last row/column is width-1

    const int2 pixel = int2(id.xy);
    const int2 maxCoord = int2(width , height) - 1;  

    bool isSkybox = false;

    if(!outofBorder)
    {
        if(pixelCheck[id.xy] != COLOR_PIXEL){
            writeOutput(pixel , 1.0f);
            isSkybox = true;
        }

        if(push.isAO ){
            [branch] if(features.AO == AO_NOT_REQUIRED){
                writeOutput(pixel , 1.0f);
                isSkybox = true;
            }
        }
    }

    const int2 origin = int2(id.xy) - int2(threadID.xy) - 2;

    for(uint k = linearThread ; k < 144 ; k += 64)
    {
        const int2 offset = int2(k % 12 , k /12 );
        const int2 nOrigin = origin + offset;
        const bool cellOutside = any(nOrigin < 0) || any(nOrigin > maxCoord);
        sharedShapes[k] = readShape(uint2(nOrigin) , cellOutside);
    }

    GroupMemoryBarrierWithGroupSync();

    if(isSkybox || outofBorder) return;

    const int2 centreCell = int2(threadID.xy) + 2;
    const Shape centre = sharedShapes[centreCell.y * 12 + centreCell.x];
    const float3 centerNormal = centre.normal;
    const float3 centerPos = centre.position;
    const float centerDepth = centre.depth;

    const float planeTolerance = 0.01f + 0.02f * centerDepth;

    const float depthT = 1.0f - exp(-centerDepth / NORMAL_DEPTH_REF);
    const float normalAngle = lerp(NORMAL_ANGLE_NEAR , NORMAL_ANGLE_FAR , depthT);
    const float normalPower = log(0.5f) / log(max(cos(normalAngle) , 1e-3f));

    float filtered = 0.0f;
    float weight = 0.0f;

    for(int dx = -2 ; dx <= 2 ; dx++){
        for(int dy = -2 ; dy <= 2 ; dy++){

            const int2 cell = centreCell + int2(dx , dy);   // always inside the 12 x 12 : the border is filled
            const Shape s = sharedShapes[cell.y * 12 + cell.x];
            if(s.isSkybox) continue;
            const float pInput = s.data;
            const float3 pNormal = s.normal;
            const float3 pPos = s.position;

            if(!isfinite(pInput)) continue;

            const float distSq = float(dx * dx + dy * dy) ;
            const float spatialW = exp(-distSq / 8.0f);
            const float normalW = pow(max(dot(centerNormal , pNormal) ,0.0f ) , normalPower);
            const float planeDistance = abs(dot(centerNormal , pPos - centerPos));
            const float depthW = exp(-planeDistance / planeTolerance);

            const float w = (dx == 0 && dy == 0) ? spatialW : (spatialW * normalW * depthW);

            weight += w;
            filtered += w * pInput;
        }
    }

    writeOutput(pixel , (weight > 0.0f) ? filtered / weight : 1.0f);
}