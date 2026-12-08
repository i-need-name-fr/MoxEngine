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

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID){
    uint width , height;
    // all the screen images have the same size
    ambientImage.GetDimensions(width , height);

    if(id.x >= width || id.y >= height) return;   // >=, the last row/column is width-1

    const int2 pixel = int2(id.xy);
    const int2 maxCoord = int2(width , height) - 1;  

    if(pixelCheck[id.xy] != COLOR_PIXEL){
        writeOutput(pixel , 1.0f);
        return;
    }

    if(push.isAO ){
        [branch] if(features.AO == AO_NOT_REQUIRED){
            writeOutput(pixel , 1.0f);
            return;
        }
    }

    const float3 centerNormal = normalImage[pixel].xyz;
    const float3 centerPos = positionImage[pixel].xyz;
    const float centerDepth = depthImage[pixel];

    const float planeTolerance = 0.01f + 0.02f * centerDepth;

    const float depthT = 1.0f - exp(-centerDepth / NORMAL_DEPTH_REF);
    const float normalAngle = lerp(NORMAL_ANGLE_NEAR , NORMAL_ANGLE_FAR , depthT);
    const float normalPower = log(0.5f) / log(max(cos(normalAngle) , 1e-3f));

    float filtered = 0.0f;
    float weight = 0.0f;

    for(int dx = -2 ; dx <= 2 ; dx++){
        for(int dy = -2 ; dy <= 2 ; dy++){

            int2 nPixel = clamp(pixel + int2(dx , dy) , int2(0 , 0) , maxCoord);
            const float pInput = readInput(nPixel);
            if(!isfinite(pInput)) continue;
            const float3 pNormal = normalImage[nPixel].xyz;
            const float3 pPos = positionImage[nPixel].xyz;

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