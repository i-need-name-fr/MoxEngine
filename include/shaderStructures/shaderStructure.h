#ifndef MOX_SHADER_STRUCTURES
#define MOX_SHADER_STRUCTURES

/*
#ifdef __cplusplus

#else

#endif
*/

#ifdef __cplusplus

    #include <glm/glm.hpp>
    #include <glm/gtc/type_ptr.hpp>
    #include <glm/gtc/matrix_transform.hpp>

#endif

#ifndef __cplusplus

float luminance(float3 color) { return dot(color, float3(0.2126, 0.7152, 0.0722)); }

#endif

struct Vertex{
#ifdef __cplusplus

    alignas(16) glm::vec3 position;
    alignas(16) glm::vec3 normal;
    alignas(16) glm::vec3 tangent;
    alignas(16) glm::vec3 bitangent;
    // 64
    alignas(16) glm::vec2 UV;
    
#else

    float3 position;
    float3 normal;

    float3 tangent;
    float3 bitangent;

    float2 UV;

#endif
};




// this all for LUT
#define TEXTURE_REQUIRED 1lu
#define COLOR_REQUIRED 0u

#define MAX_LIGHTS 64

// WE WILL BE CLEANING THE MOTION VECTOR IMAGE EVERY FRAME , if its non RT or PT 
#define SKYBOX_PIXEL 2.0f
#define COLOR_PIXEL 1.0f
#define UNDEFINED_PIXEL 0.0f

#define MAX_AO_ITERATION 64
static const float PI = 3.14159265f;
#define MAX_INSTANCE 15
// the number of the BOUNCES of the path tracer ( the secondary rays of PathTracing ) . the pipeline of the path tracer needs the recursion of MAX_PT_RAY_CAST + 2 : the hit of the
// primary ray is the level 1 , every bounce is one more , and the shadow ray of the last bounce is one more again
#define MAX_PT_RAY_CAST 4
// the depth of the pipeline of the ray tracing ( the hit , its reflection / GI / shadow ray , the shadow ray of the hit of a reflection : 3 are needed , the rest is a reserve )
#define MAX_RT_RAY_CAST 8
#define MAX_LIGHT_SOURCE 200

#define PT_REQUIRED 1
#define PT_NOT_REQUIRED 0

#define MOX_INDIRECT_DIVISOR_RESOLUTION 2ul
#define MOX_INDIRECT_JDU_DIVISOR_RESOLUTION 4ul
// cloudImage : 1 - the full resolution , 2 - the half
#define MOX_CLOUD_DIVISOR_RESOLUTION 1ul
#define MOX_JDU_TRAINING_REQUIRED 0 // 0 if its off , and 1 if its on
#define MOX_MUD_TRAINING_REQUIRED 0
#define MOX_SWAMP_TRAINING_REQUIRED 0

// the raw indirect goes into the pool of JDU and indirectImage is the full resolution teacher ( NKPD ) : JDU is trained or MUD is trained ( they are never trained together )
#if MOX_JDU_TRAINING_REQUIRED || MOX_MUD_TRAINING_REQUIRED
    #define MOX_INDIRECT_POOL_REQUIRED 1
#else
    #define MOX_INDIRECT_POOL_REQUIRED 0
#endif

// the camera moves by itself : any of the trainings
#if MOX_JDU_TRAINING_REQUIRED || MOX_MUD_TRAINING_REQUIRED || MOX_SWAMP_TRAINING_REQUIRED
    #define MOX_JDU_TRAINING_MOVING_REQUIRED 1 // rename later
#endif

#define MOX_JDU_DEBUG 0

#define MOX_JDU_NEURONS 64

#define MOX_JDU_INPUT 160

// the neurons of the two hidden layers of NKPD : the diffuse net and the indirect one ( the teacher of JDU ) . 32 , 64 or 128
#define MOX_NKPD_NEURONS 32
#define MOX_NKPD_INDIRECT_NEURONS 128

#define MOX_IS_SPECULAR_TYPE 1 // 0 is || and 1 is &&

/*

#if MOX_JDU_DEBUG

#else

#endif

*/

#define MOX_VALIDATION_REQUIRED 1

#define MOX_GPU_TIMERS_REQUIRED 1

#define MOX_TESSELLATION_REQUIRED 0

#define MOX_NKPD_RESOLUTION_DIVISOR 32ul

#define MOX_TRAINING_START 10.0f

#define MOX_TRAINING_MIN_FRAMES 32u

#define MOX_TRAINING_WARMUP_FRAMES 64u  

#define MOX_INDIRECT_JITTER_REQUIRED
#define MOX_JDU_FORCE_JITTER_REQUIRED 0

#define MOX_AMBIENT_IBL_MULTIPLIER 1.0f

#define SHADING_RATE_1x1 0    // без флагов = 1x1
#define SHADING_RATE_1x2 1    // Vertical2Pixels
#define SHADING_RATE_1x4 2    // Vertical4Pixels
#define SHADING_RATE_2x1 4    // Horizontal2Pixels
#define SHADING_RATE_2x2 5    // Vertical2Pixels | Horizontal2Pixels (1|4)
#define SHADING_RATE_2x4 6    // Vertical4Pixels | Horizontal2Pixels (2|4)
#define SHADING_RATE_4x1 8    // Horizontal4Pixels
#define SHADING_RATE_4x2 9    // Vertical2Pixels | Horizontal4Pixels (1|8)
#define SHADING_RATE_4x4 10   

struct InstanceData{
#ifdef __cplusplus

    uint32_t LUT_index;
    uint32_t meshDataIndex;
    uint32_t needsToBeDraw;
    uint32_t BLAS_index;

#else

    uint LUT_index;
    uint meshDataIndex;
    uint needsToBeDraw;
    uint BLAS_index;

#endif
};



struct MeshData{
#ifdef __cplusplus

    alignas(16) glm::vec3 boxMin;
    alignas(16) glm::vec3 boxMax;

    alignas(16) glm::vec3 boxCenter;

    float boxRadius;

    uint32_t firstVertex;
    uint32_t firstIndex;
    uint32_t indexCount;
    uint32_t instanceIndex;
    uint32_t geometryIndex;

#else

    float3 boxMin;
    float3 boxMax;

    float3 boxCenter;

    float boxRadius;

    uint firstVertex;
    uint firstIndex;
    uint indexCount;
    uint instanceIndex;
    uint geometryIndex;

#endif

    float padding0;
    float padding1;
};

struct LUT{
#ifdef __cplusplus

    alignas(16) glm::vec3 color;
    alignas(16) glm::vec3 emission;

    float roughness = 0.0f;
    float metallic = 0.0f;

    int32_t diffuseTextureID = 0;
    int32_t normalTextureID = 0;

    int32_t depthTextureID = 0;
    int32_t roughnessTextureID = 0;
    int32_t metallicTextureID = 0;
    int32_t isLightSource = 0;
    
    // the packed PBR map ( ARM ) : -1 ( NON_VALID_SLOT ) when there is none
    int32_t armTextureID = -1;
    // the map of the ambient occlusion
    int32_t aoTextureID = -1;

    // alpha test ( glTF alphaMode MASK ) : 1 - the pixels of the diffuse map with the alpha under alphaCutoff do not exist ( the raster discards them , the rays ignore the hit ) .
    // they take the 8 bytes of padding : the struct is still 80 bytes
    float alphaCutoff = 0.0f;
    int32_t alphaMode = 0;
    int32_t requiredDensity = false;

#else

    float3 color;
    float3 emission;

    float roughness;
    float metallic;
    int diffuseID;
    int normalID;

    int depthID;
    int roughnessTextureID;
    int metallicTextureID;
    int isLightSource;

    int armTextureID;
    int aoTextureID;

    float alphaCutoff;
    int alphaMode;
    int requiredDensity;
#endif

    float density;
    // for Surface Scattering

    float c;
    float sigma;

    float padding0;
    float padding1;
};

// this is for TextureInfo , since there are times when textures are deleted
#define NON_VALID_SLOT -1

// alignas(16) glm::vec3

struct GeneralInfo{
#ifdef __cplusplus

    glm::mat4 inverseProj;
    glm::mat4 inverseView;
    glm::mat4 projOnly;
    glm::mat4 viewOnly;
    glm::mat4 viewProj; 
    glm::mat4 invViewProj;
    glm::mat4 prevViewProj;
    glm::mat4 viewSkybox;

    alignas(16) glm::vec3 playerPosition;
    alignas(16) glm::vec3 playerDirection;

    float dt;
    uint32_t resolutionWidth;
    uint32_t resolutionHeight;
    uint32_t lightCount;
    uint32_t frameIndex;

    float playerFar;
    float playerNear;
    float exposure;

    uint32_t viewMode;


    float directWeight;
    float indirectWeight;
    uint32_t ambientInIndirect;

    uint32_t normalMapOpenGL;

    uint32_t ReBLUR;
    uint32_t ReLAX;
    uint32_t trainingIndex;   // the shader gets here the number of the frames of the accumulation of the ground truth ( 0 : the ordinary ReBLUR ) , see trainingFrames in Core
    float vignetteStrength;   // 0 : no vignette , 1 : the corners are black ( fills the padding before cullView , the size of the struct is the same )
    uint32_t toneMapper;      
    uint32_t toneMapperPad0;  // the explicit padding : cullView must start at a multiple of 16 in the C++ and in the HLSL version
    uint32_t toneMapperPad1;
    uint32_t toneMapperPad2;

    alignas(16) glm::mat4 cullView;
    alignas(16) glm::mat4 hizViewProj;
#else

    float4x4 inverseProj;
    float4x4 inverseView;
    float4x4 projOnly;
    float4x4 viewOnly;
    float4x4 viewProj;
    float4x4 invViewProj;
    float4x4 prevViewProj;
    float4x4 viewSkybox;

    float3 playerPosition;
    float3 playerDirection;

    float dt;

    uint resolutionWidth;
    uint resolutionHeight;
    uint lightCount;
    uint frameIndex;

    float playerFar;
    float playerNear;
    float exposure;

    uint viewMode;

    float directWeight;
    float indirectWeight;
    uint ambientInIndirect;

    uint normalMapOpenGL;

    uint ReBLUR;
    uint ReLAX;
    uint32_t trainingIndex;
    float vignetteStrength;
    uint toneMapper;
    uint toneMapperPad0;
    uint toneMapperPad1;
    uint toneMapperPad2;

    float4x4 cullView;
    float4x4 hizViewProj;
#endif
};

struct BloomInfo
{
    float threhold;
    float intensity;
    float range;
    float padding0;
};

// LEGACY
struct LightSource{
#ifdef __cplusplus

    alignas(16) glm::vec3 diffuse;
    alignas(16) glm::vec3 position;

    float lightLinear;
    float lightQuadratic;
    float lightRadius;

    float sourceRadius;

#else

    float3 diffuse;
    float3 position;

    float lightLinear;
    float lightQuadratic;
    float lightRadius;

    float sourceRadius;

#endif
};

struct VSM_params{
#ifdef __cplusplus
    alignas(16) glm::mat4 viewSpaceMatrix;
    alignas(16) glm::vec3 playerPosition;

    float baseDistance;
    
    uint32_t virtualResolution;
    uint32_t pageSize;
    uint32_t maxClips;

    uint32_t width;
    uint32_t height;
    uint32_t poolWidthInPages;
    uint32_t physicalPoolResolution;
#else

        float4x4 viewSpaceMatrix;
    float3 playerPosition;
    
    float baseDistance;
    uint virtualResolution;
    uint pageSize;
    uint maxClips;

    uint width;
    uint height;

    uint poolWidthInPages;
    uint physicalPoolResolution;

#endif
};

#define MOX_RESTIR_TRUSTED_HISTORY 16
#define MOX_RESTIR_MAX_M 32u
#ifndef MOX_RSP_MIN_HISTORY
#define MOX_RSP_MIN_HISTORY 0.04f
#define MOX_RSP_OUTLIER_MIN_M 4u
#define MOX_RSP_OUTLIER_K 3.0f
#define MOX_RSP_OUTLIER_ADD 0.1f
#define MOX_RSP_LOSE_BLEND 0.1f
#endif

#define MOX_RSV_SPATIAL 2u
#define MOX_RSV_MAX_M 64u
#define MOX_RSV_MIN_HISTORY 0.02f   // the lowest blend of the candidate
#define MOX_RSV_LOSE_BLEND 0.05f    // the blend of the candidate when the depth of the history is completely different
#define MOX_RSV_RADIANCE_BLEND 0.1f // the blend of the candidate when its radiance is completely different from the history
#define MOX_RSV_WEIGHT_MIN 0.25f    // the direction weight is never 0
#define MOX_RSV_DEPTH_SCALE 4.0f    // the relative difference of D that already counts as a "different" history

#define MOX_RESTIR_SPATIAL 3u
#define MOX_RESTIR_SPATIAL_NO_HISTORY 5u    // the pixel has no history : more neighbours ( see processSpatial )
#define MOX_RESTIR_NO_HISTORY_RADIUS 1.5f   // ... and the radius is bigger in this many times
#define MOX_RESTIR_SPATIAL_M_CAP 4u
#define MOX_RSP_GROUP_NEIGHBOURS 4u          // RT indirect : the new samples of this frame from the group 8 x 8 ( groupshared ) , 0 : off

#ifndef MOX_RESTIR_DISTANCE_RADIUS
    #define MOX_RESTIR_DISTANCE_RADIUS 0
#endif

#define MOX_RESTIR_RADIUS 8.0f
#define MOX_RESTIR_DISTANCE_BASE_RADIUS 16.0f
#define MOX_RESTIR_DISTANCE_MAX_RADIUS 64.0f

#ifndef __cplusplus
// defined below : the methods of ReservoirRSP need them ( HLSL does not see a function that is declared later )
float2 octahedralEncode(float3 dir);
float3 octahedralDecode(float2 uv);
#endif

#define MOX_HRC_GRID_SIZE 1.0f
#define MOX_HRC_GRID_X 50.0f
#define MOX_HRC_GRID_Y 30.0f
#define MOX_HRC_GRID_Z 50.0f


struct ReservoirRSP
{
#ifdef __cplusplus
    alignas(16) glm::vec4 radiance; // a is for valid or not
#else
    float4 radiance;

#endif

    uint32_t uv;
    float W;
    float weightSum;
    uint32_t M;
#ifndef __cplusplus
    void update2(ReservoirRSP a , const float canW , const float quality , const float randomValue)
    {
        const float w = canW * (a.radiance.a == 1.0f ? 1.0f : 0.5f);
        const bool noHistory = (M == 0u);

        const float3 lumK = float3(0.2126f , 0.7152f , 0.0722f);
        const float lumOld = dot(radiance.xyz , lumK);
        const float lumNew = dot(a.radiance.xyz , lumK);
        const float d = saturate(length(radiance.xyz - a.radiance.xyz) / (lumOld + lumNew + 0.01f));

        if(M > 0u && M < MOX_RESTIR_TRUSTED_HISTORY)
        {
            const float noise = rsqrt(max(float(M) , 1.0f));                
            const float t = smoothstep(noise , noise + 0.35f , d);          
            const float k = lerp(1.0f , 1.0f / float(M) , t);               
            weightSum *= k;
            M = max(1u , uint(float(M) * k + 0.5f));
        }

        const float base = saturate(float(a.M) / float(max(M + a.M , 1u)));
        const float alpha = noHistory ? 1.0f : min(1.0f , max(max(base * quality , MOX_RSP_MIN_HISTORY) , MOX_RSP_LOSE_BLEND * d * quality));

        float3 candidate = a.radiance.xyz;
        if(M >= MOX_RSP_OUTLIER_MIN_M)
        {
            const float maxLum = lumOld * MOX_RSP_OUTLIER_K + MOX_RSP_OUTLIER_ADD;
            if(lumNew > maxLum) candidate *= maxLum / max(lumNew , 1e-4f);
        }
        radiance.xyz = lerp(radiance.xyz , candidate , alpha);

        M = min(M + a.M , MOX_RESTIR_MAX_M);
        weightSum += w;
        if(noHistory || (weightSum > 0.0f && weightSum * randomValue < w))
        {
            uv = a.uv;
        }
    }

    float3 getDirection()
    {
        const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
        return octahedralDecode(octUV);
    }

    void storeDir(const float3 dir)
    {
        const float2 octUV = saturate(octahedralEncode(dir));
        uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
    }
#endif
};

struct ReservoirRSV
{
#ifdef __cplusplus
    alignas(16) glm::vec4 radiance; // last w is the T in formula color * T + radiance (fog)
#else
    float4 radiance;


    float3 getDirection()
    {
        const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
        return octahedralDecode(octUV);
    }

    void storeDir(const float3 dir)
    {
        const float2 octUV = saturate(octahedralEncode(dir));
        uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
    }

    // this = the history , a = the candidate . the biased EMA like update2 of ReservoirRSP , but the color difference is replaced by two weights :
    // directionW ( the candidate looks the same way as the history : it is safer to merge ) and depthW ( the D of the history differs : the history is stale )
    // quality < 1.0f makes the blend softer
    void update(ReservoirRSV a , const float quality , const float randNumber)
    {
        // we are not going to be using K as for blending , since the radiance isnt a "COLOR"
        // its a scattering of light, it should be smth to lerp actually , therefore we are going to be
        // using depthW and directionW

        // NOTE: system is still going to be similar to EMA with biased format,  since volume
        // is noisy and for multiscattering we should not choose singular D ( distance from player to pixel's position)
        // since it will produce even more noise , therefore the only solution is to make it EMA

        // valid = the category of the pixel : 1 = geometry , 0 = skybox . they have different distances , so they are never mixed
        if(a.M == 0u) return;                    // nothing was sampled in the candidate
        if(M > 0u && valid != a.valid) return;

        if(M == 0u)
        {
            radiance = a.radiance;
            D = a.D;
            uv = a.uv;
            M = a.M;
            valid = a.valid;
            return;
        }

        // the share of the candidate in the history
        const float baseAlpha = saturate(float(a.M) / float(max(M + a.M , 1u)));

        // never 0 : the blend is allowed to be weak , but never to stop
        const float directionW = lerp(MOX_RSV_WEIGHT_MIN , 1.0f , saturate(dot(getDirection() , a.getDirection())));

        // 0 when the D is the same , 1 when it differs a lot
        const float depthW = saturate(abs(a.D - D) / max(D + a.D , 1e-3f) * MOX_RSV_DEPTH_SCALE);

        // the difference of the whole radiance : the fog ( xyz , relative ) and T ( w , it is already 0..1 ) . apart , or T ( near 1 ) would hide the change of the fog
        const float fogW = saturate(length(radiance.xyz - a.radiance.xyz) / (length(radiance.xyz) + length(a.radiance.xyz) + 0.01f));
        const float radianceW = max(fogW , saturate(abs(radiance.w - a.radiance.w)));

        // the history grows the trust in itself ( baseAlpha falls ) , a different direction lowers the candidate , a different depth or radiance lifts it ( the history is stale )
        const float stale = max(MOX_RSV_LOSE_BLEND * depthW , MOX_RSV_RADIANCE_BLEND * radianceW);
        const float alpha = min(1.0f , max(max(baseAlpha * directionW * quality , MOX_RSV_MIN_HISTORY) , stale * quality));

        radiance = lerp(radiance , a.radiance , alpha);   // w is T , it goes with the fog
        D = lerp(D , a.D , alpha);
        if(randNumber < alpha) uv = a.uv;                 // the direction can not be lerped , it is taken stochastically

        M = min(M + a.M , MOX_RSV_MAX_M);
    }
#endif

    uint32_t M;
    uint32_t uv;

    float D;
    uint32_t valid;
};

struct ReservoirSS
{
#ifdef __cplusplus
    alignas(16) glm::vec3 radiance;
    alignas(16) glm::vec3 position;
    alignas(16) glm::vec3 normal;
    
#else
    float3 radiance;
    float3 position;
    float3 normal;
#endif

    float W;
    int32_t M;
    float metallic;
    float roughness;

    float weightSum;
    uint32_t valid;

    float padding0;
    float padding1;

#ifdef __cplusplus
    inline static constexpr uint32_t maxM = 64;
#else
    // HLSL does not accept `inline static` with a value ( it has to be static const )
    static const uint maxM = 64;
    static const uint maxR = 5.0f;


#endif

    void update(ReservoirSS can , const float canW , uint32_t canM , float rnd)
    {
        M += canM;
        weightSum += canW;
        if(weightSum > 0.0f && rnd * weightSum < canW)
        {

            const float minHistoryK = 0.5f;
#ifdef __cplusplus
            const float weight = glm::max(glm::dot(can.normal , normal) , 0.0f);
#else
            const float weight = saturate(dot(can.normal , normal));
#endif

#ifdef __cplusplus
            radiance = glm::mix(radiance , can.radiance * weight , 1.0f / float(M));
#else
            radiance = lerp(radiance , can.radiance * weight , 1.0f / float(M));
#endif      
            position = can.position;
            normal = can.normal;
        }
    }


};

#define MOX_RESTIR_PT_HIT_COMMITTED 1.0f
#define MOX_RESTIR_PT_NON_HIT_COMMITTED 0.0f
#define MOX_RESTIR_PT_HISTORY_K 0.9f
#define MOX_MIS_INCLUDED 1


struct ReservoirPT
{
#ifdef __cplusplus

    alignas(16) glm::vec4 normal;
    alignas(16) glm::vec3 position;
    alignas(16) glm::vec3 nextDir;
    alignas(16) glm::vec3 radiance;
    
    uint32_t M;
#else

    float4 normal;
    float3 position;
    float3 nextDir;
    float3 radiance;

    uint M;

    void update(ReservoirPT can , float weight , uint canM , float randValue)
    {
        weightSum += weight;
        M += canM;
        // same guarded form as ReservoirDI::update - no division by a possibly zero weightSum
        if(weightSum > 0.0f && randValue * weightSum < weight){
            position = can.position;

            const float nW = saturate(dot(can.nextDir , nextDir));
            radiance = lerp(radiance , can.radiance * nW , 1.0f / float(M));
            nextDir = can.nextDir;
            hD = can.hD;
            normal = can.normal;
            // the roughness of the sample point travels with the sample : it tells if the sample can be moved to another pixel
        }
    }

    void update2(ReservoirPT a , const float canW , const float quality , const float randomValue)
    {
        const float w = canW * (a.normal.a == 1.0f ? 1.0f : 0.5f);
        const bool noHistory = (M == 0u);

        const float3 lumK = float3(0.2126f , 0.7152f , 0.0722f);
        const float lumOld = dot(radiance.xyz , lumK);
        const float lumNew = dot(a.radiance.xyz , lumK);
        const float d = saturate(length(radiance.xyz - a.radiance.xyz) / (lumOld + lumNew + 0.01f));

        if(M > 0u && M < MOX_RESTIR_TRUSTED_HISTORY)
        {
            const float noise = rsqrt(max(float(M) , 1.0f));                
            const float t = smoothstep(noise , noise + 0.35f , d);          
            const float k = lerp(1.0f , 1.0f / float(M) , t);               
            weightSum *= k;
            M = max(1u , uint(float(M) * k + 0.5f));
        }

        const float base = saturate(float(a.M) / float(max(M + a.M , 1u)));
        const float alpha = noHistory ? 1.0f : min(1.0f , max(max(base * quality , MOX_RSP_MIN_HISTORY) , MOX_RSP_LOSE_BLEND * d * quality));

        float3 candidate = a.radiance;
        if(M >= MOX_RSP_OUTLIER_MIN_M)
        {
            const float maxLum = lumOld * MOX_RSP_OUTLIER_K + MOX_RSP_OUTLIER_ADD;
            if(lumNew > maxLum) candidate *= maxLum / max(lumNew , 1e-4f);
        }
        radiance = lerp(radiance , candidate , alpha);

        M = min(M + a.M , MOX_RESTIR_MAX_M);
        weightSum += w;
        if(noHistory || (weightSum > 0.0f && weightSum * randomValue < w))
        {
            position = a.position;
            normal = a.normal;
            nextDir = a.nextDir;
            hD = a.hD;
        }
    }
#endif

    float weightSum;
    float W;
    float hD;

};


struct SunSource{
#ifdef __cplusplus

    alignas(16) glm::vec3 diffuse;
    // the size of the sun for the shadow : the half angle of the cone to the sun ( radians ) , the real sun is 0.00465 . the bigger , the softer the penumbra .
    // it sits in the padding after diffuse ( offset 12 ) : the offsets of direction ( 16 ) and intensity ( 28 ) did not move and the struct is still 32 bytes ,
    // so every shader that was compiled before sees the same layout
    float sourceRadius;
    alignas(16) glm::vec3 direction;
    // the strength of the sun ( the scalar of diffuse = color * intensity ) . it sits in the padding after direction ( offset 28 )
    float intensity;

#else

    float3 diffuse;
    float sourceRadius;
    float3 direction;
    float intensity;

#endif
};

struct ForwardPlusInfo{
#ifdef __cplusplus

    uint32_t totalLights;
    uint32_t TILE_SIZE;
    uint32_t TILE_PER_ROW;
    uint32_t TILE_TOTAL_AMOUNT;

    // a copy of GeneralFeatures::lightShadowFade for the Forward+ ( it has no features buffer ) : the lamp goes into the lists of the tiles with the
    // radius enlarged by it , so the lamp is there where its fading shadow still counts . appended at the END
    float lightShadowFade;

#else

    uint totalLights;
    uint TILE_SIZE;
    uint TILE_PER_ROW;
    uint TILE_TOTAL_AMOUNT;

    float lightShadowFade;

#endif
};

#define SSAO_REQUIRED 1
#define HBAO_REQUIRED 2
#define NAO_REQUIRED 3
#define RSSAO_REQUIRED 4
#define RHBAO_REQUIRED 5
#define AO_NOT_REQUIRED 0

#define DEFAULT_MODE 0
#define ALBEDO_MODE 1
#define NORMAL_MODE 2
#define DEPTH_MODE 3
#define METALLIC_MODE 4
#define ROUGHNESS_MODE 5

// the indirect light alone ( SSDO / SSGI / DDGI / SSR ) , without the direct light
#define INDIRECT_MODE 6

// the ambient occlusion after the bilateral filter ( 1 = nothing covers the pixel , darker = more covered )
#define AO_MODE 7

// the shadow after the bilateral filter ( 1 = lit , darker = in the shadow , red = more than 1 ) : the number that PostProcess multiplies the direct light by
#define SHADOW_MODE 8

#define DIFFUSE_MODE 9
#define SPECULAR_MODE 10
#define HDR_RAW_MODE 11
#define OBJECT_AO_MODE 12
// the frame counts of the temporal accumulation of ReBLUR : R = the diffuse , G = the indirect ( 0 black .. 64 frames white ) . the noise stays when the camera stands still : is the history accumulated at all ?
#define HISTORY_COUNT_MODE 13
// the tests of the temporal pass for the pixel ( the same as ReBLUR_temporal ) : R = the old pixel is on the screen , G = the position is the same ( < 5 cm ) and the old pixel is not the sky , B = the normal is the same . white = the history is valid
#define HISTORY_TEST_MODE 14

// how many modes the R key cycles through ( 0 .. OBJECT_AO_MODE )
#define TOTAL_VIEW_MODES 15

struct GeneralFeatures{
#ifdef __cplusplus

    uint32_t AO;
    uint32_t AO_iteration;
    float AOradius;
    float AO_intens;

    uint32_t indirectMode;

    // the number of the rays of the soft shadows : of the lamp and of the sun ( 0 - that source does not trace )
    float shadowThickness;
    uint32_t RT;
    uint32_t PT;

    uint32_t ReBLUR;
    uint32_t ReLAX;

    uint32_t NRC;
    uint32_t NRCFull;
    uint32_t currentMode;
    uint32_t randomValues;
    uint32_t volumentricFog;
    float IndirectShare;
    float maxDepth;
    uint32_t ReSTIR;
    float lightShadowFade;
    uint32_t skyboxSampleCount;
    float sunShadowFade;

    uint32_t NKPD;
    uint32_t NKPDTrain;
    uint32_t ReSTIRSSS;

    uint32_t Tesselation;

    // the multiplier of the sigma of the subsurface scattering of EVERY material ( ReSTIR SSS ) : 1 = the sigma of the material , the bigger the wider the scattering ( the debug : to see the effect on a scene of meters ) .
    // the two floats after it are the padding : the HLSL constant buffer is rounded to 16 bytes , the size of the C++ structure is now 28 words = 112 bytes , the same
    float sssScale;
    uint32_t bloomRequired;
    float maxEV;
    float minEV;
    float lowCount;
    float highCount;
    // the dust : the volume of Volumentric is made as DUST ( no fog : only the light of the sun and the lamps in the air , added to the picture ) . it replaces the fog while it is on
    uint32_t dustMode;
    uint32_t RSP;
    uint32_t RSPPT;
    uint32_t CSM;
    uint32_t RSV;
    uint32_t useLichen;
    uint32_t viewLichen;
    uint32_t resetLichen;
    uint32_t MUD;
    uint32_t cloudsRequired;
    float roughnessScale;
    uint32_t SWAMP;   // PostProcess takes diffuse and indirect from the results of SWAMP
    uint32_t JDU;     // the indirect of the frame is denoised by JDU
    uint32_t MOSS;
    uint32_t MOSSPT;
    uint32_t MOSSRSP;
    uint32_t viewMOSS;   // 0 off , 1 the probes and texels , 2 the radiance of the cache , 3 the length of the history , 4 what is valid , 5 MOSS or RSP ( indirectImage )
#else

    uint AO;
    uint AO_iteration;
    float AOradius;
    float AO_intens;

    uint indirectMode;

    float shadowThickness;
    uint RT;
    uint PT;

    uint32_t ReBLUR;
    uint32_t ReLAX;

    uint NRC;
    uint32_t NRCFull;

    uint currentMode;

    uint randomValues;
    uint volumentricFog;

    float IndirectShare;
    float maxDepth;

    uint ReSTIR;

    float lightShadowFade;

    uint skyboxSampleCount;

    float sunShadowFade;

    uint32_t NKPD;
    uint32_t NKPDTrain;
    uint32_t ReSTIRSSS;

    uint32_t Tesselation;

    float sssScale;
    uint32_t bloomRequired;
    float maxEV;
    float minEV;
    float lowCount;
    float highCount;
    uint dustMode;
    uint32_t RSP;
    uint32_t RSPPT;
    uint32_t CSM;
    uint32_t RSV;
    uint32_t useLichen;
    uint32_t viewLichen;
    uint32_t resetLichen;
    uint32_t MUD;
    uint32_t cloudsRequired;
    float roughnessScale;
    uint32_t SWAMP;   // PostProcess takes diffuse and indirect from the results of SWAMP
    uint32_t JDU;     // the indirect of the frame is denoised by JDU
    uint32_t MOSS;
    uint32_t MOSSPT;
    uint32_t MOSSRSP;
    uint32_t viewMOSS;   // 0 off , 1 the probes and texels , 2 the radiance of the cache , 3 the length of the history , 4 what is valid , 5 MOSS or RSP ( indirectImage )
#endif
};

struct FogVolume{
#ifdef __cplusplus

    alignas(16) glm::vec3 center;
    alignas(16) glm::vec3 halfExtent;
    alignas(16) glm::vec3 albedo;

    float density;
    float feather;
    float g;
    float gridSize;
    float heightFallOff;
    float fogBaseHeight;

    glm::vec3 color;

    // the DUST ( see dustMode ) : the density ( 1 / m ) , the strength of the light , the scale of the noise ( 1 / m ) , the speed of the wind ( m / s ) , the time of the wind ( s , the CPU adds dt ) , the anisotropy
    float dustDensity;
    float dustIntensity;
    float dustScale;
    float dustSpeed;
    float dustTime;
    float dustG;
    float dustPadding0;
    float dustPadding1;

#else

    float3 center;
    float3 halfExtent;
    float3 albedo;

    float density;
    float feather;
    float g;
    float gridSize;
    float heightFallOff;
    float fogBaseHeight;

    float3 color;

    float dustDensity;
    float dustIntensity;
    float dustScale;
    float dustSpeed;
    float dustTime;
    float dustG;
    float dustPadding0;
    float dustPadding1;

#endif
};

struct SkyViewData{
    float cameraHeight;
    float sunCosZenith;
    float sunCosAzimuth;
    float sunSinAzimuth;
};




/*
#ifdef __cplusplus

#else

#endif
*/

// new world light grid
//  INFO : basically i dont want to make forward plus , but instead i want to make a BHV system for world space 

#define MOX_AREA_LIGHT_TYPE_UNDEFINED 0ul
#define MOX_AREA_LIGHT_TYPE_SQUARE 1ul
#define MOX_AREA_LIGHT_TYPE_DISK 2ul
#define MOX_AREA_LIGHT_TYPE_SPHERE 3ul

namespace lg{

    // basically 32.0f is enough for our grid , since we dont want to render smth out 
    #ifdef __cplusplus
        // grid size is how far in each direction we can see the light , X Y Z 
        inline static constexpr float GRID_SIZE = 32.0f;
        // each grid is a position , and that position has its own size , for example we will be using 8.0f
        // more than enough i think , but if its needed , i will do more
        inline static constexpr float GRID_CELL_SIZE = 4.0f;
        inline static constexpr float GRID_CELL_OFFSET = 18.0f;
        inline static constexpr uint32_t MAX_LIGHT_PER_CELL = 64ul;
    #else
        static const float GRID_SIZE = 32.0f;
        static const float GRID_CELL_SIZE = 4.0f;
        static const uint MAX_LIGHT_PER_CELL = 64ul;
        static const float GRID_CELL_OFFSET = 18.0f;

    #endif

    #ifdef __cplusplus
        inline static constexpr uint32_t MAX_LIGHT_SOURCES = 4096ul;
    #else
        static const uint MAX_LIGHT_SOURCES = 4096ul;
    #endif


    struct LightSource{
    #ifdef __cplusplus

        alignas(16) glm::vec3 diffuse;
        alignas(16) glm::vec3 position;
        alignas(16) glm::vec3 direction;
        uint32_t type;
    #else
        float3 diffuse;
        float3 position;
        float3 direction;
        uint type;
    #endif
        float radius;

        float sourceRadius; // now source radius is about radius of light itself , it defines the directions UV for area light 
        float Linear;
        float Quadratic;
    };

    // idea is like this , there is a new Buffer , LightBufferIndices
    // main goal is to minimaze the loop for finding the suitable light , instead we will be using BVH algorithm
    #ifdef __cplusplus
        using LightSourceIndex = int32_t;
    #else
        typedef int LightSourceIndex;
    #endif

    struct LightCell{
    #ifdef __cplusplus

        alignas(16) glm::vec3 position;
        uint32_t totalLightCount;
        int32_t lightIndices[MAX_LIGHT_PER_CELL];
        
    #else

        float3 position;
        uint totalLightCount;
        uint lightIndices[MAX_LIGHT_PER_CELL];

    #endif

        float padding0;
        float padding1;
    };

    struct GridCascadeInfo{
    #ifdef __cplusplus
        uint32_t totalLightCells;
        int32_t totalLightCount;
    #else
        uint totalLightCells;
        uint totalLightCount;
    #endif
        float padding0;
        float padding1;        
    };
}

namespace ms
{
    // general data for meshlets

    // the meshlets for the mesh shader : 64 vertices and 124 triangles ( the size that NVIDIA advises ) . the output of the mesh shader is this size : MESH_OUT_* in meshShader.hlsl . meshopt needs the number of the triangles to be a multiple of 4 .
    // SMALL meshlets ( 32 and 12 ) were made for the tessellation ( MOX_TESSELLATION_REQUIRED ) : the LOD 4 makes 16 triangles and 15 vertices of every triangle , 12 triangles give 192 and 180 . with the tessellation OFF they only make too many groups of the mesh shader
    // the models have to be loaded again after the change : the meshlets are built at the load
#ifdef __cplusplus
    inline static constexpr uint32_t MAX_BOUND_TRIANGLE_COUNT = 124ul;
    inline static constexpr uint32_t MAX_BOUND_VERTEX_COUNT = 64ul;
#else
    static const uint MAX_BOUND_TRIANGLE_COUNT = 124ul;
    static const uint MAX_BOUND_VERTEX_COUNT = 64ul;
#endif

    struct GeometryData
    {
#ifdef __cplusplus
        uint32_t firstMeshletIndex;
        uint32_t firstMeshletVertex;
        uint32_t meshletCount;
        uint32_t meshletOffset;

#else
        uint firstMeshletIndex;
        uint firstMeshletVertex;
        uint meshletCount;
        uint meshletOffset;

#endif
        float padding0;
        float padding1;
        float padding2;
        float padding3;
    };

    struct Meshlet
    {
#ifdef __cplusplus
        uint32_t firstVertex;
        uint32_t firstIndex;
        uint32_t vertexCount;
        uint32_t indexCount;
#else
        uint firstVertex;
        uint firstIndex;
        uint vertexCount;
        uint indexCount;
#endif

    };

    struct MeshletBound
    {
#ifdef __cplusplus
        // xyz - center , w = radius
        alignas(16) glm::vec4 sphere;
        // xyz - axis , w = cutoff
        alignas(16) glm::vec4 cone;
#else
        float4 sphere;
        float4 cone;
#endif  

    };
}

/*
#ifdef __cplusplus

#else

#endif
*/

#define MOX_NRC_NON_VALID_SAMPLE 99.0f
#define MOX_NRC_VALID_SAMPLE 0.0f
#define MOX_NRC_MAX_BOUNCE_COUNT 3ul
#define MOX_NRC_MAX_HASH_GRID_SIZE 4ul
#define MOX_NRC_HASH_GRID_F 2ul
#define MOX_NRC_RESOLUTION_DIVISOR 16ul

#define MOX_MUD_LEVEL_COUNT 3u
#define MOX_SWAMP_LEVEL_COUNT 3u

namespace AI
{
    struct Parameter
    {
        float w;
        float m;
        float v;
        float grad;
    };

    struct ptrData
    {
        uint64_t pWeightBuffer;
        uint64_t pGradBuffer;
    };

    struct OffsetData
    {
        uint32_t INFERENCE_W_OFFSET;
        uint32_t BIAS_OFFSET;
        uint32_t TRAINING_W_OFFSET;
        uint32_t INFERENCE_WEIGHT_SIZE;
        uint32_t BIAS_SIZE;
        uint32_t TRAINING_WEIGHT_SIZE;

        uint32_t BIAS_GRAD_OFFSET;
        uint32_t BIAS_PARAM_INDEX;
    };

    namespace MUD
    {
        struct Weights
        {
            float data1;
            float data2;
            float data3;
            float data4;

        #if MOX_MUD_TRAINING_REQUIRED
            float data5;
            float data6;
            float data7;
            float data8;
        #endif

#ifndef __cplusplus
            // the use of the 32 bytes ( inference : only the first 16 ) : data1 .. data4 = z of the 8 neurons ( 8 halves , 2 in a word ) , data5 .. data8 = dz of the same neurons ( 8 halves ) .
            // the forward pass writes the whole struct ( dz = 0 ) , the backward pass writes only its own half : read the struct , store , write it back ( the pixel is owned by the thread ) .
            // the values have to be in the range of half : the callers cut them ( z : clampFinite , dz : the scale of the loss )
            static float packHalves(const float a , const float b){return asfloat(f32tof16(a) | (f32tof16(b) << 16));}
            static float2 unpackHalves(const float word){const uint bits = asuint(word); return float2(f16tof32(bits & 0xFFFFu) , f16tof32(bits >> 16));}

            void storeZ(const float z[8])
            {
                data1 = packHalves(z[0] , z[1]);     data2 = packHalves(z[2] , z[3]);     data3 = packHalves(z[4] , z[5]);     data4 = packHalves(z[6] , z[7]);
            }

            void getZ(out float z[8])
            {
                float2 p = unpackHalves(data1); z[0] = p.x;  z[1] = p.y;
                p = unpackHalves(data2);        z[2] = p.x;  z[3] = p.y;
                p = unpackHalves(data3);        z[4] = p.x;  z[5] = p.y;
                p = unpackHalves(data4);        z[6] = p.x;  z[7] = p.y;
            }

        #if MOX_MUD_TRAINING_REQUIRED
            void storeDZ(const float dz[8])
            {
                data5 = packHalves(dz[0] , dz[1]);   data6 = packHalves(dz[2] , dz[3]);  data7 = packHalves(dz[4] , dz[5]);  data8 = packHalves(dz[6] , dz[7]);
            }

            void getDZ(out float dz[8])
            {
                float2 p = unpackHalves(data5);  dz[0] = p.x;  dz[1] = p.y;
                p = unpackHalves(data6);         dz[2] = p.x;  dz[3] = p.y;
                p = unpackHalves(data7);         dz[4] = p.x;  dz[5] = p.y;
                p = unpackHalves(data8);         dz[6] = p.x;  dz[7] = p.y;
            }
        #else
            void storeDZ(const float dz[8]){}
            void getDZ(out float dz[8]){dz = (float[8])0;}
        #endif
#endif
        };

        struct Cascade
        {
            uint32_t width;
            uint32_t height;
            uint32_t offset;
            float padding1;
        };  

        struct GeneralInfo
        {
    #ifdef __cplusplus
            uint32_t width; // not required , however adam need it 
            uint32_t height; // not required , however adam need it 
            uint32_t validCount;
            uint32_t stepCount;
    #else
            uint width;
            uint height;
            uint validCount;
            uint stepCount;
    #endif

            float loss;           // the sum of the loss of the samples of the current window ( backstep )
    #ifdef __cplusplus
            uint32_t lossCount;   // how many samples are in the sum
            float lossReport;     // the mean loss of the LAST full window ( training.hlsl )
            uint32_t lossStep;    // the step of Adam when lossReport was made
    #else
            uint lossCount;
            float lossReport;
            uint lossStep;
    #endif
        };
    }

    namespace SWAMP
    {
        // z of the 8 neurons of one pixel of a slot ( 8 halves ) , the training : + dz ( 8 halves ) . the same as MUD::Weights
        struct Weights
        {
            float data1;
            float data2;
            float data3;
            float data4;

        #if MOX_SWAMP_TRAINING_REQUIRED
            float data5;
            float data6;
            float data7;
            float data8;
        #endif

#ifndef __cplusplus
            static float packHalves(const float a , const float b){return asfloat(f32tof16(a) | (f32tof16(b) << 16));}
            static float2 unpackHalves(const float word){const uint bits = asuint(word); return float2(f16tof32(bits & 0xFFFFu) , f16tof32(bits >> 16));}

            void storeZ(const float z[8])
            {
                data1 = packHalves(z[0] , z[1]);     data2 = packHalves(z[2] , z[3]);     data3 = packHalves(z[4] , z[5]);     data4 = packHalves(z[6] , z[7]);
            }

            void getZ(out float z[8])
            {
                float2 p = unpackHalves(data1); z[0] = p.x;  z[1] = p.y;
                p = unpackHalves(data2);        z[2] = p.x;  z[3] = p.y;
                p = unpackHalves(data3);        z[4] = p.x;  z[5] = p.y;
                p = unpackHalves(data4);        z[6] = p.x;  z[7] = p.y;
            }

        #if MOX_SWAMP_TRAINING_REQUIRED
            void storeDZ(const float dz[8])
            {
                data5 = packHalves(dz[0] , dz[1]);   data6 = packHalves(dz[2] , dz[3]);  data7 = packHalves(dz[4] , dz[5]);  data8 = packHalves(dz[6] , dz[7]);
            }

            void getDZ(out float dz[8])
            {
                float2 p = unpackHalves(data5);  dz[0] = p.x;  dz[1] = p.y;
                p = unpackHalves(data6);         dz[2] = p.x;  dz[3] = p.y;
                p = unpackHalves(data7);         dz[4] = p.x;  dz[5] = p.y;
                p = unpackHalves(data8);         dz[6] = p.x;  dz[7] = p.y;
            }
        #else
            void storeDZ(const float dz[8]){}
            void getDZ(out float dz[8]){dz = (float[8])0;}
        #endif
#endif
        };

        struct OutputWeights
        {
            float data1;   // diffuse features 0 , 1
            float data2;   // diffuse features 2 , 3
            float data3;   // indirect features 0 , 1
            float data4;   // indirect features 2 , 3

            float data5;   // alpha diffuse , alpha indirect

            uint32_t depth_skypixel; // first bit defines is it skypixel or not, other 7 is for depth
            uint32_t normal;
            

#ifndef __cplusplus
            static float packHalves(const float a , const float b){return asfloat(f32tof16(a) | (f32tof16(b) << 16));}
            static float2 unpackHalves(const float word){const uint bits = asuint(word); return float2(f16tof32(bits & 0xFFFFu) , f16tof32(bits >> 16));}

            void store(const float4 diffuseFeatures , const float4 indirectFeatures , const float2 alpha , const float depth , const float pixelData , const float3 surfaceNormal)
            {
                data1 = packHalves(diffuseFeatures.x , diffuseFeatures.y);     data2 = packHalves(diffuseFeatures.z , diffuseFeatures.w);
                data3 = packHalves(indirectFeatures.x , indirectFeatures.y);   data4 = packHalves(indirectFeatures.z , indirectFeatures.w);
                data5 = packHalves(alpha.x , alpha.y);
                // the geometry of the pixel : the spatial pass reads it with the features
                packDepth(depth , pixelData);
                normal = pack(surfaceNormal);
            }

            float4 diffuseFeatures(){return float4(unpackHalves(data1) , unpackHalves(data2));}
            float4 indirectFeatures(){return float4(unpackHalves(data3) , unpackHalves(data4));}
            float2 alpha(){return unpackHalves(data5);}   // x : diffuse , y : indirect

            float3 unpack(uint32_t uv)
            {
                const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
                return octahedralDecode(octUV);
            }

            uint32_t pack(float3 data)
            {
                const float2 octUV = saturate(octahedralEncode(data));
                uint32_t uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
                return uv;
            }

            void packDepth(const float depth , const float pixelType)
            {
                const uint32_t isColor = pixelType == COLOR_PIXEL ? 1u : 0u;
                depth_skypixel = (asuint(depth) << 1) | isColor;       // знак ушёл, в младшем бите флаг
            }

            float2 unpackDepth()
            {
                const float p = (depth_skypixel & 1u) != 0u ? COLOR_PIXEL : SKYBOX_PIXEL;
                const float depth = asfloat(depth_skypixel >> 1);      // знак вернулся нулём
                return float2(p , depth);
            }
#endif
        };

        struct Cascade
        {
            uint32_t width;
            uint32_t height;
            uint32_t offset;
            float padding1;
        };

        struct GeneralInfo
        {
    #ifdef __cplusplus
            uint32_t width;
            uint32_t height;
            uint32_t validCount;
            uint32_t stepCount;
    #else
            uint width;
            uint height;
            uint validCount;
            uint stepCount;
    #endif

            float loss;           // the sum of the loss of the samples of the current window
    #ifdef __cplusplus
            uint32_t lossCount;   // how many samples are in the sum
            float lossReport;     // the mean loss of the LAST full window
            uint32_t lossStep;    // the step of Adam when lossReport was made
    #else
            uint lossCount;
            float lossReport;
            uint lossStep;
    #endif
        };
    }

    namespace JDU
    {
        struct GeneralData
        {
    #ifdef __cplusplus
            uint32_t width;
            uint32_t height;
            uint32_t validCount;
            uint32_t stepCount;

            float loss;           // the sum of the relative MSE of the valid samples of the current window ( the backstep adds it : the float atomic add )
            uint32_t lossCount;   // how many samples are in the sum
            float lossReport;     // the mean loss of the LAST full window ( trainingShader makes it every JDU_LOSS_WINDOW steps ) : the CPU only reads it
            uint32_t lossStep;    // the step of Adam when lossReport was made

            uint32_t catCount[4];         // the samples of the window by the group : 0 = the history is valid ( validUV ) , 1 = there is no history ( disocclusion , out of the screen ) ,
                                          // 2 = the teacher ( NKPD ) has a long history in this pixel ( sure ) , 3 = it has not ( unsure : its signal is noisy ) . every sample is in one of 0 , 1 and in one of 2 , 3
            uint32_t catCountReport[4];   // the same for the last full window
    #else
            uint width;
            uint height;
            uint validCount;
            uint stepCount;

            float loss;
            uint lossCount;
            float lossReport;
            uint lossStep;

            uint catCount[4];
            uint catCountReport[4];
    #endif

            // for the log : the same window and the same samples as the loss
            float lumSum;         // the sum of the luminance of the ideal ( the scale of the data )
            float lumReport;      // the mean of it for the last window
            float baseSum;        // the sum of the loss of the raw cell without the net ( the cell of the pool copied to the pixel ) : what the net has to beat
            float baseReport;     // the mean of it for the last window

            float catLoss[4];         // the sums of the loss by the group ( see catCount )
            float catBase[4];         // the sums of the loss of the raw cell by the group
            float catLossReport[4];   // the means for the last full window
            float catBaseReport[4];
        };
    }

    namespace NRC
    {   

        struct TrainingSample
        {
    #ifdef __cplusplus
            alignas(16) glm::vec3 radiance;
            alignas(16) glm::vec3 position;
            alignas(16) glm::vec3 normal;
    #else
            float3 radiance;
            float3 position;
            float3 normal;
    #endif

            float valid;
        };

        // one wheel of the net / one entry of the hash grid : 16 bytes , the apply pass reads and writes it as one float4

        struct HashGridInfo
        {
    #ifdef __cplusplus
            uint32_t T;
            uint32_t offset;
    #else
            uint T;
            uint offset;
    #endif
            // meters , the finer levels are not whole numbers
            float cellSize;
            float padding1;
        };

        struct HashGridResult
        {
            float data[MOX_NRC_HASH_GRID_F * MOX_NRC_MAX_HASH_GRID_SIZE];
        };

    #ifdef __cplusplus
        // the ADDRESSES of the buffers of the net for the shader ( the uniform buffer NrcPointers of coopVector.hlsl , 4 x 8 bytes ) :
        // the matrix operations of the cooperative vector take a pointer , not a descriptor
        struct Pointers
        {
            uint64_t hiddenWeights;   // neuronHiddenBuffer : W1 and b1 ( float16 , the layout of the cooperative vector )
            uint64_t outputWeights;   // neuronPerChannelBuffer : W2 and b2
            uint64_t hiddenGrads;     // neuronHiddenGradBuffer : the gradients of W1 and b1
            uint64_t outputGrads;     // neuronPerChannelGradBuffer : the gradients of W2 and b2
        };
    #endif

        struct GeneralData
        {
    #ifdef __cplusplus
            uint32_t width;
            uint32_t height;
            uint32_t validCount;
            uint32_t stepCount;
    #else
            uint width;
            uint height;
            uint validCount;
            uint stepCount;
    #endif

            float loss;
            float padding0;
            float padding1;
            float padding2;
        };
    }

    namespace NKPD
    {
        // the same role as AI::NRC::GeneralData : stepCount is the step of Adam ( the bias correction ) , validCount is the number of the valid samples of the batch ( the gradient is divided by it )
        struct GeneralData
        {
    #ifdef __cplusplus
            uint32_t width;
            uint32_t height;
            uint32_t validCount;
            uint32_t stepCount;
    #else
            uint width;
            uint height;
            uint validCount;
            uint stepCount;
    #endif

            float loss;
            float padding0;
            float padding1;
            float padding2;
        };
    }
}

#define MOX_CSM_MAX_CASCADE 4
// the cascades 0 .. 2 look along the sun . the last one looks DOWN from above the player ( the top down depth for the sky visibility : is there anything above the point ? )
#define MOX_CSM_SKY_CASCADE 3
#define MOX_CSM_RESOLUTION 2048

namespace CSM
{
    struct CascadeInfo
    {
#ifdef __cplusplus
        glm::mat4 model;
#else
        float4x4 model;
#endif
        uint32_t index;
        float distance;
        float height;
        float padding1;
    };
}

#define MOX_RSP_PROBE_RESOLUTION_DIVISOR 3
#define MOX_RSP_PROBE_BUILD_SIZE 4
#define MOX_RSP_PROBE_SPACING (MOX_INDIRECT_DIVISOR_RESOLUTION * MOX_RSP_PROBE_RESOLUTION_DIVISOR * MOX_RSP_PROBE_BUILD_SIZE)
#define MOX_RSP_RAY_CAST_REQUIRED 2ul
#define MOX_RSP_SPATIAL_DIRECTION 1ul   
#define MOX_RSP_SPATIAL_PROBE 2
#define MOX_RSP_TEMPORAL_PROBE_RADIUS 2u   // the history of a probe texel : 1 = 2x2 probes of the previous frame , 2 = 4x4

#define MOX_RSP_MAX_LUM 10.0f

#define MOX_RSP_MAX_M 32u
#define MOX_RSP_TRUSTED_HISTORY (MOX_RSP_MAX_M / 4u)

#define MOX_RSP_NORMAL_W_REQUIRED 1
#define MOX_RSP_PLANE_W_REQUIRED 1       // the distance of the point from the plane of the probe
#define MOX_RSP_TEXEL_W_REQUIRED 1       // the tent of the texels around the direction ( the kernel )
#define MOX_RSP_DIRECTION_W_REQUIRED 1   // the cosine between the direction and the direction of the texel
#define MOX_RSP_CONFIDENCE_REQUIRED 0    // the result is darkened where the weights are small ( weightSum / idealSum )

#define MOX_RSP_MISS_WEIGHT 0.5f

#define MOX_RSP_DISTANCE_RETURN 0.1f
#define MOX_RSP_MIN_HISTORY 0.04f

#define MOX_RSP_OUTLIER_MIN_M 4u
#define MOX_RSP_OUTLIER_K 3.0f
#define MOX_RSP_OUTLIER_ADD 0.1f

#define MOX_RSP_LOSE_BLEND 0.1f

namespace RSP
{   

    struct RSPGeneralInfo
    {
        uint32_t atlasWidth;
        uint32_t atlasHeight;
        uint32_t probesPerX;
        uint32_t probesPerY;
    };

    struct Probe
    {
#ifdef __cplusplus
        alignas(16) glm::vec3 position;
        alignas(16) glm::vec3 normal;
#else
        float3 position;
        float3 normal;
#endif
        uint32_t valid;
    };

    struct Reservoir
    {
#ifdef __cplusplus
        alignas(16) glm::vec4 radiance;
#else
        float4 radiance;
#endif
        float weightSum;
        float W;
        uint32_t M;
        uint32_t didHit;

#ifndef __cplusplus
        void update(Reservoir a , const float canW , const float quality , const float randNum)
        {
            const float w = canW * (a.didHit ? 1.0f : MOX_RSP_MISS_WEIGHT);
            const bool noHistory = (M == 0u);

            const float3 lumK = float3(0.2126f , 0.7152f , 0.0722f);
            const float lumOld = dot(radiance.xyz , lumK);
            const float lumNew = dot(a.radiance.xyz , lumK);
            const float d = saturate(length(radiance.xyz - a.radiance.xyz) / (lumOld + lumNew + 0.01f));

            if(M > 0u && M < MOX_RSP_TRUSTED_HISTORY)
            {
                const float noise = rsqrt(max(float(M) , 1.0f));                
                const float t = smoothstep(noise , noise + 0.35f , d);          
                const float k = lerp(1.0f , 1.0f / float(M) , t);               
                weightSum *= k;
                M = max(1u , uint(float(M) * k + 0.5f));
            }

            const float base = saturate(float(a.M) / float(max(M + a.M , 1u)));
            const float alpha = noHistory ? 1.0f : min(1.0f , max(max(base * quality , MOX_RSP_MIN_HISTORY) , MOX_RSP_LOSE_BLEND * d * quality));

            float3 candidate = a.radiance.xyz;
            if(M >= MOX_RSP_OUTLIER_MIN_M)
            {
                const float maxLum = lumOld * MOX_RSP_OUTLIER_K + MOX_RSP_OUTLIER_ADD;
                if(lumNew > maxLum) candidate *= maxLum / max(lumNew , 1e-4f);
            }
            radiance.xyz = lerp(radiance.xyz , candidate , alpha);

            M = min(M + a.M , MOX_RSP_MAX_M);
            weightSum += w;
            if(noHistory)
            {
                radiance.w = a.radiance.w;
                didHit = a.didHit;
            }
            else if(weightSum > 0.0f && weightSum * randNum < w)
            {
                if(didHit && a.didHit)
                {
                    radiance.w = lerp(min(radiance.w , a.radiance.w) , a.radiance.w , MOX_RSP_DISTANCE_RETURN);
                }
                else if(a.didHit)
                {
                    radiance.w = a.radiance.w;   // the history was the sky : the hit wins
                }
                else if(!didHit)
                {
                    radiance.w = a.radiance.w;   // both are the sky : the sky distance of the candidate
                }
                didHit = didHit || a.didHit;
            }
        }
#endif

    };
}

#ifdef __cplusplus
    inline static uint32_t TILE_SIZE = 16;
#endif

namespace Lichen
{

#define MOX_LICHEN_PROBE_ALIVE_FLAG 1
#define MOX_LICHEN_PROBE_DEAD_FLAG 0
#define MOX_LICHEN_HASH_GRID_SIZE 100u
#define MOX_LICHEN_PROBES_PER_ROW 140u   // the amount of probes is its square
#define MOX_LICHEN_PROBE_BUILD_SIZE 16u
#define MOX_LICHEN_BILINEAR 1   // 1 : the 2x2 cells in the plane of the surface , 0 : only the cell of the point
#define MOX_LICHEN_REFRESH_CHANCE 0.1f   // 1 of 5 : a texel with a trusted cache is traced anyway , so the light can change
#define MOX_LICHEN_GEOMETRY_TRACE_CHANCE 0.2f   // 1 of 5 : sun / sky are traced and saved even with a trusted texel
#define MOX_LICHEN_NEW_HISTORY 1u   // a pixel with a history not longer than this shows the cache , the reservoir is written as usual
#define MOX_LICHEN_NEW_SAMPLES 8u   // directions of the cache that are averaged for such a pixel ( no rays )
#define MOX_LICHEN_REQUEST_CHANCE 0.125f   // the chance of a RSP probe to ask for a Lichen probe
#define MOX_LICHEN_MIN_DISTANCE 60.0f
#define MOX_LICHEN_MAX_M 40.0f
#define MOX_LICHEN_TRUSTED_M MOX_LICHEN_MAX_M / 2.0f

    struct GeneralInfo
    {

        int32_t probeCount;

        int32_t freeCount; // amount of allocated probes
        int32_t requestedCount; // amount of request probes

        float buildSize;
        
        uint32_t atlasWidth;
        uint32_t atlasHeight;
    };

    struct Probe
    {
    #ifdef __cplusplus

        alignas(16) glm::vec3 position;
        float radius;
        alignas(16) glm::vec3 normal;
        uint32_t flag;

    #else
        float3 position;
        float radius;
        float3 normal;
        uint32_t flag;
    #endif
    };

    struct Shape
    {
    #ifdef __cplusplus
        alignas(16) glm::vec3 position;
    #else
        float3 position;

        float3 getDirection()
        {
            const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
            return octahedralDecode(octUV);
        }

        void storeDir(const float3 dir)
        {
            const float2 octUV = saturate(octahedralEncode(dir));
            uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
        }
    #endif
        uint32_t uv;
    };

    struct Reservoir
    {
        uint32_t radiance;
        uint32_t M;
        uint32_t skyVisible;
        uint32_t skyDir;
        uint32_t sunShadow;
        uint32_t sunDirection;

        uint32_t savedGeometry;
        uint32_t face;   // of the sun / sky fields : 0 empty , 1..6 the side of the cell they were written from

    #ifndef __cplusplus

        bool savedSky()
        {
            const uint32_t check = 1 & savedGeometry;
            return check == 1 ? true : false;
        }

        bool savedSun()
        {
            const uint32_t check = 1 & (savedGeometry >> 1);
            return check == 1 ? true : false;
        }

        void setSkyStatus(bool saved)
        {
            savedGeometry = (savedGeometry & ~1u) | (saved ? 1u : 0u);
        }

        void setSunStatus(bool saved)
        {
            savedGeometry = (savedGeometry & ~2u) | (saved ? 2u : 0u);
        }

        float3 unpack(uint32_t uv)
        {
            const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
            return octahedralDecode(octUV);
        }

        uint32_t pack(float3 data)
        {
            const float2 octUV = saturate(octahedralEncode(data));
            uint32_t uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
            return uv;
        }

        // RGB9E5 : the radiance has a magnitude , pack() keeps only a direction . dither 0..1 : stochastic rounding for the EMA
        uint32_t packRadiance(float3 color , float dither)
        {
            const float3 c = clamp(color , 0.0f , 65408.0f);
            const float m = max(c.x , max(c.y , c.z));
            if(!(m > 0.0f)) return 0u;

            const int e = max(-16 , int(floor(log2(m)))) + 16;
            const uint3 v = min(uint3(c * exp2(float(24 - e)) + dither) , 511u);
            return v.x | (v.y << 9) | (v.z << 18) | (uint(e) << 27);
        }

        float3 unpackRadiance(uint32_t data)
        {
            return float3(data & 511u , (data >> 9) & 511u , (data >> 18) & 511u) * exp2(float(data >> 27) - 24.0f);
        }
    #endif
    };
}

// the distances are in meters
struct CloudInfo
{
    float cloudMinHeight;
    float cloudMaxHeight;
    float coverage;
    float density;          // extinction per meter

    float shapeScale;       // the size of one repeat of the texture
    float detailScale;
    float weatherScale;
    float detailStrength;

#ifdef __cplusplus
    glm::vec2 windDirection;    // XZ
#else
    float2 windDirection;
#endif
    float windSpeed;
    float anisotropy;       // g of the phase function

    unsigned int viewSteps;
    unsigned int lightSteps;
    float maxDistance;
    float padding;
};

#define MOX_MOSS_CASCADE_COUNT 6u
#define MOX_MOSS_BASE_BUILD_SIZE 8u
#define MOX_MOSS_BASE_TEXEL_SIZE 0.06f
#define MOX_MOSS_HASH_GRID_SIZE 40u // per axis , per cascade
#define MOX_MOSS_PROBE_DIVISOR 4u   // 1 pixel of 4x4 asks for a probe
#define MOX_MOSS_HASH_SLOTS_PER_PROBE 8u // size of the hash table : totalProbeCount * this
#define MOX_MOSS_HASH_SEARCH 6u     // slots looked through from the slot of the key
#define MOX_MOSS_FACE_COUNT 6u      // slots per cell : +X -X +Y -Y +Z -Z
#define MOX_MOSS_DIFF_LOW 0.2f      
#define MOX_MOSS_DIFF_HIGH 0.8f     
#define MOX_MOSS_SURFACE_EPS 0.001f 

namespace MOSS
{

    // requested shape of the probe
    struct RequestedShape
    {
    #if defined(__cplusplus)

        alignas(16) glm::vec3 position;

    #else
        float3 position;

        float3 unpack(uint32_t uv)
        {
            const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
            return octahedralDecode(octUV);
        }

        uint32_t pack(float3 data)
        {
            const float2 octUV = saturate(octahedralEncode(data));
            uint32_t uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
            return uv;
        }

    #endif

        uint32_t normal;

    };

    struct Probe
    {
    #if defined(__cplusplus)

        alignas(16) glm::vec3 position;

    #else
        float3 position;

        float3 unpack(uint32_t uv)
        {
            const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
            return octahedralDecode(octUV);
        }

        uint32_t pack(float3 data)
        {
            const float2 octUV = saturate(octahedralEncode(data));
            uint32_t uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
            return uv;
        }

    #endif

        uint32_t normal;

        int32_t cascadeIndex;
        int32_t valid;
        int32_t lastSeenFrame;
        float padding1;
    };


// how askMOSS reads the atlas : 1 = 4 texels ( bilinear ) , 0 = 1 texel
#define MOX_MOSS_BILINEAR_READ 0
#define MOX_MOSS_NO_ACCUMULATION_BIT (1u << 2u)
#define MOX_MOSS_SETTED_BASE_BIT     (1u << 3u)

    struct TexelReservoir
    {
    #if defined(__cplusplus)



    #else

        float3 unpack(uint32_t uv)
        {
            const float2 octUV = float2(float(uv & 0xFFFFu) , float(uv >> 16)) * (1.0f / 65535.0f);
            return octahedralDecode(octUV);
        }

        uint32_t pack(float3 data)
        {
            const float2 octUV = saturate(octahedralEncode(data));
            uint32_t uv = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
            return uv;
        }

    #endif

        int32_t normal;
        uint32_t accumulatedRadiance;
        uint32_t sunShadow;
        uint32_t sunDirection;

        uint32_t visibleSky;
        uint32_t skyDirection;
        uint32_t valid;
        uint32_t seed;
        uint32_t baseRadiance;

    #ifndef __cplusplus

        // bits 0..1 of sunShadow / visibleSky : the state . bits 2..31 : a float without its 2 lowest bits
        // sunShadow  : state 0 unknown , 1 lit , 2 shadowed . float : M
        // visibleSky : state 0 unknown , 1 open , 2 closed . float : the luminance of the sample of `seed`
        uint32_t packState(float value , uint32_t state) { return (asuint(value) & ~3u) | (state & 3u); }
        uint32_t packState(uint32_t value1, uint32_t value2 , uint32_t state) { return (asuint(value2) & ~4u) | (asuint(value1) & ~3u) | (state & 3u); }


        uint32_t getSunState() { return sunShadow & 3u; }
        uint32_t getSkyState() { return visibleSky & 3u; }
        float getM()           { return asfloat(sunShadow & ~3u); }
        uint32_t getNoAccumulationStatus()
        {
            return (visibleSky >> 2u) & 1u;
        }

        uint32_t getSettedBase()
        {
            return (visibleSky >> 3u) & 1u;
        }

        void setM(float value)       { sunShadow = packState(value , getSunState()); }
        void setNoAccumulationStatus(uint32_t value)
        {
            visibleSky = (visibleSky & ~MOX_MOSS_NO_ACCUMULATION_BIT) | ((value & 1u) << 2u);
        }

        void setSettedBase(uint32_t value)
        {
            visibleSky = (visibleSky & ~MOX_MOSS_SETTED_BASE_BIT) | ((value & 1u) << 3u);
        }


        bool savedSun() { return getSunState() != 0u; }
        bool savedSky() { return getSkyState() != 0u; }
        bool sunLit()   { return getSunState() == 1u; }
        bool skyOpen()  { return getSkyState() == 1u; }

        float3 getNormal()       { return unpack(normal); }
        float3 getSunDirection() { return unpack(sunDirection); }
        float3 getSkyDirection() { return unpack(skyDirection); }

        // RGB9E5 . dither 0..1 : stochastic rounding for the EMA
        uint32_t packRadiance(float3 color , float dither)
        {
            const float3 c = clamp(color , 0.0f , 65408.0f);
            const float m = max(c.x , max(c.y , c.z));
            if(!(m > 0.0f)) return 0u;

            const int e = max(-16 , int(floor(log2(m)))) + 16;
            const uint3 v = min(uint3(c * exp2(float(24 - e)) + dither) , 511u);
            return v.x | (v.y << 9) | (v.z << 18) | (uint(e) << 27);
        }

        float3 getTexelRadiance()
        {
            float M = getM();
            M = max(1.0f , M);
            const float3 result = (unpackRadiance(accumulatedRadiance) * (M -1.0f) + unpackRadiance(baseRadiance)) / M;
            return result;
        }

        float3 getTexelRadiance(const float M , const float3 accum , const float3 base)
        {
            const float3 result = (accum * (M -1.0f) + base) / M;
            return result;
        }

        float3 unpackRadiance(uint32_t data)
        {
            return float3(data & 511u , (data >> 9) & 511u , (data >> 18) & 511u) * exp2(float(data >> 27) - 24.0f);
        }


        void update(TexelReservoir a , const float3 N , inout float3 sum , inout float weightSum)
        {
            const bool validBase = a.getSettedBase() == 1 ? true : false;
            if(!validBase) return;
            const bool validAccum =  a.getNoAccumulationStatus() == 1 ? true : false;
            float3 rad = validAccum ?  a.getTexelRadiance() : a.unpackRadiance(a.baseRadiance);
            const float w = pow(saturate(dot(N , a.getNormal())) , 8.0f) * a.getM();
            
            sum += rad * w;
            weightSum += w;
        }

        bool applySpatial(const float3 sum , const float weightSum , const float randomValue)
        {
            const float alpha = saturate(1.0f - getM() / 4.0f);
            if(alpha <= 0.0f || weightSum <= 0.0f) return false;

            const float3 result = lerp(unpackRadiance(accumulatedRadiance) , sum / weightSum , alpha);
            accumulatedRadiance = packRadiance(result, randomValue);
            return true;
        }

        // usedTemporalSeed : the ray of `seed` was traced again . storeSeed : remember this ray for the next replay
        void update(uint32_t canSeed, const float ratio , float3 canRadiance , const float temporal , const float randomValue, bool usedTemporalSeed , bool storeSeed)
        {   
            const float newL = luminance(canRadiance);
            float M = getM();
            const bool settedBase = getSettedBase();
            const bool settedAccumulationStatus = getNoAccumulationStatus() == 1.0f;

            if(!settedBase)
            {
                setM(1.0f); // since the radiance is raw , no history is being used
                seed = canSeed;
                baseRadiance =  packRadiance(canRadiance , randomValue);
                setSettedBase(1);
                setNoAccumulationStatus(0);
                return;
            }

            // if there is no accumulated status , meaning that the history is empty
            // we will be using next candidate value
            if(!settedAccumulationStatus)
            {
                setM(1.0f); // since the radiance is raw , no history is being used
                accumulatedRadiance = packRadiance(canRadiance , randomValue);
                setNoAccumulationStatus(1);
                return;
            }

            float3 accumulatedColor = unpackRadiance(accumulatedRadiance);
            [branch] if(usedTemporalSeed)
            {
                const float oldL = luminance(unpackRadiance(baseRadiance));   // the same ray the last time
                const float diff = abs(newL - oldL) / max(max(newL , oldL) , 0.05f);
                const float W = smoothstep(MOX_MOSS_DIFF_LOW , MOX_MOSS_DIFF_HIGH , diff) * 0.8f;   // the part of the history to drop
                M *= 1.0f - W;
                accumulatedColor *= ratio;
            }


            M = min(M + 1.0f , temporal);
            const float3 result = lerp(accumulatedColor, canRadiance , 1.0f / M);
            accumulatedRadiance = packRadiance(result , randomValue);
            setM(M);

            // the seed and its radiance are changed only together
            if(usedTemporalSeed || storeSeed)
            {
                seed = canSeed;
                baseRadiance = packRadiance(canRadiance , randomValue);
            }

        }

    #endif
    };

    struct ScreenReservoir
    {
        uint32_t direction;
        uint32_t M;
        uint32_t radiance;
        float weightSum;

    #ifndef __cplusplus

        float3 getDirection()
        {
            const float2 octUV = float2(float(direction & 0xFFFFu) , float(direction >> 16)) * (1.0f / 65535.0f);
            return octahedralDecode(octUV);
        }

        void storeDir(float3 dir)
        {
            const float2 octUV = saturate(octahedralEncode(dir));
            direction = uint(octUV.x * 65535.0f + 0.5f) | (uint(octUV.y * 65535.0f + 0.5f) << 16);
        }

        // RGB9E5
        float3 getRadiance()
        {
            return float3(radiance & 511u , (radiance >> 9) & 511u , (radiance >> 18) & 511u) * exp2(float(radiance >> 27) - 24.0f);
        }

        void storeRadiance(float3 color , float dither)
        {
            const float3 c = clamp(color , 0.0f , 65408.0f);
            const float m = max(c.x , max(c.y , c.z));
            if(!(m > 0.0f)) { radiance = 0u; return; }

            const int e = max(-16 , int(floor(log2(m)))) + 16;
            const uint3 v = min(uint3(c * exp2(float(24 - e)) + dither) , 511u);
            radiance = v.x | (v.y << 9) | (v.z << 18) | (uint(e) << 27);
        }

        // the same scheme as ReservoirRSP::update2
        void update2(ScreenReservoir a , const float canW , const float quality , const float randomValue)
        {
            if(a.M == 0u) return;

            const float w = canW;
            const bool noHistory = (M == 0u);

            float3 current = getRadiance();
            const float3 incoming = a.getRadiance();
            const float lumOld = luminance(current);
            const float lumNew = luminance(incoming);
            const float d = saturate(length(current - incoming) / (lumOld + lumNew + 0.01f));

            if(M > 0u && M < MOX_RESTIR_TRUSTED_HISTORY)
            {
                const float noise = rsqrt(max(float(M) , 1.0f));
                const float t = smoothstep(noise , noise + 0.35f , d);
                const float k = lerp(1.0f , 1.0f / float(M) , t);
                weightSum *= k;
                M = max(1u , uint(float(M) * k + 0.5f));
            }

            const float base = saturate(float(a.M) / float(max(M + a.M , 1u)));
            const float alpha = noHistory ? 1.0f : min(1.0f , max(max(base * quality , MOX_RSP_MIN_HISTORY) , MOX_RSP_LOSE_BLEND * d * quality));

            float3 candidate = incoming;
            if(M >= MOX_RSP_OUTLIER_MIN_M)
            {
                const float maxLum = lumOld * MOX_RSP_OUTLIER_K + MOX_RSP_OUTLIER_ADD;
                if(lumNew > maxLum) candidate *= maxLum / max(lumNew , 1e-4f);
            }
            current = noHistory ? candidate : lerp(current , candidate , alpha);
            storeRadiance(current , frac(randomValue + 0.618034f));

            M = min(M + a.M , MOX_RESTIR_MAX_M);
            weightSum += w;
            if(noHistory || (weightSum > 0.0f && weightSum * randomValue < w))
            {
                direction = a.direction;
            }
        }

    #endif
    };

    struct Cascade 
    {
        uint32_t hashOffset;
        float cellSize;
        float minDistanceToCamera;
        float texelBase;
    };

    struct GeneralInfo
    {
        uint32_t width;
        uint32_t height;
        uint32_t totalProbeCount;

        int32_t requestedCount;
        int32_t freeCount;
        int32_t tempRequestedCount;

        uint32_t frustumCount;
        uint32_t probePerRow;
    };
}

#ifdef __cplusplus
    static_assert(sizeof(CloudInfo) == 64);
#endif

#ifndef __cplusplus


static const uint  AP_WIDTH  = 32; // screen X
static const uint  AP_HEIGHT = 32; // screen Y
static const uint  AP_SLICES = 32; // дистанция (froxel-слои)

static const float DEPTH_RANGE = 128000.0; // метров — максимальная дистанция froxel'а
// the size of one face of the skybox cube : has to be the same as AtmoScat::skyboxResolution ( include/moxSourceCluster/AtmoScat.hpp )
static const uint FACE_SIZE = 1024;
static const float PLANET_RADIUS     = 6371000.0;
static const float ATMOSPHERE_RADIUS = 6471000.0;
static const float H_RAYLEIGH = 8500.0;
static const float H_MIE      = 1200.0;
static const float3 BETA_RAYLEIGH_SCAT = float3(5.8e-6, 1.35e-5, 3.31e-5);
static const float  BETA_MIE_SCAT      = 4.0e-5;
static const float  BETA_MIE_ABS       = 4.4e-6;
static const uint   AP_STEPS = 20;

static const float FOG_NEAR = 0.01f;
static const float FOG_FAR  = 200.0f;

static const uint SKY_VIEW_STEPS = 32;

static const float OFFSET_PER_CASCADE = 10.0f;

static const uint MAX_SHADOW_FRAME = 6;

static const float SHADOW_HISTORY_TOLERANCE = 0.35f;

struct GeneralObjectInfo{
    
    float3 P;
    float3 N;
    float3 V;
    float3 albedo;
    
    float roughness;
    float metallic;
    uint LUT_index;
};


float3 offsetRay(float3 P , float3 N){
    const float scale = 0.001f + 0.003f * length(P - WorldRayOrigin());
    return P + N * scale;
}

// the same , but with the origin given by the caller : WorldRayOrigin() is NOT allowed in a ray generation shader ( VUID-WorldRayOriginKHR-04431 ) ,
// so a raygen passes the position of the camera : offsetRay(P , N , generalBuffer.playerPosition)
float3 offsetRay(float3 P , float3 N , float3 origin){
    const float scale = 0.001f + 0.003f * length(P - origin);
    return P + N * scale;
}

float lightShadowReach(const float distance , const float lightRadius , const float fade){
    const float outerRadius = lightRadius * (1.0f + max(fade , 0.0f));
    if(outerRadius <= lightRadius) return (distance <= lightRadius) ? 1.0f : 0.0f;
    return 1.0f - smoothstep(lightRadius , outerRadius , distance);
}

float3 sanitizeRadiance(const float3 color , const float maxValue){
    const float3 finite = float3(isfinite(color.x) ? color.x : 0.0f , isfinite(color.y) ? color.y : 0.0f , isfinite(color.z) ? color.z : 0.0f);
    return clamp(finite , 0.0f , maxValue);
}



uint bufferIndex(uint2 pixel , uint width , uint height){
    const uint2 clamped = min(pixel , uint2(width - 1u , height - 1u));
    return clamped.x + clamped.y * width;
}


uint rngNext(inout uint state){
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand(inout uint state){
    return float(rngNext(state)) * (1.0f / 4294967296.0f);
}

uint initSeed(uint2 pixel, uint frameIndex){
    uint seed = pixel.x * 1973u + pixel.y * 9277u + frameIndex * 26699u + 1u;
    rngNext(seed);
    return seed;
}

static uint2 g_noisePixel = uint2(0u , 0u);
static uint g_noiseFrame = 0u;
static uint g_noiseDimension = 0u;

void initNoise(uint2 pixel , uint frameIndex){
    g_noisePixel = pixel;
    g_noiseFrame = frameIndex;
    g_noiseDimension = 0u;
}

// interleaved gradient noise ( Jimenez ) : the values of the neighbours are far from each other , without a texture
float interleavedGradientNoise(float2 p){
    return frac(52.9829189f * frac(dot(p , float2(0.06711056f , 0.00583715f))));
}

float randNoise(){
    const uint d = g_noiseDimension++;
    const float2 p = float2(g_noisePixel);

    // in the picture : the dimensions 0..3 are the pattern , swapped and mirrored ( they do not repeat each other , the test gave a correlation 0 ) .
    // the next ones are a hash of the pixel : not blue any more , but still independent
    float spatial;
    if(d == 0u)      spatial = interleavedGradientNoise(p);
    else if(d == 1u) spatial = interleavedGradientNoise(p.yx);
    else if(d == 2u) spatial = interleavedGradientNoise(float2(-p.x , p.y));
    else if(d == 3u) spatial = interleavedGradientNoise(float2(p.y , -p.x));
    else{
        uint h = g_noisePixel.x * 1973u + g_noisePixel.y * 9277u + d * 26699u + 1u;
        spatial = float(rngNext(h) >> 8u) * (1.0f / 16777216.0f);
    }

    // in time : the R2 sequence ( the plastic number ) , in integers , so it is exact for any frame . the even and the odd dimensions are the two
    // coordinates of it , so a pair ( the two numbers of a direction ) covers the square evenly over the frames
    const uint alpha = ((d & 1u) == 0u) ? 3242174889u : 2447445414u;
    const float temporal = float((g_noiseFrame * alpha) >> 8u) * (1.0f / 16777216.0f);

    return frac(spatial + temporal);
}

float D_GGX(float NdotH , float roughness){
    const float a = roughness * roughness;
    const float a2 = a * a;   // was a * 2 - that is not the GGX alpha squared
    const float denum = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    // the divider has only the floor of a division by 0 : the old floor 0.0001 cut the peak of the highlight for roughness < 0.27 ( the peak is 1 / ( PI * a2 ) , 3000 at 0.1 )
    return a2 / max(denum * denum * PI , 1e-20f);
}

float3 F_fresnel(float3 F0 , float VdotH){
    return F0 + (1.0f - F0) * pow(1.0f - VdotH , 5.0f);
}

float G1_schlick(float NdotX , float k){
    return NdotX / (NdotX * (1.0f - k) + k);
}

float G_smith(float NdotV , float NdotL , float roughness){
    const float k_ambient = (roughness + 1) * (roughness + 1 ) / 8.0f;
    const float G1 = G1_schlick(NdotV , k_ambient);
    const float G2 = G1_schlick(NdotL , k_ambient);
    return G1 * G2;
}

float3x3 normalMatrix3x3(float3x3 m){
    const float3 r0 = m[0];
    const float3 r1 = m[1];
    const float3 r2 = m[2];

    const float3 c0 = cross(r1 , r2);
    const float3 c1 = cross(r2 , r0);
    const float3 c2 = cross(r0 , r1);

    const float det = dot(r0 , c0);
    // guard a degenerate (zero-scale / non-invertible) instance instead of
    // dividing by zero
    const float invDet = 1.0f / (abs(det) > 1e-8f ? det : 1e-8f);

    return float3x3(c0 , c1 , c2) * invDet;
}

float4x4 inverse(float4x4 m){
    const float a00 = m[0][0] , a01 = m[0][1] , a02 = m[0][2] , a03 = m[0][3];
    const float a10 = m[1][0] , a11 = m[1][1] , a12 = m[1][2] , a13 = m[1][3];
    const float a20 = m[2][0] , a21 = m[2][1] , a22 = m[2][2] , a23 = m[2][3];
    const float a30 = m[3][0] , a31 = m[3][1] , a32 = m[3][2] , a33 = m[3][3];

    const float b00 = a00 * a11 - a01 * a10;
    const float b01 = a00 * a12 - a02 * a10;
    const float b02 = a00 * a13 - a03 * a10;
    const float b03 = a01 * a12 - a02 * a11;
    const float b04 = a01 * a13 - a03 * a11;
    const float b05 = a02 * a13 - a03 * a12;
    const float b06 = a20 * a31 - a21 * a30;
    const float b07 = a20 * a32 - a22 * a30;
    const float b08 = a20 * a33 - a23 * a30;
    const float b09 = a21 * a32 - a22 * a31;
    const float b10 = a21 * a33 - a23 * a31;
    const float b11 = a22 * a33 - a23 * a32;

    const float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    const float invDet = 1.0f / (abs(det) > 1e-12f ? det : 1e-12f);

    float4x4 r;
    r[0][0] = ( a11 * b11 - a12 * b10 + a13 * b09) * invDet;
    r[0][1] = (-a01 * b11 + a02 * b10 - a03 * b09) * invDet;
    r[0][2] = ( a31 * b05 - a32 * b04 + a33 * b03) * invDet;
    r[0][3] = (-a21 * b05 + a22 * b04 - a23 * b03) * invDet;
    r[1][0] = (-a10 * b11 + a12 * b08 - a13 * b07) * invDet;
    r[1][1] = ( a00 * b11 - a02 * b08 + a03 * b07) * invDet;
    r[1][2] = (-a30 * b05 + a32 * b02 - a33 * b01) * invDet;
    r[1][3] = ( a20 * b05 - a22 * b02 + a23 * b01) * invDet;
    r[2][0] = ( a10 * b10 - a11 * b08 + a13 * b06) * invDet;
    r[2][1] = (-a00 * b10 + a01 * b08 - a03 * b06) * invDet;
    r[2][2] = ( a30 * b04 - a31 * b02 + a33 * b00) * invDet;
    r[2][3] = (-a20 * b04 + a21 * b02 - a23 * b00) * invDet;
    r[3][0] = (-a10 * b09 + a11 * b07 - a12 * b06) * invDet;
    r[3][1] = ( a00 * b09 - a01 * b07 + a02 * b06) * invDet;
    r[3][2] = (-a30 * b03 + a31 * b01 - a32 * b00) * invDet;
    r[3][3] = ( a20 * b03 - a21 * b01 + a22 * b00) * invDet;
    return r;
}

// is the material specular ( the reflection is traced , the lobe is sampled ) : MOX_IS_SPECULAR_TYPE 0 : metallic >= 0.7 OR roughness < 0.4 , 1 : metallic >= 0.7 AND roughness < 0.4
#define MOX_SPECULAR_METALLIC 0.7f
#define MOX_SPECULAR_ROUGHNESS 0.4f
#if MOX_IS_SPECULAR_TYPE
    #define MOX_IS_SPECULAR(roughness , metallic) ((metallic) >= MOX_SPECULAR_METALLIC && (roughness) < MOX_SPECULAR_ROUGHNESS)
#else
    #define MOX_IS_SPECULAR(roughness , metallic) ((metallic) >= MOX_SPECULAR_METALLIC || (roughness) < MOX_SPECULAR_ROUGHNESS)
#endif
bool isSpecularMode(const float roughness , const float metallic){ return MOX_IS_SPECULAR(roughness , metallic); }

// the same matrices as glm ( right handed , GLM_FORCE_DEPTH_ZERO_TO_ONE ) : the result goes into mul(M , float4(p , 1)) exactly like a glm matrix from a buffer .
// in HLSL m[row][column] , glm is m[column][row] : so the translation of glm ( Result[3][...] ) is the LAST COLUMN here
// glm::lookAt : center is a POINT ( eye + direction ) , not a direction
float4x4 lookAt(const float3 eye , const float3 center , const float3 up){
    const float3 f = normalize(center - eye);
    const float3 s = normalize(cross(f , up));
    const float3 u = cross(s , f);

    return float4x4( s.x ,  s.y ,  s.z , -dot(s , eye) ,
                     u.x ,  u.y ,  u.z , -dot(u , eye) ,
                    -f.x , -f.y , -f.z ,  dot(f , eye) ,
                     0.0f , 0.0f , 0.0f , 1.0f);
}

// glm::ortho ( orthoRH_ZO ) : the depth goes into [0 , 1] , zNear -> 0 , zFar -> 1
float4x4 ortho(const float left , const float right , const float bottom , const float top , const float zNear , const float zFar){
    return float4x4(2.0f / (right - left) , 0.0f , 0.0f , -(right + left) / (right - left) ,
                    0.0f , 2.0f / (top - bottom) , 0.0f , -(top + bottom) / (top - bottom) ,
                    0.0f , 0.0f , -1.0f / (zFar - zNear) , -zNear / (zFar - zNear) ,
                    0.0f , 0.0f , 0.0f , 1.0f);
}

void buildONB(float3 N , out float3 tangent , out float3 bitangent){
    const float3 up = (abs(N.y) < 0.999f ? float3(0.0f , 1.0f , 0.0f) : float3(1.0f , 0.0f , 0.0f));
    tangent = normalize(cross(up , N));
    bitangent = cross(N , tangent);
}

float3 randomInHemisphere(inout uint seed , float3 normal){
    const float rand1 = rand(seed);
    const float rand2 = rand(seed);

    const float phi = 2.0f * PI * rand2;
    const float cosTheta = sqrt(rand1);
    const float sinTheta = sqrt(1.0f - cosTheta * cosTheta);
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(normal , tangent , bitangent);
    return localDir.x * tangent + localDir.y * bitangent + localDir.z * normal;
}

// the same direction , but from randNoise() ( initNoise() first ) instead of the seed
float3 randomInHemisphere(float3 normal){
    const float rand1 = randNoise();
    const float rand2 = randNoise();

    const float phi = 2.0f * PI * rand2;
    const float cosTheta = sqrt(rand1);
    const float sinTheta = sqrt(1.0f - cosTheta * cosTheta);
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(normal , tangent , bitangent);
    return localDir.x * tangent + localDir.y * bitangent + localDir.z * normal;
}

// the i-th point of a Hammersley set of `count` points : the same points every time , evenly spread over the unit square ( no random )
float2 Hammersley(uint i , uint count){
    return float2((float(i) + 0.5f) / float(count) , float(reversebits(i)) * 2.3283064365386963e-10f);
}

// the same GGX half vector as GGX_halfVector , but from a given point xi of the unit square instead of two random numbers
float3 GGX_halfVectorFromXi(float2 xi , float3 normal , float roughness){
    const float phi = 2.0f * PI * xi.x;
    float a = roughness * roughness;
    float a2 = a * a ;
    const float cosTheta = sqrt(saturate((1.0f - xi.y) / max(1.0f + (a2 - 1.0f) * xi.y , 1e-6f)));
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(normal , tangent , bitangent);
    return normalize(localDir.x * tangent + localDir.y * bitangent + localDir.z * normal);
}

float3 GGX_halfVector(inout uint seed , float3 normal , float roughness){
    const float rand1 = rand(seed);
    const float rand2 = rand(seed);

    const float phi = 2.0f * PI * rand1;   // was rand2 - phi and cosTheta shared one draw
    float a = roughness * roughness;
    float a2 = a * a ;
    const float cosTheta = sqrt(saturate((1.0f - rand2) / max(1.0f + (a2 - 1.0f) * rand2 , 1e-6f)));
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(normal , tangent , bitangent);
    return normalize(localDir.x * tangent + localDir.y * bitangent + localDir.z * normal);
}

// the same half vector , but from randNoise() ( initNoise() first ) instead of the seed
float3 GGX_halfVector(float3 normal , float roughness){
    // two separate statements : the order of the arguments of a constructor is not promised
    const float rand1 = randNoise();
    const float rand2 = randNoise();
    return GGX_halfVectorFromXi(float2(rand1 , rand2) , normal , roughness);
}

float3 coneSamplingVector(inout uint seed , float3 L , float d, float r){
    const float rand1 = rand(seed);
    const float rand2 = rand(seed);

    const float phi = 2.0f * PI * rand2;
    const float sinAlpha = (r / max(d , r));
    const float cosAlpha = sqrt(saturate(1.0f - sinAlpha * sinAlpha));
    const float cosTheta = lerp(cosAlpha , 1.0f , rand1);
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float3 localDir = {sinTheta * cos(phi) , sinTheta * sin(phi) , cosTheta};

    float3 tangent , bitangent;
    buildONB(L , tangent , bitangent);
    return normalize(localDir.x * tangent + localDir.y * bitangent + localDir.z * L);
}

float3 specularSamplerWeight(float3 F , float G , float3 N , float3 V , float3 L){
    const float3 H = normalize(V + L);
    const float NdotV = max(dot(N , V) , 0.0001f);
    const float VdotH = max(dot(V , H) , 0.0001f);
    const float NdotH = max(dot(N , H) , 0.0001f);
    return F * G * VdotH / max(NdotH * NdotV , 0.0001f);
}

float3 computeLightNonMultiscatter(GeneralObjectInfo info, float3 L){
    // unclamped dots make F_fresnel blow up and G1_schlick divide by zero on
    // back facing geometry
    const float3 H = normalize(info.V + L);
    const float NdotL = max(dot(info.N , L) , 0.0001f);
    const float NdotH = max(dot(info.N , H) , 0.0001f);
    const float NdotV = max(dot(info.N , info.V) , 0.0001f);
    const float VdotH = max(dot(info.V , H) , 0.0001f);

    const float3 F0 = lerp(float3(0.04f , 0.04f , 0.04f), info.albedo , info.metallic);
    const float D = D_GGX(NdotH , info.roughness);
    const float3 F = F_fresnel(F0 , VdotH);
    const float G = G_smith(NdotV , NdotL , info.roughness);

    float3 directSpecular = (D * G * F) / max(4.0f * NdotL * NdotV , 0.0001f);

    const float3 kD = (1.0f - F) * (1.0f - info.metallic);
    const float3 diffuse = kD * info.albedo / PI;
    return (directSpecular + diffuse) * NdotL;
}

float2 octahedralEncode(float3 dir){
    dir /= (abs(dir.x) + abs(dir.y) + abs(dir.z));
    float2 result = dir.xy;
    if(dir.z < 0.0f){
        // signNotZero : sign() gives 0 for a component that is exactly 0 ( the direction ( 0 , 0 , -1 ) came back as ( 0 , 0 , 1 ) ) , the fold needs +1 there
        result = (1.0f - abs(dir.yx)) * float2((dir.x >= 0.0f) ? 1.0f : -1.0f , (dir.y >= 0.0f) ? 1.0f : -1.0f);
    }
    return result * 0.5f + 0.5f;

}

// the distance along a ray ( dir is a unit vector ) from a point INSIDE of a sphere to the point where the ray leaves it . 0 if the ray does not meet the sphere .
// Radiance Cascade : the interval of a ray of a cascade ends on the sphere of the next cascade , and the combine pass continues the ray from that point
float raySphereExit(float3 origin , float3 dir , float3 center , float radius){
    const float3 oc = origin - center;
    const float b = dot(oc , dir);
    const float c = dot(oc , oc) - radius * radius;
    const float discriminant = b * b - c;
    if(discriminant < 0.0f) return 0.0f;
    return max(-b + sqrt(discriminant) , 0.0f);
}

// the exact inverse of octahedralEncode : uv in [0 , 1] -> a unit direction
float3 octahedralDecode(float2 uv){
    const float2 f = uv * 2.0f - 1.0f;
    float3 n = float3(f.x , f.y , 1.0f - abs(f.x) - abs(f.y));
    // the lower hemisphere is folded over the corners of the square
    const float t = saturate(-n.z);
    n.x += (n.x >= 0.0f) ? -t : t;
    n.y += (n.y >= 0.0f) ? -t : t;
    return normalize(n);
}

// the alpha of the images of Radiance Cascade ( RCImages , rgba16f ) holds TWO things in the 16 bits of the half float :
//   the SIGN BIT  : the ray ended in a hit ( 1 ) or not ( 0 ) , the sky and the ray that left its interval are not a hit
//   the other 15 bits : the distance to the hit , meters ( the half float of the absolute value , it is exact enough up to MAX_HIT_DISTANCE )
// the cleared image ( 0 ) is " no hit , distance 0 " . the packed value is NOT a number to average : unpack the samples first , then mix the colours , the hit flags
// ( the coverage ) and the distances separately
namespace RC{

    // the half float ends at 65504
    static const float MAX_HIT_DISTANCE = 60000.0f;
    static const float MAX_RADIANCE_TOLERANCE = 0.35f;

    // the limits of the radiance of the cache ( per channel ) : what a ray brings is limited before it is stored , and what the hits take back from the cache of the last frame
    // ( the multi bounce ) is limited more strictly , so a firefly can not run in the loop
    static const float CACHE_MAX_RADIANCE = 32.0f;
    static const float FEEDBACK_MAX_RADIANCE = 4.0f;

    float packHit(const bool hit , const float distance){
        const float d = clamp(distance , 0.0f , MAX_HIT_DISTANCE);
        // the sign is set by the bits : it works for the distance 0 too ( -0.0 )
        return asfloat(asuint(d) | (hit ? 0x80000000u : 0u));
    }

    void unpackHit(const float packed , out bool hit , out float distance){
        hit = (asuint(packed) & 0x80000000u) != 0u;
        distance = abs(packed);
    }

    // which image of RCImages[] belongs to a cascade : the cascade 0 has TWO images ( ping pong : the images 0 and 1 ) , the cascades 1 .. N - 1 have one image each ( the images
    // 2 .. N ) . so the chain of a frame is  0 2 3 4 5  or  1 2 3 4 5 , it depends on the parity of the frame
    // imageIndex : the image that the cascade is written to / read from in THIS frame , prevImageIndex : the image of the cascade 0 of the LAST frame
    uint imageIndex(const uint cascadeID , const uint frameIndex){
        return (cascadeID == 0u) ? (frameIndex & 1u) : (cascadeID + 1u);
    }

    uint prevImageIndex(const uint frameIndex){
        return (frameIndex + 1u) & 1u;
    }
}

float3 sphericalFibonacci(uint i , uint numSamples){
    float phi = 2.0 * PI * frac(i * 0.618034f);   // 0.618034 - золотое сечение (или его обратное)
    float cosTheta = 1.0 - (2.0 * i + 1.0) / (2.0 * numSamples);
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);

    return float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

// `texture` was an unused parameter, and the X term used * instead of %
uint2 getProbePixelCoord(uint probeIndex , float2 UV , uint probeResolution, uint textureWidth){
    const uint probePerRow = max(textureWidth / probeResolution , 1u);
    const uint2 probeOrigin = uint2(probeIndex % probePerRow , probeIndex / probePerRow) * probeResolution;
    return probeOrigin + (uint2)(UV * (float)probeResolution);
}

float LinearizeDepth(float ndcDepth, float near, float far)
{
    return (near * far) / (far - ndcDepth * (far - near));
}

// the first 16 points are the classic set ( ReBLUR , ReLAX and NKPD use them as before ) , the other 112 : best candidate , min distance 0.15 . 128 : room for the windows of JDU / NKPD bigger than 16
static const float2 PoissonDisk[128] =
{
    float2(-0.94201624 , -0.39906216) , float2( 0.94558609 , -0.76890725) , float2(-0.09418410 , -0.92938870) , float2( 0.34495938 ,  0.29387760) ,
    float2(-0.91588581 ,  0.45771432) , float2(-0.81544232 , -0.87912464) , float2(-0.38277543 ,  0.27676845) , float2( 0.97484398 ,  0.75648379) ,
    float2( 0.44323325 , -0.97511554) , float2( 0.53742981 , -0.47373420) , float2(-0.26496911 , -0.41893023) , float2( 0.79197514 ,  0.19090188) ,
    float2(-0.24188840 ,  0.99706507) , float2(-0.81409955 ,  0.91437590) , float2( 0.19984126 ,  0.78641367) , float2( 0.14383161 , -0.14100790) ,
    float2(-0.76995030 ,  0.03334056) , float2( 0.99145847 , -0.25728352) , float2( 0.58503672 ,  0.63571208) , float2(-0.50198370 ,  0.66126889) ,
    float2( 0.14528056 , -0.59877792) , float2(-0.02610386 ,  0.47886495) , float2( 0.54969885 , -0.10319117) , float2(-0.61109255 , -0.55852042) ,
    float2(-0.23530751 , -0.05382868) , float2(-0.45488795 , -0.98754770) , float2( 0.67356179 ,  0.97663236) , float2( 0.04699267 ,  0.16487539) ,
    float2(-0.54601090 , -0.20740433) , float2(-0.34627210 , -0.71158125) , float2( 0.73906057 , -0.99213868) , float2( 0.99974939 ,  0.44842058) ,
    float2(-0.18433001 ,  0.72159239) , float2( 0.82249761 , -0.49318129) , float2(-0.52955124 ,  0.97549420) , float2(-0.66385475 ,  0.33076140) ,
    float2( 0.39659641 ,  0.99416633) , float2(-0.99132694 , -0.12597534) , float2( 0.60191467 , -0.74237843) , float2( 0.18158003 , -0.88441169) ,
    float2(-0.00155701 , -0.36871201) , float2(-0.99476043 , -0.66884060) , float2(-0.99786852 ,  0.72707015) , float2( 0.60368971 ,  0.37134172) ,
    float2( 0.28221884 , -0.38002132) , float2(-0.99922247 ,  0.17292685) , float2( 0.02335064 ,  0.99428919) , float2( 0.80935777 , -0.07360393) ,
    float2(-0.50472818 ,  0.05249048) , float2( 0.31073044 ,  0.55199417) , float2(-0.09742415 , -0.67166376) , float2( 0.31797671 ,  0.03762778) ,
    float2( 0.98316466 ,  0.99436598) , float2(-0.76069015 ,  0.67950420) , float2( 0.37709636 , -0.64738250) , float2(-0.30354930 ,  0.51698530) ,
    float2(-0.78606637 , -0.22401915) , float2( 0.56912943 ,  0.13280991) , float2( 0.71759809 , -0.28495077) , float2(-0.58918849 , -0.79257541) ,
    float2( 0.99865875 ,  0.07149182) , float2(-0.15334317 ,  0.29190502) , float2( 0.81947308 ,  0.58925667) , float2( 0.99634859 , -0.98608562) ,
    float2(-0.36444811 ,  0.82756924) , float2( 0.34659874 , -0.17068750) , float2( 0.42782443 ,  0.79088930) , float2(-0.98927868 , -0.99284448) ,
    float2(-0.47559889 , -0.40327855) , float2( 0.15342287 ,  0.36656272) , float2( 0.76335541 ,  0.78998655) , float2( 0.01531968 ,  0.67931681) ,
    float2(-0.06303970 , -0.16892793) , float2(-0.81578914 , -0.58365299) , float2(-0.34714832 , -0.21934923) , float2(-0.49138759 ,  0.46363293) ,
    float2(-0.64983600 , -0.99805248) , float2( 0.79275968 ,  0.37803383) , float2(-0.98569133 ,  0.99738808) , float2( 0.99819848 , -0.56446171) ,
    float2(-0.28524955 , -0.89855907) , float2(-0.73426677 , -0.40731754) , float2(-0.81684548 ,  0.21678378) , float2(-0.25887810 ,  0.13610682) ,
    float2(-0.62944746 ,  0.81731290) , float2( 0.96514070 ,  0.25637156) , float2( 0.21104778 ,  0.99162452) , float2( 0.49903432 , -0.28487099) ,
    float2( 0.78715459 , -0.67938997) , float2(-0.07164101 ,  0.02461096) , float2(-0.67973708 ,  0.51226363) , float2( 0.06176790 , -0.75649214) ,
    float2( 0.47797385 ,  0.49917840) , float2( 0.13810297 ,  0.55550573) , float2(-0.64383103 ,  0.15130950) , float2(-0.09730829 ,  0.87124456) ,
    float2( 0.34721925 , -0.82922128) , float2( 0.21654582 ,  0.17319825) , float2(-0.37772964 , -0.55078759) , float2( 0.59648491 ,  0.80158472) ,
    float2(-0.11395660 , -0.50308510) , float2( 0.11577093 ,  0.01952345) , float2( 0.79563922 , -0.84240845) , float2( 0.06113533 , -0.99939875) ,
    float2(-0.62872453 , -0.06281241) , float2( 0.97240365 , -0.09944579) , float2(-0.99281386 , -0.82770353) , float2( 0.95933631 , -0.41171918) ,
    float2( 0.59408654 , -0.90882590) , float2(-0.93086527 ,  0.02611991) , float2(-0.17392117 , -0.28328076) , float2(-0.74172055 , -0.73483902) ,
    float2( 0.67427117 ,  0.01073617) , float2( 0.83258347 ,  0.95241592) , float2( 0.67713169 , -0.55895587) , float2(-0.42056345 , -0.08185404) ,
    float2( 0.13731708 , -0.44080542) , float2( 0.00256287 ,  0.32002156) , float2( 0.68309658 ,  0.50457329) , float2(-0.33950362 ,  0.66463710) ,
    float2( 0.22184309 , -0.73274040) , float2(-0.23454298 , -0.60355922) , float2( 0.05400347 ,  0.83651108) , float2(-0.68284558 ,  0.99240639) ,
    float2(-0.15046783 ,  0.57242242) , float2( 0.38877478 , -0.49752885) , float2( 0.29266822 , -0.99983401) , float2(-0.99860229 ,  0.32401897)
};

#endif



#ifdef __cplusplus
    static_assert(alignof(Vertex) == 16, "Vertex alignment mismatch");
    static_assert(sizeof(Vertex) == 16 * 5 , "Vertex size must be around 48");
    static_assert(offsetof(Vertex , position) == 0 , "Vertex size must be around 48");
    static_assert(offsetof(Vertex , normal) == 16 , "offset for Vertex from 0 to normal must be around 16");
    static_assert(sizeof(LUT) % 16 == 0);
    static_assert(sizeof(LUT) % 16 ==0 , "");

#endif

#endif