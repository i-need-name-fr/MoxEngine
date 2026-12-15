#ifndef MOX_MUD_NET_INCLUDED
#define MOX_MUD_NET_INCLUDED

// the helpers that the forward and the backward passes of MUD both use ( the include of MUD.hlsl and CoopVec.hlsl has to be before )
struct Blob { uint data[1 << 20]; };
typedef vk::BufferPointer<Blob , 64> BufPtr;

float clampFiniteFloat(const float x)
{
    return isfinite(x) ? clamp(x , -float(coop::FP16_SAFE_LIMIT) , float(coop::FP16_SAFE_LIMIT)) : 0.0f;
}

Coop8 floatsToCoop8(const float h[8])
{
    return coop::construct8(float16_t(clampFiniteFloat(h[0])) , float16_t(clampFiniteFloat(h[1])) , float16_t(clampFiniteFloat(h[2])) , float16_t(clampFiniteFloat(h[3])) , float16_t(clampFiniteFloat(h[4])) , float16_t(clampFiniteFloat(h[5])) , float16_t(clampFiniteFloat(h[6])) , float16_t(clampFiniteFloat(h[7])));
}

// z of the 8 neurons of one pixel : Coop8 ( half ) -> Weights ( z in the first half of the struct ) . the values are cut so that a NaN or inf can not get into the training
AI::MUD::Weights fillWeights(const Coop8 z)
{
    const Coop8 safe = coop::clampFinite(z);
    float h[8];
    [unroll]
    for(uint i = 0 ; i < 8 ; i++) h[i] = float(coop::extractDynamic(safe , i));

    AI::MUD::Weights w = (AI::MUD::Weights)0;   // the half of dz is not used by the forward pass ( the buffer is cleaned once , the backward pass writes dz before it reads it )
    w.storeZ(h);
    return w;
}

Coop8 weightsToCoop8(AI::MUD::Weights w)
{
    float h[8];
    w.getZ(h);
    return floatsToCoop8(h);
}

AI::MUD::Weights floatsToWeights(const float h[8])
{
    float c[8];
    [unroll]
    for(uint i = 0 ; i < 8 ; i++) c[i] = clampFiniteFloat(h[i]);

    AI::MUD::Weights w = (AI::MUD::Weights)0;
    w.storeZ(c);
    return w;
}

// 9 vectors of 8 ( the window 3 x 3 , the pixel i is the numbers i * 8 .. i * 8 + 7 ) -> one vector of 72
#define COOP8_COMPONENTS(v) coop::extractDynamic(v , 0) , coop::extractDynamic(v , 1) , coop::extractDynamic(v , 2) , coop::extractDynamic(v , 3) , coop::extractDynamic(v , 4) , coop::extractDynamic(v , 5) , coop::extractDynamic(v , 6) , coop::extractDynamic(v , 7)
Coop72 buildCoop72(const Coop8 window[9])
{
    return coop::construct72(COOP8_COMPONENTS(window[0]) , COOP8_COMPONENTS(window[1]) , COOP8_COMPONENTS(window[2]) ,
                              COOP8_COMPONENTS(window[3]) , COOP8_COMPONENTS(window[4]) , COOP8_COMPONENTS(window[5]) ,
                              COOP8_COMPONENTS(window[6]) , COOP8_COMPONENTS(window[7]) , COOP8_COMPONENTS(window[8]));
}
#undef COOP8_COMPONENTS

void maskedSoftmax(const float logits[9] , const uint mask , out float weights[9])
{
    float maxLogit = -1e30f;
    [unroll]
    for(uint i = 0 ; i < 9 ; i++) if((mask & (1u << i)) != 0u) maxLogit = max(maxLogit , logits[i]);

    float sum = 0.0f;
    [unroll]
    for(uint k = 0 ; k < 9 ; k++)
    {
        weights[k] = (mask & (1u << k)) != 0u ? exp(logits[k] - maxLogit) : 0.0f;
        sum += weights[k];
    }

    const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    [unroll]
    for(uint j = 0 ; j < 9 ; j++) weights[j] *= inverse;
}

// the same for the kernel 4 x 4 of the output
void maskedSoftmax16(const float logits[16] , const uint mask , out float weights[16])
{
    float maxLogit = -1e30f;
    [unroll]
    for(uint i = 0 ; i < 16 ; i++) if((mask & (1u << i)) != 0u) maxLogit = max(maxLogit , logits[i]);

    float sum = 0.0f;
    [unroll]
    for(uint k = 0 ; k < 16 ; k++)
    {
        weights[k] = (mask & (1u << k)) != 0u ? exp(logits[k] - maxLogit) : 0.0f;
        sum += weights[k];
    }

    const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    [unroll]
    for(uint j = 0 ; j < 16 ; j++) weights[j] *= inverse;
}

#define LAYER_ROW(i) float16_t(data[(i) + 0]) , float16_t(data[(i) + 1]) , float16_t(data[(i) + 2]) , float16_t(data[(i) + 3]) , float16_t(data[(i) + 4]) , float16_t(data[(i) + 5]) , float16_t(data[(i) + 6]) , float16_t(data[(i) + 7]) , float16_t(data[(i) + 8]) , float16_t(data[(i) + 9]) , float16_t(data[(i) + 10]) , float16_t(data[(i) + 11]) , float16_t(data[(i) + 12]) , float16_t(data[(i) + 13]) , float16_t(data[(i) + 14]) , float16_t(data[(i) + 15])
#define LAYER_ROW8(i) float16_t(data[(i) + 0]) , float16_t(data[(i) + 1]) , float16_t(data[(i) + 2]) , float16_t(data[(i) + 3]) , float16_t(data[(i) + 4]) , float16_t(data[(i) + 5]) , float16_t(data[(i) + 6]) , float16_t(data[(i) + 7])

#endif
