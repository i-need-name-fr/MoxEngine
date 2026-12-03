#include "../../include/ShaderStructures/ShaderStructure.h"
#define MOX_SCENE_IMAGES_INCLUDED 0
#include "../../include/moxSourceCluster/SceneImages.hlsl"
#define MOX_RSP_INCLUDED 1
#include "../../include/moxSourceCluster/RSP.hlsl"
#define MOX_SCENE_BUFFERS_INCLUDED 2
#include "../../include/moxSourceCluster/SceneBuffers.hlsl"
#include "../../include/moxSourceCluster/IndirectPixels.hlsl"

/*

    @bried the dispatch is set from indirect extent


*/

[shader("compute")]
[numthreads(8 , 8 , 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint2 probeSize = uint2(RSP::RSPGeneral.probesPerX , RSP::RSPGeneral.probesPerY);
    if(any(id.xy >= probeSize)) return;
    const uint probeID = RSP::RSPGeneral.probesPerX * id.y + id.x;
    // the centre of the probe in the pixels of indirectImage : the probes are MOX_RSP_PROBE_SPACING pixels of the full resolution apart ( not MOX_RSP_PROBE_RESOLUTION_DIVISOR cells : a probe is a tile of the atlas )
    uint indirectWidth , indirectHeight;
    indirectImage.GetDimensions(indirectWidth , indirectHeight);
    const float cellsPerProbe = float(MOX_RSP_PROBE_SPACING) / float(MOX_INDIRECT_DIVISOR_RESOLUTION);
    // the last probes of a row can be outside of the screen ( the atlas is whole tiles ) : the pixel is kept inside
    const uint2 indirectPixel = min(uint2((float2(id.xy) + 0.5f) * cellsPerProbe) , uint2(indirectWidth - 1u , indirectHeight - 1u));
    const uint2 pixel = indirectToDirectPixel(indirectPixel, 0.0f);

    RSP::Probe probe;

    const bool valid = pixelCheck[pixel] == COLOR_PIXEL;

    probe.position = valid ? positionImage[pixel].xyz : 0.0f;
    probe.normal = valid ? normalImage[pixel].xyz : 0.0f;
    probe.valid = valid ? 1 : 0;

    RSP::probeBuffer[probeID] = probe;
}