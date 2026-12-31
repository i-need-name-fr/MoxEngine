# Welcome to MoxVulkanEngine
Personal engine build on Vulkan and C++

This project's idea is to fix every previous mistakes and bugs from previous projects 
For example :
1. PE2 (personalEngine2)
2. PE1 (personalEngine)

# NEW : MOSS
We added **MOSS** - *Mox Oriented Surface Samples* , a new Global Illumination of the engine , a surface cache in *World Space*
> From now on the main work of the project goes into **MOSS** . It is still a DEMO , but it is the most promising GI i made so far

The details are in the section *MOSS* below , the history of it is in *PATCH 26.12*

<p>
  <img src="docs/images/moss_result_1.webp" width="80%">
</p>

# BY THE NUMBERS
About **67 500 lines** of own code written by one person ( the third party libraries , the models and the textures are not counted ) :

| | files | lines |
|---|---|---|
| C++ ( header only engine ) | 119 | ~37 500 |
| HLSL | 140 | ~27 100 |
| MDL ( *.mox* + *.smox* + *.fmox* ) | 98 | ~2 900 |

70 passes in the render graph , 19 source clusters , 113 shader files , 5 neural networks ( *NRC* , *NKPD* , *JDU* , *MUD* , *SWAMP* ) , 154 commits

# FEATURES
This engine by that time contains such features as :

1. Real time Ray Tracing
2. Real time Path Tracing
3. example of ReBLUR
4. example of ReLAX
5. Neural Radiance Cache build on Cooperative Vector NV from extensions
6. Neural Kernel Prediction Denoiser ( NKPD , replaced by MUD )
7. DLSS from Nvidia SDK
8. FrameGeneration from Nvidia SDK
9. HDR with Auto Exposure and ACES tone mapping
10. Volumetric fog ( froxels )
11. Atmosphere scattering ( LUT based )
12. IBL ( diffuse irradiance of the sky )
13. JDU - Joint Denoiser Upscaler , a small MLP on Cooperative Vector that denoises and upscales the indirect light ( replaced by MUD )
14. ReSTIR Surface Scattering ( subsurface scattering with reservoirs )
15. RSP - Reservoir Screen Probes , own idea of Global Illumination ( Ray Tracing and Path Tracing ) , the cleanest indirect light of the engine at **50 - 80 FPS** ( without Frame Generation ) . RSP works too well
16. GPU driven mesh shading ( meshlets , the culling is made on the GPU and the draw is indirect )
17. GPU timers for every pass
18. MDL - own language of the passes with auto barriers , with a VS Code extension for validation
19. Lichen Validity Assessment - personal caching system , radiance + sun and sky visibility
20. MUD - Mox U-net Denoiser , a U-net on Cooperative Vector that denoises the diffuse light and denoises + upscales the indirect light , while MUD is on , NKPD , JDU and ReBLUR are off ( ReLAX stays ) . 50 - 60 FPS 
21. Rasterization path without Ray Tracing ( the base , with *CSM* shadows )
22. RSV - Reservoir Screen Volume , an alternative of the froxel volumetric render
23. Bloom
24. SWAMP - Spatial-temporal Weighted Affinity Mox Predictor , the last evolution of the denoisers , a small U-net predicts the affinity of every pixel
25. MOSS - Mox Oriented Surface Samples , own idea of Global Illumination , a surface cache of probes in World Space ( *DEMO* )

> One of the main goals was to imitate popular algorimth for Global Illumination
Personally i like the idea of Reservoirs ( ReSTIR family ) , since they can easily used to perform
Temporal accumulation 
Which is Responsible for denoising a little the output result by making it stable based on history count

## GI features

1. ReSTIR GI
2. NRC
3. ReSTIR PT
4. Lichen - Lichen Validity Assessment ( own idea , the multibounce and the cache for RSP )
5. RSP and RSP PT ( Reservoir Screen Probes , own idea , Ray Tracing and Path Tracing )
6. MOSS and MOSS PT ( Mox Oriented Surface Samples , own idea , Ray Tracing and Path Tracing )

## Workthough all these features

ReSTIR GI can be enabled only in *Ray Tracing* , since the Path tracing include multiBounce system , therefore there is no need for *ResTIR GI* in *PathTracing*
However *Path tracing* is pretty noisy , thats why there is *Neural Cache Radiance* also known as **NRC**

## NRC NOTE
> The format of NRC is inspired by Nvidia Coorporation
> However , the input for MLP AI were made based on my preferences

## NKPD NOTE
> **NKPD** is my implimintation of AI denoiser , most of its inputs are neighbor pixels
> Each pixel data can be described as : Difference with previous frame at the pixel , history count and luminance difference
> Most of mechanics are from *SVGF* Denoiser , for example multi step , based on StepSize and Variance *temporal accumulation*
> Works better than ReBLUR , however takes about 10.ms to perform

> NOTE: NKPD is replaced by **MUD** ( U net ) , when MUD is turned on NKPD is off ( it stays as the teacher for the training of MUD )
> before JDU , NKPD was used for both indirect and direct images

<p>
  <img src="docs/images/nkpd_input.webp" width="49%">
  <img src="docs/images/nkpd_output.webp" width="49%">
</p>

> Left : the noisy input of the denoiser , right : the output of **NKPD**

# RENDERING FEATURES

## HDR
> The whole frame is rendered in linear **HDR** , and it is converted to the screen only at the end , in the *HDR pass*
> *Bloom* is added to the signal first , then the result is multiplied by the exposure , goes through *ACES* and then through gamma 2.2
> The same pass shows the debug modes ( AO , shadows , reprojection checks ) , so any stage can be seen as it is

## HDR AUTO EXPOSURE with ACES
> **Auto Exposure** is made on the GPU in 2 passes

1. *HDRAE* , builds the **histogram** of luminance ( 256 bins in a log2 range ) , every pixel adds 1 to its bin with *InterlockedAdd*
2. *updateEV* , one thread reads the histogram , skips the darkest and the brightest part of pixels ( the low and the high percent are settings ) and finds the average **EV** of the rest

> Target EV is *middle gray ( 0.18 )* minus the average EV , clamped by the min and the max EV
> The EV moves to the target smoothly ( exponential adaptation , it depends on the frame time ) , and it adapts to the dark slower than to the light
> On the first frame there is no adaptation , the EV jumps right to the target
> After that *HDR* multiplies the color by 2^EV and applies the **ACES** curve ( ACESFilm )

<p>
  <img src="docs/images/low_light_corridor.png" width="70%">
</p>

> A low light scene

## VOLUMETRIC RENDER
> Volumetric fog is a **froxel** volume : a 3D texture inside of the view frustum , the slices are exponential in depth
> Each froxel is computed in a compute shader : in-scattering of the *sun* and the *local lights* with the *Henyey-Greenstein* phase function , with shadows
> The point inside of the froxel is *jittered* every frame ( PCG hash ) , and the result is accumulated with the history by reprojection ( history count is up to 64 )
> The volume is **ping pong** , *PostProcess* reads it and applies the fog to the frame . There are also the height fog and the *dust* mode ( only the light in the air , no fog )

<p>
  <img src="docs/images/volumetric_light_shafts.webp" width="49%">
  <img src="docs/images/volumetric_top_view.webp" width="49%">
</p>

<p>
  <img src="docs/images/volumetric_night_purple.webp" width="49%">
  <img src="docs/images/volumetric_green_pillars.webp" width="49%">
</p>

<p>
  <img src="docs/images/volumetric_lion_arch.webp" width="70%">
</p>

## ATMOSPHERE SCATTERING
> The sky is computed with **LUTs** , the idea is based on the sky and atmosphere technique of *Sebastien Hillaire*

1. *Transmittance LUT* ( 512 x 256 ) , how much light passes through the atmosphere
2. *Multiple scattering LUT* ( 256 x 128 ) , the light that was scattered more than once
3. *Sky View LUT* ( 768 x 432 ) , the color of the sky for the view directions

> Both *Rayleigh* and *Mie* scattering ( the Mie phase has g = 0.85 ) , the density depends on the height exponentially
> The sky is also rendered into a *skybox cubemap* ( 1024 x 1024 ) , it is the source for **IBL**

<p>
  <img src="docs/images/atmosphere_courtyard.webp" width="70%">
</p>

## IBL
> **IBL** here is the *diffuse irradiance* of the sky : the skybox is convolved in a compute shader ( cosine weighted integral over the hemisphere ) into a small cube ( 32 x 32 )
> It is used as the *sky light* by the rays that see the sky in *Path Tracing* and in the *NRC* training , multiplied by the sun intensity

<p>
  <img src="docs/images/ibl_ivy.webp" width="70%">
</p>

# MOSS
> **Mox Oriented Surface Samples** , a surface cache GI in *World Space* . It came from the problems of **RSP** and **Lichen** : RSP lives only on the screen , Lichen is noisy and rough far away

## How it works
> The space is split into **cascades** of a hash grid ( 6 cascades , the further from the camera , the bigger the cell ) . A probe belongs to a cell , a face of the normal ( +X -X +Y -Y +Z -Z ) and a cascade
> Every probe has **8 x 8 texels** in the atlas . Unlike *DDGI* a texel is not a direction but a **place on the surface** , so the cache is read by the position of the point

1. *request* , 1 pixel of 4x4 asks for a probe at its surface
2. *allocation* , the probes which are not visible ( frustum and **Hi-Z** occlusion ) are not updated , and after some time they are freed
3. *setupProbes* , the new probes are inserted into a flat **hash table** ( atomic insert , several slots per key )
4. *updateAtlas* , every texel of a visible probe traces a ray ( *Ray Tracing* or *Path Tracing* ) , the next bounce is taken from MOSS itself

## History
> Every texel accumulates its radiance over time . To see that the light has changed , every **16th** update the same ray is traced again ( the same seed ) and its luminance is compared with the last one
> The bigger the difference , the more of the history is dropped . The same light gives the same result , so the noise of the other rays does not reset the history
> A young texel also takes the radiance of its neighbours inside of the probe

## Reading
> Now 1 texel is read with a random offset of up to half a texel . A bilinear read of 4 texels is behind the macro *MOX_MOSS_BILINEAR_READ*

## Cost
> About **0.5 ms** of the GPU for the GI passes of MOSS ( RTX 5090 , static camera , 1 texel read ) , about **350 MiB** of memory with 160 000 probes , almost all of it is the atlas

## What is not good yet
> The allocation is raw , there is noise , and the new probes are visible as spots while the camera moves

## Results
<p>
  <img src="docs/images/moss_result_2.webp" width="49%">
  <img src="docs/images/moss_result_3.webp" width="49%">
</p>

<p>
  <img src="docs/images/moss_result_4.webp" width="70%">
</p>

## Debug views ( **MOSS VIEW** )
> **Probes** : every color is one probe , the checker shows the texels , the white dot is the position of the probe

<p>
  <img src="docs/images/moss_probes_1.webp" width="49%">
  <img src="docs/images/moss_probes_2.webp" width="49%">
</p>

<p>
  <img src="docs/images/moss_probes_3.webp" width="70%">
</p>

> **Radiance** : the raw cache , as it is stored in the atlas

<p>
  <img src="docs/images/moss_cache_1.webp" width="49%">
  <img src="docs/images/moss_cache_2.webp" width="49%">
</p>

> There are also the views of the length of the history and of the validity of the texels

# SWAMP
> **Spatial-temporal Weighted Affinity Mox Predictor** , the last evolution of the denoisers of the engine ( *SVGF* , *ReBLUR* , *NKPD* , *JDU* , *MUD* combined in one )
> The net does not paint the image itself , it predicts how the pixels have to be mixed , and the mixing is made by the algorithm

## How it works
1. *First layer* , **24 values** per pixel : the differences with the history , variance , length of the history , depth , normal , albedo , hit distance and motion . The indirect image is upscaled here
2. *Hidden layers* , a small **U-net** on *Cooperative Vector* with 3 levels
3. *Output* , per pixel : **4 features** for the diffuse , **4 features** for the indirect and 2 *alpha*
4. *Temporal pass* , the history is accumulated , up to 32 frames
5. *Spatial pass* , a rotating **Poisson disk** ( 16 taps for a young history , 4 for an old one ) , the radius depends on the hit distance and the history , the weights come from the **distance between the features** , depth and normal

> NOTE : for now the *alpha* of the net is turned off ( *MOX_SWAMP_DEBUG_NO_ALPHA* ) , the accumulation is a running average

## Cost
| Denoiser | GPU time |
|---|---|
| **MUD** | 1.65 ms |
| **SWAMP** | **1.13 ms** ( 0.6 - 1.0 ms for the temporal and spatial pass while the camera moves ) |

# RENDER RESULTS
> The frames of **PATH TRACING : RSP PT + Lichen** are the **Sponza** scene . The scene of the last section is **San Miguel**

## PATH TRACING : RSP PT + Lichen
> **RSP PT** with the **Lichen** surfel cache

### Day
<p>
  <img src="docs/images/rsp_pt_day_1.webp" width="49%">
  <img src="docs/images/rsp_pt_day_2.webp" width="49%">
</p>

<p>
  <img src="docs/images/rsp_pt_day_3.webp" width="49%">
  <img src="docs/images/rsp_pt_day_4.webp" width="49%">
</p>

### Fog
<p>
  <img src="docs/images/rsp_pt_fog_1.webp" width="49%">
  <img src="docs/images/rsp_pt_fog_2.webp" width="49%">
</p>

<p>
  <img src="docs/images/rsp_pt_fog_3.webp" width="80%">
</p>

### Night
<p>
  <img src="docs/images/rsp_pt_night_1.webp" width="49%">
  <img src="docs/images/rsp_pt_night_2.webp" width="49%">
</p>

<p>
  <img src="docs/images/rsp_pt_night_3.webp" width="49%">
  <img src="docs/images/rsp_pt_night_4.webp" width="49%">
</p>

<p>
  <img src="docs/images/rsp_pt_night_5.webp" width="49%">
</p>

## SAN MIGUEL
> **San Miguel 2.0** , the low-poly version : about **5.6 million triangles** , **282 materials** , about **1600** separate parts , with the fog and the sun

<p>
  <img src="docs/images/san_miguel_1.webp" width="49%">
  <img src="docs/images/san_miguel_2.webp" width="49%">
</p>

<p>
  <img src="docs/images/san_miguel_3.webp" width="80%">
</p>

> San Miguel 2.0 : modelled by and © Guillermo M. Leal Llaguno ( [evvisual.com](http://www.evvisual.com/) ) , the 2017 version improved by Morgan McGuire , Guedis Cardenas , Michael Mara ( Williams College ) and Nicholas Hull ( NVIDIA ) . Free for research and educational use with attribution . Taken from [Morgan McGuire's Computer Graphics Archive](https://casual-effects.com/data)

# MVE vs PE2
> **MVE** ( MoxVulkanEngine ) is the next step after **PE2** . The main idea was to fix the mistakes of PE2 and to make the light *physically more correct*

## What was changed
| | PE2 | MVE |
|---|---|---|
| Global Illumination | *Radiance Cascades* ( probes ) , smooth but biased | *ReSTIR GI* , *ReSTIR PT* , *NRC* , *RSP* , *Lichen* |
| Temporal accumulation | none for the probes , only a spatial filter | reservoirs and the history of every pixel |
| Denoising | spatial filter of the probes | **MUD** ( neural U-net ) , NKPD , JDU , ReBLUR , ReLAX |
| Resolution | native | DLSS Super Resolution + Frame Generation ( DLSS can be turned off with *MOX_DLSS_STATUS* ) |
| Performance | indirect light at the **half** extent | **2 - 5 FPS** faster than PE2 , with the indirect light at the **full** extent |
| Shaders and barriers | | automatic barriers and descriptors from *.mox* files ( **MDL** ) |

## How the picture is different
> **PE2** has very strong and saturated *color bleeding* ( green and pink stone , light that goes through thin walls ) and a flat ambient light
> The probes give a smooth picture even without a denoiser , however the light is **biased** and the contrast is low
> **MVE** counts the light for every pixel , so the materials stay neutral , there is a directional *sun* with sharp shadows , *volumetric* light shafts and a higher contrast
> The price of it is the noise of the raw signal : the picture needs a good denoiser , that is why **MUD** ( and **NKPD** before it ) exists

## COMPARISON OF THE INDIRECT LIGHT
> All the pictures below are the **indirect image** ( only the indirect light , without the direct light ) , the same two places of Sponza for every mode

### 1. Ray Tracing + ReSTIR GI

**New** ( spatial + temporal reuse ) on the left , **before** on the right

<p>
  <img src="docs/images/indirect_rt_restirgi_1_new.png" width="49%">
  <img src="docs/images/indirect_rt_restirgi_1.webp" width="49%">
</p>

The second place ( before the update )

<p>
  <img src="docs/images/indirect_rt_restirgi_2.webp" width="49%">
</p>

### 2. Path Tracing + NRC + ReSTIR PT

<p>
  <img src="docs/images/indirect_pt_nrc_restirpt_1.webp" width="49%">
  <img src="docs/images/indirect_pt_nrc_restirpt_2.webp" width="49%">
</p>

### 3. Ray Tracing + RSP + NRC

**New** ( with the reservoir of the indirect image , *RSPImage* ) on the left , **before** on the right

<p>
  <img src="docs/images/indirect_rt_rsp_nrc_1_new.png" width="49%">
  <img src="docs/images/indirect_rt_rsp_nrc_1.webp" width="49%">
</p>

The second place ( before the update )

<p>
  <img src="docs/images/indirect_rt_rsp_nrc_2.webp" width="49%">
</p>

### 4. Path Tracing : RSP PT + ReSTIR PT vs PT + ReSTIR PT

**RSP PT** is now the cleanest picture and it is much cheaper : **40 - 47 FPS** against **33 - 37 FPS** of the plain Path Tracing

> All the FPS numbers here are **without Frame Generation**

**RSP PT + ReSTIR PT** on the left , **PT + ReSTIR PT** on the right

The first place ( 47 FPS vs 37 FPS on these shots )
> NOTE: all of these FPS are old values , newer patch contains new FPS

<p>
  <img src="docs/images/indirect_pt_rsppt_1.webp" width="49%">
  <img src="docs/images/indirect_pt_restirpt_1.webp" width="49%">
</p>

The second place ( 40 FPS vs 33 FPS on these shots )
> NOTE: all of these FPS are old values , newer patch contains new FPS

<p>
  <img src="docs/images/indirect_pt_rsppt_2.webp" width="49%">
  <img src="docs/images/indirect_pt_restirpt_2.webp" width="49%">
</p>

> **RSP works too well** : both **RSP** and **RSP PT** run at **50 - 80 FPS** without Frame Generation , and the picture stays clean

### Memory of ReSTIR GI and RSP

| screen | ReSTIR GI | RSP | RSP against ReSTIR GI |
|---|---|---|---|
| 1920x1080 | 63.3 MiB | **40.1 MiB** | -23.2 MiB ( -37% ) |
| 2560x1440 | 112.5 MiB | **71.2 MiB** | -41.3 MiB ( -37% ) |
| 3840x2160 | 253.1 MiB | **160.2 MiB** | -92.9 MiB ( -37% ) |

> The details of the count of RSP are in *PATCH 08.12*
> **Lichen** is not counted here , its buffer is about **153 MiB** on any resolution : 19600 probes x 256 texels x 32 bytes

## What is new in the engine itself
1. **MDL** - the language of *.mox* files , it gives *auto barriers* and automatic binding of descriptor buffers ( a VS Code extension validates it )
2. **NodePass** , **RenderGraph** and **SourceCluster** - a pass asks for the sources by the names from its *.mox* file
3. One base class for all images ( *Texture* , *Skybox* , *FrameTarget* , *MultiView* ) and **BufferOrImage** for the resources of a pass
4. Shaders are compiled by **DXC** at the start , the options of an attachment ( *clean* , *discard* , *skip* ) live in the MDL file

## ENGINE STRUCTURES

Engine has a unique system and language for all Shaders to be executed , each pipe should have a special file with format *".mox"*
Mox file defines which attachments are going to be used , and what *SourceClusters* to use

# SOURCE CLUSTER
> SourceCluster - a chunk of information , that has personal Descriptor Set Layout and Descriptor Buffer. All information that is in shaders are 
from SourceClusters
> SourceCluster doesnt have a limit for attachment , the only requirement for making new SourceCluster - *is to attach all the binding to sources unordered map* , since the 
RenderGraph reads that map and locates required sources

# NODE PASS
> *NodePass* - a node that contains one or more shaders. The real advantage of NodePass , that it can bind automatically all the barriers and DescriptorBuffers 
> All the information about barriers and SourceClusters in the *mox files* , which has personal language named **Mox Descriptor Language** or **MDL**
> Each Node pass should analyze the output of MDL Compiler, and ask *RenderGraph* for sources or general attachments
> *General Attachment* - general attachment is a kind of source from descriptor buffer , that is located not in SourceCluster , but just as a *one format source*
> When the Node pass is passed into the *RenderGraph* , it will provide all the sources based on the mox file *automatically* 

# MDL
> MDL - personally created language with a one simple reason : **AUTO BARRIERS** 
It has a C++ and C style syntax , however there are some rules

# MDL Rules
1. each .mox file **should have a Pipeline Stage written in the file** , the format for stage is
*[stage:compute]* or *[stage:graphics]*
> all supported stages : compute , graphics , raytracing , transfer
2. *[dispatch: X , Y , Z]* - **the size of one work group** ( the same as *[numthreads(X , Y , Z)]* in the shader ) , **optional** , but a *ComputeNode* needs it
> the node gets the amount of *threads* in its CreateInfo ( *dispatchExtent* ) and divides it by this size , rounding up , so the C++ code does not repeat the number from the shader
> once per file , outside of the sets , the numbers are not 0 ( for example *[dispatch: 8 , 8 , 1]* )
3. to attach the *SourceCluster* you should define

*import<<set index>> "path to the .smox file"*

for example:

*import<<0>> "include/moxSourceCluster/SceneBuffers.smox"*
> the path is the file of the SourceCluster , 0 is for set index

A cluster that has no *.smox* file is attached by its name : *#include <name><<set index>>* , for example *#include TextureHub<<4>>*

## SET INDEX RULE
> if shader doesnt bind any SourceCluster , but instead requires *one format sources*
> there is a type of Cluster named *GENERAL*  , it always should be at index **0**
> each included set **should have N set index** , where N is amount of sets

## Format for MDL

import<<0>> "include/moxSourceCluster/SceneBuffers.smox"
import<<1>> "include/moxSourceCluster/SceneImages.smox"

[stage:compute]
[dispatch: 8 , 8 , 1]

[SceneImages]
{
    StorageImage positionImage<<CURRENT , ShaderRead>>
    StorageImage normalImage<<CURRENT , ShaderRead>>
    StorageImage ambientImage<<CURRENT , ShaderWrite>>
    StorageImage ambientImage<<PREV , ShaderRead>>
}

## SHADER INFO
> StorageBuffer / StorageImage is a binding type, <<>> syntax has many types
Examples

1. <<ACCESS>> , only if the binding is from *SourceCluster*
2. <<CURRENT or PREV , ACCESS>> , current or prev defines which image is used if it contains ping pong
3. <<binding , ACCESS>> and <<binding , CURRENT or PREV , ACCESS>> is **ONLY FOR GENERAL BINDINGS** where binding is index for attachment

## MDL EXAMPLES
> A real file of the engine : the *Path Tracing Indirect* pass , it has the *raytracing* stage and uses 11 SourceClusters ( the picture is older )

<p>
  <img src="docs/images/mdl_path_tracing_indirect.png" width="60%">
</p>

> *Options* go on the line right after the attachment : here *[options:clean]* clears both buffers before the pass , by the same automatic barriers

<p>
  <img src="docs/images/mdl_forward_options.png" width="45%">
</p>

## MDL UPDATE (11.12)

Added ability to create directories in **.smox files** 
format is pretty simple: you write **export <name>** like "export NRC" and it is defined as a name of cluster
Next is setting all the attachments for that cluster.

To include cluster in .mox file , you have to:
1. write **import**
2. set index for cluster "import<<0>>"
3. write an exact pass for source cluster , it starts from project dir

[EXAMPLE]
> for **smox file**

"
export NRC
{
  StorageBuffer buffer // if it has ping pong system it will be buffer<<CURRENT>>
}

"

>> for **mox file**

"

import<<0>> "include/AI/NRC/NRC.smox"

"

# RENDER GRAPH
> RenderGraph - a system that contains multiple **NodePass** , each has own barriers and so on
> RenderGraph has multiple pathes to exectute
> RenderGraph provides with all Sources it contains
> RenderGraph has its own buffer for sources named **GENERAL BUFFER** , purpose of it is to share source to NodePass that has **general** set

# NOTE : DRIVER BUG ( DEVICE LOST )

While training **JDU** on *Cooperative Vector* i found a crash that looks like a bug of the driver ( RTX 5090 , driver 610.88 )

- When the input layer is big enough , Vulkan returns **VK_ERROR_DEVICE_LOST** , even though the size is far below the limit that the device reports itself ( *maxCooperativeVectorComponents = 1024* )
- *VK_EXT_device_fault* shows **WRITE_INVALID** at an address that **does not belong to any buffer** of the engine : the pointer is created by itself , and the GPU tries to write there
- It happens only in the **outerProduct** of the input layer during the backpropagation , the forward pass of the same network works fine
- **DXC** and **spirv-val** find nothing wrong in the shader

| input layer ( neurons x input ) | result |
|---|---|
| 128 x 288 | works |
| 128 x 320 | device lost |
| 64 x 320 | works |

> The exact cause is still unknown , it looks like it depends on the size of the weight matrix . If you get a device lost during training , try a smaller input layer first

## UPDATE 14.12

I wanted to be sure that the problem is not on my side , so i made a small test **without the engine** in *tests/coopvec_driver_test* . Same structure : input -> *matMul* -> neurons -> *outerProduct* into the gradients , 1920x1080 threads , and it still crashes ( RTX 5090 , driver 621.47 )

| neurons x input | result |
|---|---|
| 64 x 320 | works |
| 128 x 160 / 272 / 288 / 320 / 416 / 512 | works |
| 128 x 576 | device lost |
| 128 x 592 | device lost |
| 128 x 592 , without outerProduct | works |
| 128 x 592 , only one workgroup | works |

- Validation layers say nothing , and in the sizes that work nothing is written outside of the gradient matrix
- Windows event log ( *nvlddmkm* ) shows **Illegal Instruction Encoding** and **MMU Fault** , the GPU got a broken instruction
- It is not a TDR , there is no event 4101

> So now i am pretty sure that it is the driver ( probably the shader compiler ) and not my code . The size where it crashes is different from the engine ( there it was 128 x 320 ) , but the driver and the shader are both different , so i dont know which one moved it
> If you want to try it , run *coopvec_test.exe 128 592* , but save your work first , the GPU will restart

# PERSONAL IDEAS

1. RSP as a **Reservoir Screen Probes** they have been added in *Patch 04.12*

[IDEA] this idea came to me pretty spontaneously. I just thought that **DDGI** has a huge potential , same as **ReSTIR** , so i said *why not* and combined them.
RSP places probes on the screen , and every texel of a probe in the atlas is a *reservoir* with its own history , so the probes get clean over time.

But a clean probe is not enough. The GI direction of every pixel is still picked randomly , so even with good data in the probe , the result depends on which direction was chosen.
Thats why there is one more layer of reservoirs on the indirect image ( **ReservoirRSP** ) : it remembers the direction that was good , and reuses it in time and between neighbours , instead of rolling the dice every frame.

2. Lichen Validity Assessment as a surface caching system

[IDEA] this project used to have SHaRC algorithm inspired from UE5 , but i didnt know that its only works as a cache for PT or other calling.
But not as alternative for GI. Aftet adding RSP, i didnt want to update or do anything with SHaRC , so i decided to remake it from scratch and create **HRC**
as *Hashed Reservoir Caching* same kind of algorithm as SHaRC but with ReSTIR Logic , you can see it being added in patches down the page ( HRC is removed now ).
It still had a problem with being caching within high distances , since **Position % gridSize** will output kinda same numbers all around the place , which is pretty bad for *caching*
Since the cache behavior is undefined. Thats where **Lichen** comes in hand

Lichen Validity Assessment - the idea of surface caching within probes in atlas buffer ( it was an image before *PATCH 17.12* ) with WSR like logic of blending radiances ( but without WSR itself ) for multibounce. I was inspired by idea of Gaussian splats, thinking about
"what about making surface caching within that kind of splats ?" , i didnt look for sources to look how did engines store cache , since it wouldnt be interesting. Thats how i started making my
surface caching based on probes.

It works only with my RSP since both provide probes. When each probe is created in RSP , there is a chance that it would be a caching probe located in a hash grid.
Then we are allocating it. Allocation is based on how far all other caching probes are, if there is no free probes, then player havent move far to rebuild the history.
Probes are located randomly and can be set manually ( amount of probes ). Works at the same FPS as RSP without Lichen , but provides with less artifacts during movement , and if its RSP PT, it will
require less tracing rays , since Lichen might already have a suitable cache for request.

How Lichen looks in the debug view ( **LICHEN VIEW** ) : every color is one probe , the white dot is the position of the probe

<p>
  <img src="docs/images/lichen_probe_view.webp" width="70%">
</p>


# Next Features

1. ~~i would like to make a casual rasterization pipeline , without RayTracing or PathTracing~~ the base is DONE ( *PATCH 06.12* ) , VSM and so on after New year
2. Add sort of optimization for textures with format BC7 or smth like that
3. ~~rewrite NKPD to U net format with JDU in pair~~ DONE : **MUD** , one U net for the diffuse and the indirect light
4. probably add Path guiding for better direction selection , however i still have to learn how to make it good
> probably i will try to make it as a helping hand for denoiser , to reduce of produced noise , based on direction ( the reason of the noise )
5. **MOSS** : better allocation , stable history and less noise ( the main work now )

   
> NOTE : the patches below are the history of the project , some things from them are already removed or changed ( SHaRC , HRC , Lichen atlas image )

## PATCH 29.11.26

Added new profiles for HDR and added Jitter macros for indirect pixel pick

> Instead of rendering full image for indirect (which is expensive)
> i decided to make half resolution of **swapchain format** , and for accurate calculation,
> i added a jitter as an offset for indirect pixel in translation to direct pixel

Recovered ability to divide resolution for indirect image : As a result **10 FPS+** for final Render:

1. RT + NRC + ReSTIR GI 35 FPS 
2. PathTracing + ReSTIR PT + NRC 27-30 FPS.
> LEGACY FPS! current FPS is 35-50 FPS

Reminder: its 4k resolution and RTX 5090 OC setup

> we can see such a boost , because hardest part of the render are NKPD and indirect calculation , doesnt matter ResTIR GI or ReSTIR PT
> Tracing rays is still pretty expensive for GPU

## PATCH 30.11.26

Fixed sun light not being calculated if the object is under ground
> What does it mean: lets make an example , object is in the box and sun's direction is on angle about 45 degrees
> Problem was that it wont calculate sun affect inside the box , even tho the sun's emission should be in the box , even a little ( box is opened )
> since the requirement for Sun affect for direct light is **SkyVisible > 0.0f**

[FIX] fixed by replacing check into a sunAffection being a either 0.0f or 1.0f if it satisfies 2 conditions , that the raw shadow is not 0.0f **OR** that sky is visible 


## UPDATE 30.11.26
Added new denoiser for indirect light
[PROBLEM]
> in order to get least amount of noise , the resolution of indirect image should be higher, however
> it leads to lower FPS , about 19 - 17 ( same as PE2 )
Denoiser is named as JDU or Joint Denoiser Upscaller. It works as an upscaller for indirect image and as denoiser too
> such decision was made due to way how to train AI , upscaller requires clean image , otherwise it will scale noise
> and denoiser will perform better if the resolution is higher , therefore i decided to make a small MLP ( who would guess )
> but for Upscaller , provides +5% performance based on FPS , now PathTracing has the same amount of FPS as RayTracing
> To be more specific PathTracing + ReSTIR Surface Scattering + NRC + NKPD + ResTIR PT= RayTracing + ReSTIR GI + NRC + NKPD + ReSTIR Surface Scattering

However JDU still requires to be fixed at some points and trained more. Total time for train is about 1 hour

## PATCH 03.12.26
Fixed mesh shading pulling over 20ms
> problem solved by adding indirect call for meshtasks

## UPDATE 04.12.26
Added RSP as a new Ray Tracing GI alternative

[IDEA] : RSP - **Reservoir Screen Probes** is hand made idea of making *Global Illumination*.
RSP has been inspired by early copied **Cascade Radiance** ( PE2 ) and **Diffuse Directional Global Illumination** ( PE1 )
However both of these features had problems , which i took in mind.

# PROBLEM WITH CASCADE RADIANCE
Problem of Cascade radiance is pretty simple , its hard to build in 3D , since the idea of making cascades belongs to 2D ( CSM as an example )
> By saying 2D i mean we are looking from 3rd person at where does the player stand
So i made RSP in *Screen Space* , each probe has *position* and *normal* from **Deferred Render Buffer**

# SOLUTIONS
RSP not only fixes problem with locating the probes in world space , but also fixes problem with **Temporal Accumulation**
> Thats why there are Reservoirs required

[TESTS] : RSP can only be used in RayTracing ( maybe in rasterization later , when i will decide to add it ).
RSP is faster than ReSTIR GI by about *10 FPS* ( about *5 FPS* at hard scenes ) , but the picture is a little worse : it differs from the image of ReSTIR GI by about **3 - 5%**
> So RSP gives a higher FPS in exchange for a slightly lower quality of the picture
I didnt test how much different it is from SHaRC with Reservoirs , but i can say that the idea of RSP works pretty good

> NOTE (08.12) RSP is now same clean as ReSTIR GI and has same difference in FPS

## NOTE
RSP is still raw, there are black dots due to lack of spatial accumulation within probes ( there is only temporal + spatial for directions )
But i dont really want to add that , i will figure out what can i do to fix those dots
> They appear only at detailed models , like clothes . Buildings or other huge models are not affected by black dots

Updated SHaRC system for reading the cache , however for now as an alternative SHaRC doesnt work properly
Can be used only for cache reading as for alternative of NRC
> i deleted MIS for SHaRC , since i wanted to add update version of RSP , since it works to good , however
> it didnt work out good , i will try to fix it

## COMPUTE NODE

A new **Compute Node** is a new class made from NodePass , it solves a simple problem 
Instead of creating a class for each similar pass, ComputeNode is a solution for that simple problem
> Deleted NRCApply1 , 2 , 3  and same for NKPD , AO pass , SHaRC pass , HDR , HDRAE , EVUpdate , JDU Pass , JDU Record and other
> by deleting i mean that its now a ComputeNode 

Also ComputeNode can perform pushing constants that are can be based on function 
> deleted ReBLUR , ReLAX , because they can be replaced with ComputeNode
Everything works with the same speed , the only difference is less code to check and write

Added ability to set Dispatch size in .mox file too
[FORMAT]
**[dispatch: 8 , 8 , 1]**


## PATCH 05.12

Fixed **RSP** issue with black dots in highly detailed models
Also added **spatial accumulation** within probes ( it used to be only directional )

> Problem with black dots appeared to be caused from confidance weight, after setting a macros for disable confidance weight
> black dots disappeared

RSP still has 40-45 FPS in RayTracing


## PATCH 06.12

Added base for Rasterization , planning to study it more detailed ( adding VSM and so on ) only after New year
> i want to make everything i can for RayTracing and PathTracing and make it look amazing.
> i also want to continue my job on building my RSP , since i see the potential in it

1. Rework for Shadow temporal accumulation , based on filtered after BF shadow image
2. Fixed issue with specular distance being 0.0f ( closest for denoise ) if no specular reflection required , fixed by setting it to 10 by default
3. Little rework for **Bilateral Filtering** ( shadow and ao ) , exchanged weights ( new plane weights ), works better but hard to notice


## PATCH 07.12

Added spatial accumulation based on jacobian for ReSTIR GI
> as a result , the cleanest image belongs to ReSTIR GI now , now its literally clean with JDU
Also did the same thing for RSP but with minor changes
> Jacobian is used to translate weights for Reservoir from prev pixel to current , however it wont work in the same way as it is for ReSTIR GI
> since RSP doesnt store direction , it is BUILD IN ( direction ) , therefore no need to accumulate within jacobian

## PATCH 08.12

Deleted RSP spatial in RTProbe.hlsl , since it was useless
Goal of spatial accumulation was to prevent noise pollution , however it didnt work out
After few tests , i found out that probes itself was already clean within temporal accumulation , problem was in indirect diffuse direction
> each frame had different direction for global Illumination , therefore probes didnt create noise , direction was the reason
**SOLUTION** : solution is to create new reservoir for each pixel for indirect image ( i reused GI reservoir , since MVE contains both ReSTIR GI and RSP)
> without ReSTIR GI included , memory required for RSP is still lower than ReSTIR GI 

**Memory** ( the resolution of indirect image is the screen / 2 , every buffer is ping-pong ) :
- ReSTIR GI : *ReservoirGI* is **64 bytes** , 2 buffers = 128 bytes per pixel of indirect image
- RSP : the atlas ( *Reservoir* 32 bytes , 2 buffers ) + the probes ( 32 bytes , 2 buffers ) + *ReservoirRSP* of the indirect image ( **32 bytes** : radiance and the valid flag , the octahedral direction in one uint , W , weightSum , M , 2 buffers = 64 bytes per pixel )

| screen | ReSTIR GI | RSP atlas + probes | RSPImage | RSP total | difference |
|---|---|---|---|---|---|
| 1920x1080 | 63.3 MiB | 8.5 MiB | 31.6 MiB | **40.1 MiB** | -23.2 MiB ( -37% ) |
| 2560x1440 | 112.5 MiB | 14.9 MiB | 56.3 MiB | **71.2 MiB** | -41.3 MiB ( -37% ) |
| 3840x2160 | 253.1 MiB | 33.6 MiB | 126.6 MiB | **160.2 MiB** | -92.9 MiB ( -37% ) |

> The atlas and the probes are only about *13%* of the memory of ReSTIR GI , the main part of the cost of RSP is the reservoir of every pixel of the indirect image ( 32 bytes instead of 64 )

## PATCH 09.12

Added **RSP PT** , the path traced version of RSP
1. The rays of the probes now make several bounces ( *MAX_PT_RAY_CAST* ) with russian roulette , the rest of the path ( the tail ) comes from NRC , SHaRC or RSP of the previous frame
2. In Path Tracing the diffuse bounce of ReSTIR PT asks the probes instead of tracing a path , the mirror surfaces still trace their rays
3. The passes of RSP are added into the graph of Path Tracing

**RSP is now the cleanest indirect light of the engine** , and honestly it works too well : up to **70 FPS** without Frame Generation
> The pictures are in *COMPARISON OF THE INDIRECT LIGHT* , part 4
> The price of it : the probes do not check the visibility for every pixel , so the small contact details can be softer than in the plain Path Tracing

[FIX] the indirect light of the sun and of the disk lamps was almost lost , if there was no point light near the hit
> the view direction of the hit was set only for the point lights , without it the Fresnel was 1 and the diffuse part was 0
> fixed in the probes of RSP , ReSTIR GI , the reflections of Ray Tracing and SHaRC
> The numbers are what each technique needs on its own : the engine keeps both , so the buffers of ReSTIR GI stay allocated while RSP is on

## PATCH 11.12

Added **HRC** - **Hashed Reservoir Caching** , it replaces SHaRC ( a cache in *World Space* , the key is *position + direction* )
> HRC is removed now , **Lichen** replaced it

## MDL UPDATE

Added new **MDLAutoCluster** as an extension for *SourceCluster*
[PROBLEM]
Problem with SourceCluster that u have to manually create all Descriptor Layouts and Descriptor Buffers. 
Now MDLAutoCluster will do it for you , new file .smox has information about *what type of bindings are in that file*

## NOTE:
MDLAutoCluster does not support Arrays in descriptors , for example Texture2D texturesp[3]
Only as a data type Texture2DArray 


## PATCH 13.12 RSV

Added new **Reservoir Screen Volume** as an alternative of Froxel volumentric render

[IDEA]
Idea of RSV is pretty simple , since i really love ReSTIR algorithm and i wanted to learn Volumentric PathTracing , i thought why not to combine it .
RSV samples a random D as a position in screen space ( i dont like froxel , since it includes a lot of math ) , we sample shadows for God rays and combine it with ReSTIR
> The update system hasnt changed , since WSR will produce so much noise and it wont be accurate as we want , since in the original algorithm , it will simply replace scattering of fog in x0 position
> each time it wins , but we want multi scattering , therefore EMA with biased blending is welcomed here. I didnt add Jacobian for spatial since it is not supported and not required.
> Reason is also simple as always , ReservoirRSV doenst have weightSum or W, since its not a GI system , we also dont need jacobian for that reason , W just doesnt exist here

## RESERVOIR RSV REVIEW

I deleted for the first time **float W and float weightSum** for RSV reservoir , since they are not required. Distance for volume is different each frame , however we want a format of Froxel volumentric render
Therefore the only possible way to achive that is to blend each step , thats how multiscatter will be created. If we always blend each Reservoir , why do we even need win or lose condition ? The answer we dont need it ,
weight and weightSum of reservoir wont be analyzed and included , thats why they can be deleted  for proper memory management

## RSV RESULTS

**RSV** with **RSP** runs at **45 - 65 FPS**

> The best FPS of **RSP** was **95 FPS**

### Day

<p>
  <img src="docs/images/rsv_day_courtyard.webp" width="49%">
  <img src="docs/images/rsv_day_corridor.webp" width="49%">
</p>

<p>
  <img src="docs/images/rsv_day_curtains.webp" width="70%">
</p>

### Night

<p>
  <img src="docs/images/rsv_night_courtyard.webp" width="49%">
  <img src="docs/images/rsv_night_columns.webp" width="49%">
</p>

## PATCH 14.12

Updated spatial accumulation for RSP , basically NRC and HRC improvement. 
How does it work now:

[PROBLEM]

There used to be a problem with spatial accumulation if no founded neighbours , therefore now instead of finding nPixels we will simply ask HRC if no founded nPixels or NRC
Another big update for NRC that now if RSP is turned on , it will learn from it instead of tracing rays , making it the literally free ( except for backstep )

## RESULT

Decreased amount of artifacts  procuded during movement and found usage for NRC in my algorithm 


## PATH 15.12

added personal surface caching **Lichen**

[FIX] added condition that probe is not on the screen for better allocation


## PATCH 16.12

Added new denoiser **MUD : Mox U-net Denoiser** , basically an evolution of ReBLUR + NKPD + JDU ( literally all denoisers i have)

MUD: is a denoiser for diffuse , and upscaller for indirect ( denoiser too ), works much better than JDU , since U-net is a king for upscalling

Now no more artifacts during movement

<p>
  <img src="docs/images/mud_vs_jdu_mud.webp" width="49%">
  <img src="docs/images/mud_vs_jdu_jdu.webp" width="49%">
</p>

> Left : **MUD** , right : **JDU** 

<p>
  <img src="docs/images/mud_final.webp" width="70%">
</p>

> MUD is heavier than JDU , FPS is 50 - 60 ( with LRSP )

[FIX] fixed an issue for Lichen

## EXPLANATION

Lichen cache was hard to update when the sun changes in a second , since its hard to update all cache at once ( used button for reset cache before )
Now Lichen evolved to **Lichen Validity Assessment** or **LVA** : If the probe is on the screen , we check how different cache from previous output of LRSP
However it still takes time to update , but now its much faster.

If the cache has high difference rate with LRSP output , cache's radiance is set to output or LRSP at that point , with set M as a trusted one , since we know that LRSP output is valid
There is a new function named : writeLichenForced to reset cache 

> it also lerps radiance of LRSP and indirectFullImage , since LRSP might contain LVA ask result , therefore we lerp it with denoised variant, to get more profit ( lerp is 0.5f )


## PATCH 17.12

Lichen now stores not only radiance of a position, but a near by geometry cache , for example shadows of sun or is the sky visible
Atlas image ( where we get radiance ) now stores multiple data based on geometry ( i had to make a buffer instead of image , since it took 32 bytes , not 16 as it used to)

> This works only for indirect , since Lichen is still a caching based on probes located on Hash table , therefore data we are reading is pretty rough  ( looks like low poly tbh )

## PATCH 20.12

Added new ability for MDL named **Parameter** , its a specification about transporting variables to *SourceClusters* or *MDLAutoCluster*
Format is [Parameter(<name> , <data>)] 
Example:

[Parameter(BloomShaderUpscale , "../Shaders/Bloom/......")] for transporting path for bloom source cluster

## HOW CAN IT BE USED

RenderGraph now creates SourceClusters automatically if it has name of the type
You may ask why do we need Parameters ? Some of the Clusters require special Shaders ( LightHub requires update shader for example) , RenderGraph
doesnt know anything about CreateInfo of each SourceCluster it has, but we need to translate somehow other data to the smox file in order it to work , but we also dont want 
it to be hardcoded in the code, since it creates mess. Thats how Parameter was born , it transports values to SourceCluster

> The name of a parameter is written without "" , the value can be int , float or "string"

Because of this , SourceClusters dont need CreateInfo anymore , all of them are created from the context only ( Lichen takes its sizes from the macros ,
since shaders use the same ones )

## SOURCE REGISTER

In order for RenderGraph to create a cluster by its name , it has to know how to create it . I didnt want to write an if else for each one ,
so now there is **SourceRegister** , a map of name -> function that creates the cluster

All you need is one line after the class

```cpp
MOX_REGISTRATE_SOURCE_CLUSTER(BloomSource)
```


and when the header is included , the cluster adds itself into the register before main . The requirement is a static **Name** and a constructor from context

> AtmoScat and VertexHeap are not registered , they have their own unique behaviour , so they are still binded from outside

## RESULT

Core got much smaller , no more filling CreateInfo and binding each cluster by hand , and in order to add a new cluster there is no need to touch RenderGraph
or Core at all if only passes use it

[ADD] VS extension for MDL now understands **Parameter** ( version 0.3.0 )


## MUD

Fixed MUD pulling 7ms to work , problem was with reading all the same data for literally nothing , fixed with groupshared memory
Now MUD works at 60-90 FPS , better than JDU 


## PATCH 21.12 

Added **groupshared** reading pixels for Bilateral filtering , since it was pulling 1ms , now its 0.3
Also fixed RayTracing pulling 5ms -> 3ms now

## PATCH 22.12

Started on building high end denoiser named SWAMP :

**Spatial-temporal Weighted Alpha Mox Predictor** - final denoiser as a end of the evolution that combines everything that i learn so far
[SVGF , ReBLUR , NKPD , JDU , MUD] : all of these combined in one, same U - net but better realization 

Started making shaders only : added SWAMP as a SourceCluster , therefore its only on building stage


## PATCH 24.12

Added high end denoiser , as a last evolution of all my denoisers named **SWAMP** - *Spatial-temporal Weighted Affinity Mox Predictor*
The AI that produces special affinities for each pixel , those are going to be used in Spatial

Comparing to MUD , its faster ,requires less amount of tensor cores , since the input vector is no more 250.... values , its only 24 per pixel , 10 times less

The image is better at adapting , since the biggest value of denoising is on spatial accumulation, which is better comparing to M.U.D , since MUD was more a temporal accumulation
Both has really good upscalled image with high quality of details comparing to JDU and NKPD

as a result we got these numbers in comparison

| Denoiser | GPU passes | GPU time |
|---|---|---|
| **NKPD** | NKPDInference_Diffuse + NKPDInference_Indirect + apply | *not measured yet* | -> NOTE: the values of NKPD for indirect wont be recorded anymore , since the resolution of indirect is lower and NKPD is not designed to upscale
| **JDU** | JDU passes | *not measured yet* |
| **MUD** | MUDPass 1.62 + MUDApply 0.03 | **1.65 ms** |
| **SWAMP** | first layer 0.28 + hidden layers 0.36 + temporal and spatial 0.49 | **1.13 ms** |

> MUD and SWAMP are measured from the same static camera . While the camera moves , the temporal and spatial pass of SWAMP takes 0.6 - 1.0 ms

> Something coming out pretty soon... *MOSS* - **mox Oriented Surface Samples**

## NOTE

SWAMP is in beta stage i would say , since i still dont like the result of spatial , i will think about how to make it better. 
> HOWEVER , i was thinking how should AI know how exactly should be it denoised ? it doesnt know the geometry, it only predicts , a helping hand
> the real value should be made by algorithm to make indirect image clean , for example ReSTIR directional of my RSP, however RSP is still pretty noisy
> i dont think MUD or SWAMP should be able to clean image , same for ReBLUR or any other denoisers. I also saw Cyberpunk having noise while moving at some points. 
> i dont think its bad or good, its only my theory , we will see after i add **MOSS**


## PATCH 26.12

Added DEMO for new and last evolution of my Lichen + RSP named : **MOSS** - *Mox Oriented Surface Samples*

> RSP and lichen has both same problem. Lichen has a huge noise and big build size for far pixels
> i thought why cant i make a cascade caching system like SHaRC but with probes ? Why probes ? Pretty simple
> those can be used for spatial which is great.
> However its not the only power of MOSS: its faster , there no real time values for now , since its DEMO.
> However i must say that dispatch difference with RSP and MOSS right now is 0.3-0.4ms of MOSS to 0.7ms from RSP
> MOSS still has problems with perfect allocation and history storage. MOSS require nearly 300mb for it to work
> MOSS atlas is read differently from DDGI idea. each texel is now not a direction but a geometry! based on how far from the P is from probe position
> Cascade system works perfectly as i expected , however allocation is raw for now ,therefore i dont want to show it just yet


## PATCH 29.12

Fixed MOSS producing noise during camera movement. For now, MOSS is the best GI algorithm, that does not produce noise during movement 
> its quite simple , since the MOSS is world cache , therefore it takes more about thinking how to reset cache instead of accumulations

MOSS is now in BETA state , since it works better than RSP at movement at the same or a little bit less FPS , but provides with cleaner image

## PATCH 30.12 END OF GI 

Probably last touch of GI in this year , since im satisfied with the result

**NEW GI METHOD RSP + MOSS**

It is the last evolution of my all ideas. Lets make a deep dive into scheme

## WHY MOSS IS NO LONGER SOLO GI ? 

In previous stage , MOSS was a alternative algorithm for GI implementation, however it had problems with those places without any story.
RSP was better in that question. Both of them answer 2 different questions , we can not debate which GI algorithm is better.

MOSS : "what is the indirect radiance in this world space position ?"
RSP : "what is the indirect radiance that is on the screen?"

Both of them are about *indirect radiance* and i know that. However, both of them have 2 different solutions to their problem

MOSS was the best Cache algorithm i have ever made , it trully erases any artifacts during lack of history based on screen history
RSP is the fastest at tracing rays , since its Screen probes but with RT elements

## COMBINATION

I asked myself , why do i have to make one more algorithm that has a amazing perfomance , if i can combine it with previous ? 
Thats how MRSP was born : *MOSS & RSP*
RSP here is mostly about tracing rays for the screen , and it is what he does the best , the speed and accurancy are great. That is imporant for caching
, thats why MOSS comes in hand. When the cache is enough we dont have to trace so many rays now , we can ask MOSS. We still have the same system as for Lichen ( LVA )
for checking if the cache is accurate to the local enviroment ( for dynamic GI )

## RESULTS

Same high FPS as RSP had , but now there is no artifacts during movement or lack of history.
> As a cache for RSP the passes of MOSS take about **0.5 ms** of the GPU ( RTX 5090 ) , most of it is the *request* ( 0.3 ms )

Thats also why i think that it is the end for RTXGI for now , since i have made what i wanted , 3 personal GI for RT
**Lichen , RSP , MOSS** : it was fun to develop them

NOW: MOSS is no longer an alternative GI , RSP + MOSS is now a whole *MVE GI system*. And its not in Beta stage now


## PATCH 31.12

The last Patch in this year.
Brand new Fmox files , that declare **NodeFamily**

## NODE FAMILY

NodeFamily is a group of nodes based on the same idea , for example NRC or SWAMP

A family is declared in a `.fmox` file ( see `include/GeneralPasses` ) :

```
// the name of the family , required and only one
Family Example

// a simple node : it does everything by itself
Node __compute__ Name
{
    // Shaders/folder/shader.hlsl and Shaders/folder/shader.mox
    Path = <"folder/shader">
    // or PushConstantData = Source.name
    PushConstant = 1
    // the dispatch is taken from the buffer
    IndirectData = Source.indirectBuffer
    // int , float or "string"
    [Parameter( name , 1 )]
}

// a node with its own class , which inherits NodeChild
Node __unique__ ClassName
{
    Path = <"folder/shader">
}
```

Only `Path` is required , the other lines are optional . A comment has to be on its own line .

### Node types

- `__compute__` and `__typical__` : one compute shader and one dispatch , no class is needed
- `__unique__` : the class has its own `initPass` and `executePass` , it is registered by `MOX_REGISTRATE_NODE_CHILD` , and the name of the node is the name of the class registration
- `__multipass__` : several shaders with one `.mox` , also needs its own class

### Lines of a node

- `Path` : the shader and the `.mox` of the node , under `Shaders`
- `MoxPath` : only for multipass , one `.mox` for all the shaders
- `PushConstant` : a constant value of 4 bytes
- `PushConstantData` : the value is taken from the parameter of a SourceCluster
- `IndirectData` : the indirect buffer of a SourceCluster , the node needs no dispatch size
- `Parameter` : additional data which the class of the node can read

### What stays in C++

The conditions and the dispatch sizes are not in the file . A family gets one condition for all of its nodes , or a map : name of the node -> condition . The sizes are given by `setupDispatch` , and the order of the passes is still set by the RenderGraph lists , the nodes are taken by `getNode( name )` .

The same shader can be used by two nodes with different names and conditions , like `RSPTracePass` in LRSP and `RSPTraceMOSS` in MRSP .

