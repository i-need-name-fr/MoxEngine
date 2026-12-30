#pragma once

// the SourceClusters : the sets of descriptors that the passes read and write ( every one is a SourceCluster )
#include "../moxSourceCluster/SourceCluster.hpp"
#include "../moxSourceCluster/SceneBuffers.hpp"
#include "../moxSourceCluster/SceneImages.hpp"
#include "../moxSourceCluster/SceneReSTIR.hpp"
#include "../moxSourceCluster/AtmoScat.hpp"
#include "../moxSourceCluster/LightHub.hpp"
#include "../moxSourceCluster/TextureHub.hpp"
#include "../moxSourceCluster/Lichen.hpp"
#include "../moxSourceCluster/VolSource.hpp"
#include "../moxObject/VertexHeap.hpp"
#include "../moxSourceCluster/BloomSource.hpp"
#include "../moxSourceCluster/CascadeShadow.hpp"
#include "../moxSourceCluster/MOSS.hpp"
#include "../AI/JDU/JDU.hpp"
#include "../AI/MUD/MUD.hpp"
#include "../AI/SWAMP/SWAMP.hpp"
// all the passes
#include "../GeneralPasses/Passes.hpp"
#include "../moxObject/EntityForge.hpp"
#include "../utils/SkyManager/SkyManager.hpp"
#include "../moxNode/RenderGraph.hpp"

// the scene : exactly ONE of them is 1 . the lamps come with their scene ( San Miguel has none )
#define MVE_SPONZA_MODEL 0
#define MVE_SPONZA_INTEL_MODEL 1
#define MVE_SAN_MIGUEL_MODEL 0

#define MOX_MOSS_CONDITIONAL_ALLOCATION 1

#if (MVE_SPONZA_MODEL + MVE_SPONZA_INTEL_MODEL + MVE_SAN_MIGUEL_MODEL) != 1
    #error "exactly one of MVE_SPONZA_MODEL , MVE_SPONZA_INTEL_MODEL , MVE_SAN_MIGUEL_MODEL has to be 1"
#endif

namespace mox
{
    class mCore final
    {
        inline static constexpr uint32_t RayTracingRequired = 2;
        inline static constexpr uint32_t PathTracingRequired = 3;
        inline static constexpr uint32_t RasterizationRequired = 1;
        inline static constexpr std::string RasterizationPath = "4356456sdf";
        inline static constexpr std::string RayTracingPath = "q3456wera";
        inline static constexpr std::string PathTracingPath = "f34q5rtggw45";

        struct {
            Source::pSceneBuffers buffers{};
            Source::pVolSource vol{};
            Source::pSceneImages images{};
            Source::pLightHub lights{};
            Source::pTextureHub textures{};
            Source::pAtmoScat atmo{};
            Source::pLichen lichen{};
            Source::AI::pJDU jdu{};
            std::shared_ptr<Source::AI::MUD> mud{};
            std::shared_ptr<Source::AI::SWAMP> swamp{};
            Source::pBloomSource bloom{};
            Source::pRSP rsp{};
            Source::pMOSS moss{};
        } sources;


    public:

        mCore()
        {
            const auto result = init();
            if(!result.has_value())
            {
                engineLogger(result);
                processDelete();
                THROW_MESSAGE;
            }
        }   

        ~mCore() noexcept
        {
            processDelete();
        }

        void mainLoop(){
            float lastSecond = 0.0f;

            recordFunction = [this](VkCommandBuffer& cmd , const uint32_t id)-> ErrorDataOutput<void>{

                recordCmd(cmd , id);

                return {};
            };
            while(!glfwWindowShouldClose(context->window->window)){
                context->stream->beginFrame(static_cast<uint32_t>(context->sc->frameIndex));
                glfwPollEvents();
                const float time  = glfwGetTime();
                const uint32_t timeInt = static_cast<uint32_t>(time);
                const uint32_t lastTimeInt = static_cast<uint32_t>(lastSecond);
                dt = time - lastSecond;
                lastSecond = time;

                if(!context->user->openedMenu) context->user->assetinput(context->window->window , dt);
                context->stream->marker(sl::PCLMarker::eSimulationEnd);
                const auto result = context->processQueueLoop(recordFunction);
                if(!result.has_value()){
                    engineLogger(result);
                    return;
                }

                if(timeInt > lastTimeInt)
                {
                    const sl::DLSSGState state = context->stream->getStatus();
                    std::cout << "DLSS-G : status = " << static_cast<uint32_t>(state.status)
                              << " , presented last second = " << state.numFramesActuallyPresented
                              << " , max generated = " << state.numFramesToGenerateMax
                              << " , vsync support = " << (state.bIsVsyncSupportAvailable == sl::Boolean::eTrue) << "\n";
                    if(timeInt % 10 == 0)
                    {
                        #if MOX_JDU_TRAINING_REQUIRED
                            sources.jdu->logLoss();
                        #endif
                    }
                }
            }
        }


    private:

        void processDelete() noexcept
        {
            // every step is written BEFORE it starts : if the process dies , the last line of the log is the step that did it
            const auto step = [](const char* what)
            {
                ErrorDataType message{MOX_ERROR_TYPE_NONE , std::string("shutdown : ") + what};
                engineLogger(&message);
            };

            step("wait for the GPU");
            if(context && context->logicalDevice && context->logicalDevice->device)
            {
                mox::deviceWaitIdle(context->logicalDevice->device);
            }

#if MOX_CSM_DUMP_ON_EXIT
            step("the dump of the cascades");
            if(csmPass) csmPass->saveCascades("csm_dump");
#endif

            step("the passes");
            mindirect = nullptr;
            guiPass = nullptr;
            rt = nullptr;
            pt = nullptr;
            mrt = nullptr;
            pProcess = nullptr;
            volumentric = nullptr;
            rsv = nullptr;
            evUpdate = nullptr;
            hdrae = nullptr;
            dlssPass = nullptr;
            hdr = nullptr;
            relaxs = nullptr;
            relaxt = nullptr;
            reblurs_indirect = nullptr;
            reblurt_indirect = nullptr;
            reblurs = nullptr;
            reblurt = nullptr;
            bf = nullptr;
            ao = nullptr;
            forward = nullptr;
            deferred = nullptr;
            csmMatrix = nullptr;
            rastIndirect = nullptr;
            lightPass = nullptr;
            csmPass = nullptr;

            nrct = nullptr;
            nrctRSP = nullptr;
            nrcb = nullptr;
            nrcApply = nullptr;

            nkpdt = nullptr;
            nkpdb = nullptr;
            nkpdbi = nullptr;

            jdut = nullptr;
            jdub = nullptr;
            jdua = nullptr;
            jdup = nullptr;
            jdur = nullptr;
            mudp = nullptr;
            mudb = nullptr;
            mudApply = nullptr;

            rspUpdate = nullptr;
            rspTrace = nullptr;

            SWAMP1layer = nullptr;
            swampHidden = nullptr;
            swampOutput = nullptr;

            mudTrain = nullptr;
            mudCopyRaw = nullptr;
            swampCopyRaw = nullptr;
            swampTrain = nullptr;
            swampBack = nullptr;

            lichenRecycle = nullptr;
            lichenSpawn = nullptr;
            lichenView = nullptr;

            nkpdi = nullptr;
            nkpdd = nullptr;
            nkpdApply = nullptr;

            mossAllocation = nullptr;
            mossRequest = nullptr;
            mossReset = nullptr;
            mossTranslaterIndirect = nullptr;
            mossUpdateProbes = nullptr;
            mossSetupProbes = nullptr;
            mossView = nullptr;
            mossWriteRadiance = nullptr;
            mossSpatial = nullptr;

            rtI = nullptr;
            ptI = nullptr;

            step("the graph");
            graph = RenderGraph{};
#if MOX_GPU_TIMERS_REQUIRED
            gpuTimers.reset();   // the query pool : the device is alive still , the GPU is idle
#endif
            recordFunction = {};
            sources.jdu = nullptr;
            sources.mud = nullptr;
            sources.swamp = nullptr;
            step("the sky manager");
            skyManager = nullptr;
            step("the entity forge ( the models and the heap )");
            eForge = nullptr;

            step("the sources");
            sources.lichen = nullptr;
            sources.vol = nullptr;
            sources.lights = nullptr;
            sources.atmo = nullptr;
            sources.textures = nullptr;
            sources.images = nullptr;
            sources.buffers = nullptr;
            sources.bloom = nullptr;
            sources.moss = nullptr;

            sources.rsp = nullptr;

            step("the context ( the swapchain , the queues , Streamline , the device )");
            context = nullptr;
            step("done");
        }

        // init

        MOX_NO_DISCARD ErrorDataOutput<void> init() noexcept
        {
            {
                const auto result = initSources();
                MOX_CHECK_RESULT(result);
            }

            {
                const auto result = createModels();
                MOX_CHECK_RESULT(result);
            }

            {
                const auto result = createLights();
                MOX_CHECK_RESULT(result);
            }

            {
                const auto result = initPasses();
                MOX_CHECK_RESULT(result);
            }

            setDefaultSettings();

            return {};
        }

        // all sources

        MOX_NO_DISCARD ErrorDataOutput<void> initSources() noexcept
        {   

            try
            {
                moxContext2::CreateInfo info{};
                // the queues of the multi threading are made by StreamForge ( moxContext2::forgeGraphicsCount / forgeComputeCount : 10 graphics + 5 compute ) , so the old counters are 0 . the graphics
                // family of the GPU has 16 queues : 2 ( the engine ) + 10 ( the forge ) + the queues of Streamline ( 1 - 2 ) , these two counters would be ADDED to them ( 2 + 15 + 10 = 27 > 16 )
                info.asyncMultiThreadQueueCount = 0;
                info.multithreadQueueCount = 0;
                context = std::make_shared<moxContext2>(info);
                graph = RenderGraph(context.get());

                {
                    moxContext2* ctx = context.get();

                    // the graph creates the clusters and binds them , here they are kept since Core and EntityForge use them directly
                    {
                        const ErrorDataOutput<void> results[] = {
                            graph.createSource(sources.buffers) , graph.createSource(sources.images) ,
                            graph.createSource(sources.textures) , graph.createSource(sources.lights) , graph.createSource(sources.vol) ,
                            graph.createSource(sources.lichen) ,
                            graph.createSource(sources.jdu) , graph.createSource(sources.mud) , graph.createSource(sources.rsp) , graph.createSource(sources.swamp) ,
                            graph.createSource(sources.bloom) , graph.createSource(sources.moss)
                        };

                        for(const auto& result : results)
                        {
                            MOX_CHECK_RESULT(result)
                        }
                    }

                    {
                        utils::SkyManager::CreateInfo info{};
                        info.context = ctx;
                        info.sceneBuffers = sources.buffers.get();
                        info.IBL = "../Shaders/AtmoSphereScat/IBLcompute.hlsl";
                        info.MS = "../Shaders/AtmoSphereScat/multiScattering.hlsl";
                        info.transition = "../Shaders/AtmoSphereScat/transitionCube.hlsl";
                        info.transmission = "../Shaders/AtmoSphereScat/transmissionLUT.hlsl";
                        info.skyview = "../Shaders/AtmoSphereScat/SkyViewLUT.hlsl";
                        skyManager = std::make_shared<utils::SkyManager>(info);
                        sources.atmo = skyManager->source;
                    }

                    {
                        utils::EntityForge::CreateInfo info{};
                        info.context = ctx;
                        info.txHub = sources.textures.get();
                        info.lHub = sources.lights.get();
                        eForge = std::make_shared<utils::EntityForge>(info);
                    }
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create the context or one of the sources , please check the logs above");
            }

            return {};
        }

        // all models

        [[nodiscard]] static glm::mat4 intelSponzaMatrix() noexcept{
            glm::mat4 model(1.0f);
            model = glm::translate(model , glm::vec3(-20.0f , 10.2f , 0.0f));
            model = glm::scale(model , glm::vec3(2.5f));
            return model;
        }

        [[nodiscard]] static glm::mat4 jungleRuinsMatrix() noexcept{
            return glm::translate(glm::mat4(1.0f) , glm::vec3(800.0f - 543.0f , 10.0f , 809.0f));
        }

        MOX_NO_DISCARD ErrorDataOutput<void> createModels() noexcept
        {


            const auto addModel = [this](const char* name , const char* path , const bool skipBlend) -> void
            {
                Model3::CreateInfo info{};
                info.color = glm::vec3(0.0f);
                info.modelPath = path;
                info.metallic = 0.0f;
                info.roughness = 1.0f;
                info.skipBlend = skipBlend;
                info.randomSSS = true;
                utils::ForgeBluePrint print{};
                print.mInfo = info;
                print.name = name;
                print.type = utils::moxBluePrintModel3;
                print.eInfo = {};
                eForge->addBluePrint(print);
            };

        #if MVE_SPONZA_MODEL
            addModel("sponza" , "../models/Sponza/Sponza.gltf" , false);
        #elif MVE_SPONZA_INTEL_MODEL
            // one scene of three files : the add-ons are exported in the same space as the main one
            addModel("sponza" , "../models/IntelSponza/Main/NewSponza_Main_glTF_003.gltf" , true);
            addModel("curtains" , "../models/IntelSponza/Curtains/NewSponza_Curtains_glTF.gltf" , false);
            addModel("ivyGrowth" , "../models/IntelSponza/Ivy/NewSponza_IvyGrowth_glTF.gltf" , false);
        #else
            addModel("SanMiguel" , "../models/SanMiguel/san_miguel_low_poly.gltf" , true);
        #endif

            const auto result = eForge->execute();
            MOX_CHECK_RESULT(result)

        #if MVE_SPONZA_MODEL
            const glm::mat4 model = glm::scale(glm::translate(glm::mat4(1.0f) , glm::vec3(0.0f , 10.0f , 0.0f)) , glm::vec3(2.0f));
            eForge->setMatrixM("sponza" , model , 0);
        #elif MVE_SPONZA_INTEL_MODEL
            eForge->setMatrixM("sponza" , intelSponzaMatrix() , 0);
            eForge->setMatrixM("curtains" , intelSponzaMatrix() , 0);
            eForge->setMatrixM("ivyGrowth" , intelSponzaMatrix() , 0);
        #else
            const glm::mat4 model = glm::scale(glm::translate(glm::mat4(1.0f) , glm::vec3(100.0f , 10.0f , 0.0f)) , glm::vec3(3.0f));
            eForge->setMatrixM("SanMiguel" , model , 0);
        #endif

            return {};
        }

        // all lights

        [[nodiscard]] ErrorDataOutput<void> createLights() noexcept{
            // 3 lights
            {
                std::vector<lg::LightSource> lights(lightCount);

                for(auto& l : lights) l.type = MOX_AREA_LIGHT_TYPE_SPHERE;

                std::mt19937 rng{std::random_device{}()};
                const auto rnd = [&rng](const float low , const float high){
                    // the order of the limits does not matter ( the distribution asserts when low is bigger than high , and the program is aborted )
                    return std::uniform_real_distribution<float>(std::min(low , high) , std::max(low , high))(rng);
                };

                for(uint32_t i = 0 ; i < lightCount ; i++){
                    const float intensity = rnd(1.0f , 5.0f);
                    lights[i].diffuse = glm::vec3(rnd(0.4f , 1.0f) , rnd(0.4f , 1.0f) , rnd(0.4f , 1.0f)) * intensity;
                    lights[i].radius = rnd(15.0f , 30.0f);
                    lights[i].Linear = rnd(0.05f , 0.03f);
                    lights[i].Quadratic = rnd(0.02f , 0.004f);
                    lights[i].sourceRadius = rnd(1.0f , 2.5f);
                    lights[i].type = MOX_AREA_LIGHT_TYPE_SPHERE;
                    lights[i].direction = {0.0f , -1.0f , 0.0f};
                }

            #if MVE_SPONZA_MODEL
                lights[0].position = {-3.7f , 13.0f , -8.7f};
                lights[1].position = {-13.5f , 20.4f , -7.2f};
                lights[2].position = {15.5f , 12.6f , 7.2f};
            #elif MVE_SPONZA_INTEL_MODEL
                lights[0].position = {-44.6f , 20.6f , -0.3f};
                lights[1].position = {6.1f , 21.1f , -0.9f};
                lights[2].position = {-44.8f , 35.1f , 0.1f};
                lights[3].position = {-19.0f , 20.1f , -14.7f};
                lights[4].position = {-19.2f , 18.2f , 12.9f};
            #endif

                for(uint32_t i = 0 ; i < lights.size() ; i++){
                    sources.lights->addLight(lights[i] , std::format("light_{}" , i));
                }
            }
            return {};
        }
        
        MOX_NO_DISCARD ErrorDataOutput<void> initPasses() noexcept
        {
            if(!context || !sources.buffers || !sources.images || !sources.lights || !sources.textures || !sources.atmo || !sources.vol  || !sources.lichen)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create the passes , since the sources are not created ( initSources )");
            }

            if(!eForge || !eForge->heap)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create the passes , since VertexHeap does not exist ( the models have to be put together first )");
            }

            try
            {
                moxContext2* ctx = context.get();

                {
                    // only the ones which the graph does not create
                    SourceCluster* clusters[] = { sources.atmo.get() , eForge->heap.get() };

                    for(SourceCluster* cluster : clusters)
                    {
                        const auto result = graph.bindSourceCluster(cluster);
                        MOX_CHECK_RESULT(result)
                    }
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "CSMMatrix";
                    info.path_S = "../Shaders/CSM/processMatrix";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.CSM;};
                    info.dispatchExtent = VkExtent3D{MOX_CSM_MAX_CASCADE , 1u , 1u};   // one thread = one cascade
                    csmMatrix = std::make_shared<ComputeNode>(info);
                }

                {
                    Passes::mCSMPass::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/CSM/";
                    csmPass = std::make_shared<Passes::mCSMPass>(info);
                }

                {
                    Passes::mDeferredPass::CreateInfo info{};
                    info.context = ctx;
                    info.task_F = "../Shaders/DeferredRender/taskShader.hlsl";
                    info.mesh_F = "../Shaders/DeferredRender/meshShader.hlsl";
                    info.fragment_F = "../Shaders/DeferredRender/fragmentShader.hlsl";
                    info.general_F = "../Shaders/DeferredRender/general.mox";
                    deferred = std::make_shared<Passes::mDeferredPass>(info);
                }

                {
                    Passes::ForwardPlus::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/forwardPlus/forward";
                    forward = std::make_shared<Passes::ForwardPlus>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "AmbientOcclusion";
                    info.path_S = "../Shaders/AmbientOcclusion/AmbientOcclusion";
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.condition = [](const GeneralFeatures& f){return f.AO != AO_NOT_REQUIRED;};
                    ao = std::make_shared<ComputeNode>(info);
                }

                {
                    Passes::mRTPass::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/mRT/mRT";
                    mrt = std::make_shared<Passes::mRTPass>(info);
                }

                {
                    Passes::RayTracing::CreateInfo info{};
                    info.context = ctx;
                    info.directory = "../Shaders/RayTracing/";
                    info.moxName = "general";
                    rt = std::make_shared<Passes::RayTracing>(info);
                }

                {
                    Passes::PathTracing::CreateInfo info{};
                    info.context = ctx;
                    info.directory = "../Shaders/PathTracing/";
                    info.moxName = "pathTracing";
                    pt = std::make_shared<Passes::PathTracing>(info);
                }

                {
                    // the rasterization path : the indirect light by the screen space rays ( the probes of RSP if they leave the screen ) and the direct light with the shadow maps
                    ComputeNode::CreateInfo indirect{};
                    indirect.context = ctx;
                    indirect.NodeName = "RastIndirect";
                    indirect.path_S = "../Shaders/RastIndirect/RastIndirect";
                    indirect.dispatchExtent = ComputeNode::threadsFor(Source::indirectExtent(ctx->getResolutionExtent()));
                    rastIndirect = std::make_shared<ComputeNode>(indirect);

                    ComputeNode::CreateInfo light{};
                    light.context = ctx;
                    light.NodeName = "LightPass";
                    light.path_S = "../Shaders/LightPass/LightPass";
                    light.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    lightPass = std::make_shared<ComputeNode>(light);
                }

                {
                    Passes::mIndirectPass::CreateInfo info{};
                    info.context = context.get();
                    info.path_S = "../Shaders/DeferredRender/indirectPass";
                    mindirect = std::make_shared<Passes::mIndirectPass>(info);
                }

                {
                    Passes::BF::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/BF_singular/bilateralFilteringSingular";
                    bf = std::make_shared<Passes::BF>(info);
                }

                {
                    const VkExtent3D diffuseThreads = Passes::ReBLURNode::threadsFor(ctx->getResolutionExtent());
                    const VkExtent3D indirectThreads = Passes::ReBLURNode::threadsFor(Source::indirectExtent(ctx->getResolutionExtent()));

                    const auto makeReBLUR = [&](const char* name , const char* path , const bool indirect) -> Passes::pReBLURNode
                    {
                        Passes::ReBLURNode::CreateInfo info{};
                        info.context = ctx;
                        info.NodeName = name;
                        info.path_S = path;
                        info.dispatchExtent = indirect ? indirectThreads : diffuseThreads;
                        info.condition = indirect ? Passes::ReBLURNode::FeatureFunctionType([](const GeneralFeatures& f){return f.NKPDTrain != 0 || (MOX_SWAMP_TRAINING_REQUIRED && f.SWAMP != 0);})
                                                  : Passes::ReBLURNode::FeatureFunctionType([](const GeneralFeatures& f){return f.ReBLUR != 0;});
                        info.push = indirect ? 1u : 0u;
                        return std::make_shared<Passes::ReBLURNode>(info);
                    };

                    reblurt = makeReBLUR("ReBLURT_Diffuse" , "../Shaders/denoiser/ReBLUR_temporal" , false);
                    reblurs = makeReBLUR("ReBLURS_Diffuse" , "../Shaders/denoiser/ReBLUR_spatial" , false);
                    reblurt_indirect = makeReBLUR("ReBLURT_Indirect" , "../Shaders/denoiser/ReBLUR_temporal" , true);
                    reblurs_indirect = makeReBLUR("ReBLURS_Indirect" , "../Shaders/denoiser/ReBLUR_spatial" , true);
                }

                {
                    // ReLAX : the full resolution
                    const auto makeReLAX = [&](const char* name , const char* path) -> pComputeNode
                    {
                        ComputeNode::CreateInfo info{};
                        info.context = ctx;
                        info.NodeName = name;
                        info.path_S = path;
                        info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                        info.condition = [](const GeneralFeatures& f){return f.ReLAX != 0;};
                        return std::make_shared<ComputeNode>(info);
                    };

                    relaxt = makeReLAX("ReLAXT" , "../Shaders/denoiser/ReLAX_temporal");
                    relaxs = makeReLAX("ReLAXS" , "../Shaders/denoiser/ReLAX_spatial");
                }

                {
                    Passes::Volumentric::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/Volumentric/Volumentric";
                    info.extent = sources.vol->extent;
                    info.layerCount = Source::VolSource::layerCount;
                    volumentric = std::make_shared<Passes::Volumentric>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "RSV";
                    info.path_S = "../Shaders/RSV/RSV";
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.condition = [](const GeneralFeatures& f){return f.RSV != 0;};
                    rsv = std::make_shared<ComputeNode>(info);
                }

                {
                    Passes::PostProcess::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/PostProcess/PostProcess";
                    pProcess = std::make_shared<Passes::PostProcess>(info);
                }

                {
                    // HDRAE and HDR read DLSSImage : the real size of the window
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "HDRAE";
                    info.path_S = "../Shaders/HDR/HDRAE";
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->sc->extent);
                    hdrae = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "EVUpdatePass";
                    info.path_S = "../Shaders/HDR/updateEV";
                    info.dispatchExtent = {1 , 1 , 1};
                    evUpdate = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "HDR";
                    info.path_S = "../Shaders/HDR/HDR";
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->sc->extent);
                    hdr = std::make_shared<ComputeNode>(info);
                }

                {
                    Passes::DLSSPass::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/DLSS/DLSS";
                    info.depth = &deferred->depthBuffer;
                    dlssPass = std::make_shared<Passes::DLSSPass>(info);
                }

                {
                    Passes::NRCTrain::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NRC/trainingShader";
                    nrct = std::make_shared<Passes::NRCTrain>(info);
                }

                {
                    Passes::NRCTrain::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NRC/trainingRSPBasedShader";
                    info.fromRSP = true;
                    nrctRSP = std::make_shared<Passes::NRCTrain>(info);
                }

                {
                    Passes::NRCBack::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NRC/backstepShader";
                    nrcb = std::make_shared<Passes::NRCBack>(info);
                }

                {
                    // ONE pass : Adam of both layers , the hash grid , the translate and the annulment
                    Passes::NRCApply::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NRC/applyHash";
                    nrcApply = std::make_shared<Passes::NRCApply>(info);
                }

                // NKPD : the counters of the step , the backward ( two passes : the diffuse and the indirect signal , the push constant is the template argument ) and the Adam of the 3 layers
                {
                    Passes::NKPDTrain::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NKPD/trainingShader";
                    nkpdt = std::make_shared<Passes::NKPDTrain>(info);
                }

                {
                    Passes::NKPDBack<0>::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NKPD/backstepShader";
                    nkpdb = std::make_shared<Passes::NKPDBack<0>>(info);
                }

                {
                    Passes::NKPDBack<1>::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NKPD/backstepShader";
                    nkpdbi = std::make_shared<Passes::NKPDBack<1>>(info);
                }

                static_assert(Passes::NKPD_PASS_STEPS.size() == 1 , "the inference of NKPD is one ComputeNode : one dispatch . for several steps it needs a loop with the barriers");
                {
                    Passes::NKPDInferenceNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "NKPDInference_Indirect";
                    info.path_S = "../Shaders/NKPD/inferenceIndirect";
                    info.dispatchExtent = Passes::NKPDInferenceNode::threadsFor(Source::indirectExtent(ctx->getResolutionExtent()));
                    info.condition = [](const GeneralFeatures& f){return f.NKPD != 0 && MOX_INDIRECT_POOL_REQUIRED;};
                    info.push = Passes::NKPDPassPush{Passes::NKPD_PASS_STEPS[0] , 1u};
                    nkpdi = std::make_shared<Passes::NKPDInferenceNode>(info);
                }

                {
                    Passes::NKPDInferenceNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "NKPDInference_Diffuse";
                    info.path_S = "../Shaders/NKPD/inferenceDiffuse";
                    info.dispatchExtent = Passes::NKPDInferenceNode::threadsFor(ctx->getResolutionExtent());
                    info.condition = [](const GeneralFeatures& f){return f.NKPD != 0;};
                    info.push = Passes::NKPDPassPush{Passes::NKPD_PASS_STEPS[0] , 1u};
                    nkpdd = std::make_shared<Passes::NKPDInferenceNode>(info);
                }

                {
                    Passes::NKPDApply::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/NKPD/apply";
                    nkpdApply = std::make_shared<Passes::NKPDApply>(info);
                }

                {
                    Passes::JDUTrain::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/JDU/trainingShader";
                    jdut = std::make_shared<Passes::JDUTrain>(info);
                }

                {
                    Passes::JDUBack::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/JDU/backstepShader";
                    jdub = std::make_shared<Passes::JDUBack>(info);
                }

                { // apply
                    Passes::JDUApply::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/JDU/JDUapply";
                    jdua = std::make_shared<Passes::JDUApply>(info);
                }

                { // pass : the full resolution
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "JDUPass";
                    info.path_S = "../Shaders/JDU/JDUPass";
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.condition = [](const GeneralFeatures& f){return !f.NKPDTrain && (f.JDU || (MOX_MUD_TRAINING_REQUIRED && f.MUD));};   // the training of MUD : the last layer writes nothing , indirectFullImage comes from JDU
                    jdup = std::make_shared<ComputeNode>(info);
                }

                { 
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "JDURecord";
                    info.path_S = "../Shaders/JDU/JDURecord";
#if MOX_INDIRECT_POOL_REQUIRED
                    info.dispatchExtent = ComputeNode::threadsFor(Source::JDUExtent(ctx->getResolutionExtent()));
#else
                    info.dispatchExtent = ComputeNode::threadsFor(Source::indirectExtent(ctx->getResolutionExtent()));
#endif
                    info.condition = [](const GeneralFeatures& f){return !f.NKPDTrain && (f.JDU || (MOX_MUD_TRAINING_REQUIRED && f.MUD));};
                    jdur = std::make_shared<ComputeNode>(info);
                }

                {
                    Passes::GUIPass::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/GUI/GUIPass";
                    guiPass = std::make_shared<Passes::GUIPass>(info);
                }

                {
                    Passes::PathTracingIndirect::CreateInfo info{};
                    info.context = ctx;
                    info.directory = "../Shaders/PathTracingIndirect/";
                    info.moxName = "pathTracingIndirect";
                    ptI = std::make_shared<Passes::PathTracingIndirect>(info);
                }

                {
                    Passes::RayTracingIndirect::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/RayTracingIndirect/RayTracingIndirect";
                    rtI = std::make_shared<Passes::RayTracingIndirect>(info);
                }

                {
                    // the probes trace over the ATLAS ( every texel of a probe ) , the update goes over the PROBES
                    const ::RSP::RSPGeneralInfo& rspData = sources.rsp->generalData;

                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "RSPTracePass";
                    info.path_S = "../Shaders/RSP/probeRT";
                    info.dispatchExtent = ComputeNode::threadsFor(VkExtent2D{rspData.atlasWidth , rspData.atlasHeight});
                    info.condition = [](const GeneralFeatures& f){return f.RSP != 0;};
                    rspTrace = std::make_shared<ComputeNode>(info);

                    ComputeNode::CreateInfo update{};
                    update.context = ctx;
                    update.NodeName = "RSPUpdate";
                    update.path_S = "../Shaders/RSP/updatePositions";
                    update.dispatchExtent = ComputeNode::threadsFor(VkExtent2D{rspData.probesPerX , rspData.probesPerY});
                    update.condition = [](const GeneralFeatures& f){return f.RSP != 0;};
                    rspUpdate = std::make_shared<ComputeNode>(update);
                }

                {
                    // Lichen : recycle frees the far probes and resets the requests ( before RSPUpdate ) , spawn takes the requests ( after it )
                    ComputeNode::CreateInfo recycle{};
                    recycle.context = ctx;
                    recycle.NodeName = "LichenRecycle";
                    recycle.path_S = "../Shaders/Lichen/allocation";
                    recycle.dispatchExtent = VkExtent3D{MOX_LICHEN_PROBES_PER_ROW * MOX_LICHEN_PROBES_PER_ROW , 1u , 1u};
                    recycle.condition = [](const GeneralFeatures& f){return f.RSP != 0 && f.useLichen != 0;};
                    lichenRecycle = std::make_shared<ComputeNode>(recycle);

                    ComputeNode::CreateInfo spawn{};
                    spawn.context = ctx;
                    spawn.NodeName = "LichenSpawn";
                    spawn.path_S = "../Shaders/Lichen/selection";
                    spawn.indirect = sources.lichen->indirectBuffer.get();
                    spawn.condition = [](const GeneralFeatures& f){return f.RSP != 0 && f.useLichen != 0;};
                    lichenSpawn = std::make_shared<ComputeNode>(spawn);

                    // the debug view : the probes over the picture
                    ComputeNode::CreateInfo view{};
                    view.context = ctx;
                    view.NodeName = "LichenView";
                    view.path_S = "../Shaders/Lichen/view";
                    view.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    view.condition = [](const GeneralFeatures& f){return f.viewLichen != 0;};
                    lichenView = std::make_shared<ComputeNode>(view);

                    // the same view for MOSS
                    ComputeNode::CreateInfo viewOfMOSS = view;
                    viewOfMOSS.NodeName = "MOSSView";
                    viewOfMOSS.path_S = "../Shaders/MOSS/view";
                    viewOfMOSS.condition = [](const GeneralFeatures& f){return f.viewMOSS != 0 && f.viewMOSS != 5u;};   // 5 is drawn by the RT indirect pass
                    mossView = std::make_shared<ComputeNode>(viewOfMOSS);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MUDTrain";
                    info.condition = [](const GeneralFeatures& f) -> bool {return MOX_MUD_TRAINING_REQUIRED && f.MUD != 0;};
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.path_S = "../Shaders/MUD/training";
                    mudTrain = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MUDCopyRaw";
                    info.condition = [](const GeneralFeatures& f) -> bool {return MOX_MUD_TRAINING_REQUIRED && f.MUD != 0;};
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.path_S = "../Shaders/MUD/copyRaw";
                    mudCopyRaw = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.NodeName = "SWAMP1layer";
                    info.condition = [](const GeneralFeatures&f )-> bool {return f.SWAMP;};
                    info.context = ctx;
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.indirect = nullptr;
                    info.path_S = "../Shaders/SWAMP/ProcessFirstLayer";

                    SWAMP1layer = std::make_shared<ComputeNode>(info);
                }


                if(MOX_SWAMP_TRAINING_REQUIRED)
                {
                    // the raw signal for the backward pass : before ReBLUR ( the teacher ) cleans it in place
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "SWAMPCopyRaw";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.SWAMP;};
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.path_S = "../Shaders/SWAMP/copyRaw";
                    swampCopyRaw = std::make_shared<ComputeNode>(info);
                }

                if(MOX_SWAMP_TRAINING_REQUIRED)
                {
                    // the counters of Adam : one group , BEFORE the backward pass
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "SWAMPTrain";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.SWAMP;};
                    info.dispatchExtent = VkExtent3D{1u , 1u , 1u};
                    info.path_S = "../Shaders/SWAMP/training";
                    swampTrain = std::make_shared<ComputeNode>(info);
                }

                if(MOX_SWAMP_TRAINING_REQUIRED)
                {
                    Passes::SWAMPBackstep::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/SWAMP/backstep";
                    swampBack = std::make_shared<Passes::SWAMPBackstep>(info);
                }

                {
                    Passes::SWAMPPass::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/SWAMP/ProcessHiddenLayer";
                    swampHidden = std::make_shared<Passes::SWAMPPass>(info);
                }

                {
                    Passes::SWAMPOutputPass::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/SWAMP/ProcessOutputLayer";
                    swampOutput = std::make_shared<Passes::SWAMPOutputPass>(info);
                }
                #if MOX_MOSS_CONDITIONAL_ALLOCATION
                {
                    Passes::MOSSAllocation::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/MOSS/allocation";

                    mossAllocation = std::make_shared<Passes::MOSSAllocation>(info);
                }
                #else
                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSAllocation";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT;};
                    info.dispatchExtent = VkExtent3D{sources.moss->getInfo().totalProbeCount , 1u , 1u};
                    info.path_S = "../Shaders/MOSS/allocation";
                    mossAllocation = std::make_shared<ComputeNode>(info);
                }
                #endif


                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSRequest";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT || f.MOSSRSP;};
                    info.dispatchExtent = ComputeNode::threadsFor(VkExtent2D{(context->getResolutionExtent().width + MOX_MOSS_PROBE_DIVISOR - 1u) / MOX_MOSS_PROBE_DIVISOR ,
                        (context->getResolutionExtent().height + MOX_MOSS_PROBE_DIVISOR - 1u) / MOX_MOSS_PROBE_DIVISOR});   // one thread per tile
                    info.path_S = "../Shaders/MOSS/requestPositions";
                    mossRequest = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSSpatial";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSSRSP;};
                    info.dispatchExtent = { 1 , 1 , 1};
                    info.path_S = "../Shaders/MOSS/spatial";
                    info.indirect = sources.moss->indirectBuffer.get();
                    mossSpatial = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSWriteRadiance";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSSRSP;};
                    info.dispatchExtent = ComputeNode::threadsFor(VkExtent2D{(context->getResolutionExtent().width + MOX_MOSS_PROBE_DIVISOR - 1u) / MOX_MOSS_PROBE_DIVISOR ,
                        (context->getResolutionExtent().height + MOX_MOSS_PROBE_DIVISOR - 1u) / MOX_MOSS_PROBE_DIVISOR});   // one thread per tile
                    info.path_S = "../Shaders/MOSS/writeRadiance";
                    mossWriteRadiance = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSReset";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT || f.MOSSRSP;};
                    info.dispatchExtent = { 1 , 1 , 1};
                    info.path_S = "../Shaders/MOSS/resetCounters";
                    mossReset = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSTranslate";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT || f.MOSSRSP;};
                    info.dispatchExtent = { 1 , 1 , 1};
                    info.path_S = "../Shaders/MOSS/translateIndirect";
                    mossTranslaterIndirect = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSSetupProbes";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT || f.MOSSRSP;};
                    info.dispatchExtent = { 1 , 1 , 1};
                    info.path_S = "../Shaders/MOSS/setupProbes";
                    info.indirect = sources.moss->indirectBuffer.get();
                    mossSetupProbes = std::make_shared<ComputeNode>(info);
                }

                {
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MOSSUpdateProbe";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT;};
                    info.dispatchExtent = { 1 , 1 , 1};
                    info.path_S = "../Shaders/MOSS/updateAtlas";
                    info.indirect = sources.moss->indirectBuffer.get();
                    mossUpdateProbes = std::make_shared<ComputeNode>(info);
                }


                {
                    Passes::MUDPass::CreateInfo info{};
                    info.context = ctx;
#if MOX_MUD_TRAINING_REQUIRED
                    info.path_S = "../Shaders/MUD/processFirstLayerTrain";
#else
                    info.path_S = "../Shaders/MUD/processFirstLayer";
#endif
                    mudp = std::make_shared<Passes::MUDPass>(info);
                }

#if MOX_MUD_TRAINING_REQUIRED
                {
                    Passes::MUDbackstep::CreateInfo info{};
                    info.context = ctx;
                    info.path_S = "../Shaders/MUD/backstep";
                    mudb = std::make_shared<Passes::MUDbackstep>(info);
                }
#else
                {
                    // the result of the net goes to diffuseImage ( the training : the teacher has made it , the net does not write there )
                    ComputeNode::CreateInfo info{};
                    info.context = ctx;
                    info.NodeName = "MUDApply";
                    info.condition = [](const GeneralFeatures& f) -> bool {return f.MUD != 0;};
                    info.dispatchExtent = ComputeNode::threadsFor(ctx->getResolutionExtent());
                    info.path_S = "../Shaders/MUD/applyDiffuse";
                    mudApply = std::make_shared<ComputeNode>(info);
                }
#endif
                
                // the training of SWAMP : ReBLUR ( the teacher ) runs AFTER the forward of SWAMP and the copy of the raw signal
                const auto orderForSWAMPTraining = [&](std::vector<NodePass*>& order)
                {
                    if(!MOX_SWAMP_TRAINING_REQUIRED) return;

                    NodePass* const teacher[] = {reblurt.get() , reblurs.get() , reblurt_indirect.get() , reblurs_indirect.get()};
                    for(NodePass* pass : teacher) std::erase(order , pass);

                    const auto after = std::find(order.begin() , order.end() , static_cast<NodePass*>(swampCopyRaw.get()));
                    order.insert(after == order.end() ? after : after + 1 , std::begin(teacher) , std::end(teacher));
                };

                {
                    std::vector<NodePass*> order = {
                        mindirect.get() , deferred.get() , csmMatrix.get() , csmPass.get() , mrt.get() , forward.get(), nrct.get() , nrctRSP.get() , nrcb.get() , nrcApply.get()
                        , lichenRecycle.get() ,mossReset.get() , rspUpdate.get() , lichenSpawn.get(), rspTrace.get(), mossRequest.get() , mossAllocation.get() , mossSetupProbes.get() , mossTranslaterIndirect.get() , mossUpdateProbes.get()  , rtI.get() ,rt.get() , ao.get() , bf.get() ,
                        // the indirect one after the indirect spatial pass . the counters first , the Adam of the 3 layers ( and the translate of the weights ) after both backward passes
                        reblurt.get() , reblurs.get() , nkpdt.get() , nkpdb.get() ,
                        reblurt_indirect.get() , reblurs_indirect.get() , nkpdbi.get() ,
                        nkpdApply.get() ,
                        relaxt.get() , relaxs.get() , mudCopyRaw.get() , nkpdd.get() , nkpdi.get() , jdut.get() , jdub.get() , jdua.get() , jdup.get() , jdur.get(),
                        mudp.get() , mudTrain.get() , mudb.get() , mudApply.get() ,
                        // SWAMP : the first layer ( with the variance ) -> the other layers -> temporal and spatial
                        SWAMP1layer.get() , swampHidden.get() , swampOutput.get() , swampCopyRaw.get() , swampTrain.get() , swampBack.get() ,
                        // DLSS ( or the copy ) right after PostProcess : HDRAE and HDR read DLSSImage
                        volumentric.get() , rsv.get() , pProcess.get(), mossWriteRadiance.get() , mossSpatial.get() , lichenView.get() , mossView.get() , dlssPass.get() , hdrae.get() , evUpdate.get() , hdr.get() , guiPass.get()
                    };

                    orderForSWAMPTraining(order);

                    for(NodePass* pass : order)
                    {
                        if(pass == nullptr) continue;   // the nodes of the training do not exist in the build without it
                        const auto result = graph.bindNodePass(pass , RayTracingPath);
                        MOX_CHECK_RESULT(result)
                    }
                }

                {
                    // the rasterization path : no ray tracing of the light ( the shadows are the cascades and the screen space rays ) , the denoisers and the post process are the same
                    std::vector<NodePass*> order = {
                        mindirect.get() , deferred.get() , csmMatrix.get() , csmPass.get() , forward.get() ,
                        lichenRecycle.get() , rspUpdate.get() , lichenSpawn.get() , rspTrace.get() , rastIndirect.get() , lightPass.get() , ao.get() , bf.get() ,
                        reblurt.get() , reblurs.get() , nkpdt.get() , nkpdb.get() ,
                        reblurt_indirect.get() , reblurs_indirect.get() , nkpdbi.get() ,
                        nkpdApply.get() ,
                        relaxt.get() , relaxs.get() , mudCopyRaw.get() , nkpdd.get() , nkpdi.get() , jdut.get() , jdub.get() , jdua.get() , jdup.get() , jdur.get(),
                        mudp.get() , mudTrain.get() , mudb.get() , mudApply.get() ,
                        // SWAMP : the first layer ( with the variance ) -> the other layers -> temporal and spatial
                        SWAMP1layer.get() , swampHidden.get() , swampOutput.get() , swampCopyRaw.get() , swampTrain.get() , swampBack.get() ,
                        volumentric.get() , pProcess.get() , lichenView.get() , mossView.get() , dlssPass.get() , hdrae.get() , evUpdate.get() , hdr.get() , guiPass.get()
                    };

                    orderForSWAMPTraining(order);

                    for(NodePass* pass : order)
                    {
                        if(pass == nullptr) continue;   // the nodes of the training do not exist in the build without it
                        const auto result = graph.bindNodePass(pass , RasterizationPath);
                        MOX_CHECK_RESULT(result)
                    }
                }

                {
                    std::vector<NodePass*> order = {
                        mindirect.get() , deferred.get() , csmMatrix.get() , csmPass.get() , mrt.get() , forward.get(), nrct.get() , nrctRSP.get() , nrcb.get() , nrcApply.get() , lichenRecycle.get() ,mossReset.get() , rspUpdate.get() , lichenSpawn.get(), mossRequest.get() , mossAllocation.get() , mossSetupProbes.get() , mossTranslaterIndirect.get() , mossUpdateProbes.get() , rspTrace.get() , ptI.get() ,  pt.get() , ao.get() , bf.get() ,
                        reblurt.get() , reblurs.get() , nkpdt.get() , nkpdb.get() ,
                        reblurt_indirect.get() , reblurs_indirect.get() , nkpdbi.get() ,
                        nkpdApply.get() ,
                        relaxt.get() , relaxs.get() , mudCopyRaw.get() , nkpdd.get() , nkpdi.get() , jdut.get() , jdub.get() ,jdua.get() , jdup.get() , jdur.get(),
                        mudp.get() , mudTrain.get() , mudb.get() , mudApply.get() ,
                        // SWAMP : the first layer ( with the variance ) -> the other layers -> temporal and spatial
                        SWAMP1layer.get() , swampHidden.get() , swampOutput.get() , swampCopyRaw.get() , swampTrain.get() , swampBack.get() ,
                        volumentric.get() , rsv.get() , pProcess.get(), mossWriteRadiance.get() , mossSpatial.get() , lichenView.get() , mossView.get() , dlssPass.get() , hdrae.get() , evUpdate.get() , hdr.get() , guiPass.get()
                    };

                    orderForSWAMPTraining(order);

                    for(NodePass* pass : order)
                    {
                        if(pass == nullptr) continue;   // the nodes of the training do not exist in the build without it
                        const auto result = graph.bindNodePass(pass , PathTracingPath);
                        MOX_CHECK_RESULT(result)
                    }
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create the passes , please check the logs above");
            }

            return {};
        }



        // update

        void update(VkCommandBuffer& cmd)
        {

            #if defined(MOX_JDU_TRAINING_MOVING_REQUIRED) && MOX_JDU_TRAINING_MOVING_REQUIRED 

                context->user->position = glm::mix(glm::vec3(-17.1 , 30.9 , 10) , glm::vec3(-17.1 , 30.9 , -10) , std::pow(glm::cos(glm::radians(glfwGetTime() * 10.0f)) , 2));

            #endif

            GeneralFeatures& features = featureSettings;
            features.currentMode = context->user->currentMode;
            FogVolume& fogData = fogSettings;
            fogData.dustTime = std::fmod(fogData.dustTime + dt , 3600.0f);
            SkyViewData& skyData = skySettings;
            SunSource& sun = sunSettings;
            GeneralInfo data = context->provideGeneralInfo(dt , lightCount , generalSettings);
            drawImGui(data , features , fogData , skyData , sun);
            generalSettings = data;

            if(generalSettings.prevViewProj == generalSettings.viewProj)
            {
                generalSettings.trainingIndex++;
            }
            else
            {
                generalSettings.trainingIndex = 0;
            }

            // the ground truth of the NKPD : the mean of the raw frames while the camera stands
            if(features.NKPDTrain && generalSettings.prevViewProj == generalSettings.viewProj) trainingFrames++;
            else trainingFrames = 0u;

            features.ReBLUR = data.ReBLUR;
            features.ReLAX = data.ReLAX;

            GeneralFeatures uploadedFeatures = features;
            // the reset of Lichen lives one frame : it waits until the recycle pass runs
            if(features.RSP && features.useLichen) features.resetLichen = 0u;
            GeneralInfo uploadedData = data;
            {
                bool warming = false;
                if(!features.NKPDTrain)
                {
                    nkpdTrainingTimer = MOX_TRAINING_START;
                }
                else if(nkpdTrainingTimer > 0.0f)
                {
                    nkpdTrainingTimer -= dt;
                    warming = true;
                }

                if(features.NKPDTrain && trainingFrames < MOX_TRAINING_WARMUP_FRAMES + MOX_TRAINING_MIN_FRAMES) warming = true;

                if(warming)
                {
                    uploadedFeatures.NKPDTrain = 0u;
                    uploadedFeatures.ReBLUR = 1u;
                    uploadedData.ReBLUR = 1u;
                }
            }
            uploadedData.trainingIndex = (features.NKPDTrain && trainingFrames > MOX_TRAINING_WARMUP_FRAMES) ? trainingFrames : 0u;   // ReBLUR : the accumulation of the ground truth ( the frames )

            sl::Constants slData = context->convertToConstants(data);
            static uint8_t reset = true;
            if(reset)
            {
                slData.reset = sl::Boolean::eTrue;
                reset = false;
            }
            context->stream->setConstants(slData);
            {
                static uint32_t dlssgCounter = 0u;
                if((dlssgCounter++ % 120u) == 60u)
                {
                    const sl::DLSSGState state = context->stream->getStatus();
                    ErrorDataType message{MOX_ERROR_TYPE_NONE , std::format("DLSS-G : status {} , frames presented per frame {} , min size {}" , static_cast<int32_t>(state.status) , state.numFramesActuallyPresented , state.minWidthOrHeight)};
                    engineLogger(&message);
                }
            }
            translateRecords(deferred->depthBuffer.get() , sources.images->motionVector.get() , sources.images->finalImage.get() , sources.images->guiCleanImage.get());

            const auto frameGeneration = context->stream->setFrameGeneration();
            if(!frameGeneration.has_value()) engineLogger(frameGeneration);

            sources.buffers->generalBuffer->updateBufferCmd(cmd ,uploadedData , VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT );
            sources.buffers->sunBuffer->updateBufferCmd(cmd ,sun , VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT );
            sources.vol->fogBuffer->updateBufferCmd(cmd ,fogData , VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT );
            sources.atmo->skyBuffer->updateBufferCmd(cmd ,skyData , VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT );
            sources.buffers->features->updateBufferCmd(cmd ,uploadedFeatures , VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT );
            sources.bloom->bloomBuffer->updateBufferCmd(cmd , bloomData , VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

            eForge->update(cmd);
            skyManager->update(cmd);
            sources.lights->lightShadowFade = features.lightShadowFade;
            sources.lights->updateGrid(cmd);
        }

        void setDefaultSettings() noexcept{
            generalSettings = GeneralInfo{};
            generalSettings.exposure = 1.6f;
            generalSettings.vignetteStrength = 0.4f;
            generalSettings.toneMapper = 0u;
            generalSettings.directWeight = 0.5f;
            generalSettings.indirectWeight = 0.5f;
            generalSettings.ambientInIndirect = 1;
            generalSettings.normalMapOpenGL = 1;
            generalSettings.ReBLUR = 1;
            generalSettings.ReLAX = 1;

            // features
            featureSettings = GeneralFeatures{};
            featureSettings.AO = SSAO_REQUIRED;
            featureSettings.AO_iteration = 4;
            featureSettings.AOradius = 0.6f;
            featureSettings.AO_intens = 1.0f;
            featureSettings.shadowThickness = 1.0f;
            featureSettings.RT = 1;
            featureSettings.PT = 0;
            featureSettings.currentMode = DEFAULT_MODE;
            featureSettings.randomValues = 1;
            featureSettings.volumentricFog = 0;
            featureSettings.IndirectShare = 0.5f;
            featureSettings.maxDepth = 50.0f;
            featureSettings.lightShadowFade = 0.5f;
            featureSettings.skyboxSampleCount = 2u;
            featureSettings.sunShadowFade = 0.0f;
            featureSettings.NRC = false;
            featureSettings.ReSTIRSSS = false;
            featureSettings.sssScale = 1.0f;
            featureSettings.roughnessScale = 1.0f;
            featureSettings.NKPD = false;
            featureSettings.NKPDTrain = false;
            // one of the three . the build of a training starts with the net which is trained
            featureSettings.SWAMP = MOX_SWAMP_TRAINING_REQUIRED;
            featureSettings.JDU = MOX_JDU_TRAINING_REQUIRED;
            featureSettings.MUD = !MOX_SWAMP_TRAINING_REQUIRED && !MOX_JDU_TRAINING_REQUIRED;
            featureSettings.bloomRequired = 1u;
            featureSettings.RSP = true;
            featureSettings.RSPPT = false;
            featureSettings.CSM = false;
            featureSettings.RSV = false;
            featureSettings.useLichen = true;
            featureSettings.viewLichen = false;
            featureSettings.resetLichen = false;
            featureSettings.MOSS = 0;
            featureSettings.MOSSPT = 0;
            featureSettings.MOSSRSP = 0;
            featureSettings.viewMOSS = 0;

            featureSettings.lowCount = 0.65f;
            featureSettings.highCount = 0.90f;
            featureSettings.maxEV = 6.0f;
            featureSettings.minEV = -6.0f;

            featureSettings.Tesselation = false;

            bloomData = BloomInfo{};
            bloomData.threhold = 1.0f;
            bloomData.intensity = 0.3f;
            bloomData.range = 0.7f;

            fogSettings = FogVolume{};
            fogSettings.center = glm::vec3(0.0f);
            fogSettings.halfExtent = glm::vec3(1000.0f);
            fogSettings.albedo = glm::vec3(1.0f);
            fogSettings.density = 0.012f;
            fogSettings.feather = 0.0f;
            fogSettings.g = 0.45f;
            fogSettings.heightFallOff = 0.12f;
            fogSettings.fogBaseHeight = -2.0f;
            fogSettings.gridSize = static_cast<float>(Source::VolSource::layerCount);
            fogSettings.color = fogTint * fogGlow;

            // the dust ( off by default , the DUST button )
            featureSettings.dustMode = 0u;
            fogSettings.dustDensity = 0.006f;
            fogSettings.dustIntensity = 1.0f;
            fogSettings.dustScale = 0.3f;
            fogSettings.dustSpeed = 0.15f;
            fogSettings.dustTime = 0.0f;
            fogSettings.dustG = 0.6f;

            {
                const float elevation = glm::radians(40.0f);
                const float azimuth = glm::radians(215.0f);
                const glm::vec3 toSun(std::cos(elevation) * std::cos(azimuth) , std::sin(elevation) , std::cos(elevation) * std::sin(azimuth));

                sunSettings = SunSource{};
                sunSettings.sourceRadius = 0.1f;
                sunSettings.direction = -toSun;
                sunSettings.intensity = 4.0f;
                sunSettings.diffuse = glm::vec3(1.0f , 0.95f , 0.85f) * sunSettings.intensity;

                const float horizontal = std::sqrt(toSun.x * toSun.x + toSun.z * toSun.z);
                skySettings = SkyViewData{};
                skySettings.cameraHeight = 5.0f;
                skySettings.sunCosZenith = toSun.y;
                skySettings.sunCosAzimuth = toSun.x / horizontal;
                skySettings.sunSinAzimuth = toSun.z / horizontal;
            }

            requiredMode = RayTracingRequired;
        }

        void drawImGui(GeneralInfo &general , GeneralFeatures &features , FogVolume& fogData , SkyViewData &skyData , SunSource &sunData) noexcept {
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
        namespace gui = ImGui;
            
            gui::NewFrame();
            gui::Begin("generalSettings");
            gui::Text("FPS :  %.1f , ms : %.3f " , general.dt > 1e-6f ? 1.0f / general.dt : 0.0f , general.dt * 1000.0f);
            gui::Text("Player Position : X > %.1f  : Y > %.1f : Z >  %.1f" , context->user->position.x, context->user->position.y ,context->user->position.z);

            gui::Separator();

            if(gui::CollapsingHeader("General data")){
                drawSettingsForGeneralData(general);
            }

            gui::Separator();

            if(gui::CollapsingHeader("Fog settings")){
                drawSettingsForFog(fogData);
            }

            gui::Separator();

            if(gui::CollapsingHeader("Sun settings")){
                drawSettingsForSun(sunData,  skyData);
            }
            gui::Separator();

            if(gui::CollapsingHeader("Features")){
                drawSettingsForFeatures(features);
            }

            gui::Separator();

            if(gui::CollapsingHeader("Bloom")){
                drawSettingsForBloom(features , bloomData);
            }

            gui::Separator();

            applyNKPDRules(general , features);

            gui::End();
            gui::Render();
        }

        void applyNKPDRules(GeneralInfo &general , GeneralFeatures &features) noexcept{
            static uint32_t prevReBLUR = 1u;
            static uint32_t prevNKPD = 0u;

            if(features.NKPD && !prevNKPD)
            {
                general.ReBLUR = 0u;
                features.NKPDTrain = 0u;
            }
            else if(general.ReBLUR && !prevReBLUR)
            {
                features.NKPD = 0u;
                features.NKPDTrain = 0u;
            }

            // what always has to be true
            if(features.NKPD)
            {
                general.ReBLUR = 0u;
                features.NKPDTrain = 0u;
            }
            // the training needs ReBLUR ( its result is the ground truth , its temporal pass is the input of the net ) : without it the training is off , the net itself is off during the training
            if(!general.ReBLUR) features.NKPDTrain = 0u;
            if(features.NKPDTrain) features.NKPD = 0u;

            prevReBLUR = general.ReBLUR;
            prevNKPD = features.NKPD;

            // SWAMP replaces MUD too
            if(features.SWAMP) features.MUD = 0u;
            if(features.SWAMP || features.MUD) features.JDU = 0u;

            // MUD and SWAMP replace NKPD , ReBLUR and JDU : only ReLAX stays
            if(features.MUD || features.SWAMP)
            {
                features.NKPD = 0u;
                features.NKPDTrain = 0u;
                features.ReBLUR = 0u;
                general.ReBLUR = 0u;
            }

            // the training of SWAMP : ReBLUR is the teacher
            if(MOX_SWAMP_TRAINING_REQUIRED && features.SWAMP)
            {
                features.ReBLUR = 1u;
                general.ReBLUR = 1u;
            }

#if MOX_INDIRECT_POOL_REQUIRED
            features.NKPD = 1;
            features.ReBLUR = 0;
            general.ReBLUR = 0;
            features.NKPDTrain = 0;
#endif
        }

        void drawSettingsForGeneralData(GeneralInfo &info) noexcept{
            namespace gui = ImGui;

            gui::Text("this settings are the basic, there is no really a big diff here");
            gui::Text("A general exposure , nothing really new");
            gui::SliderFloat("Exposure correction" , &info.exposure , 0.0f, 10.0f);
            gui::Text("Vignette : the corners of the frame are darker ( 0 : off )");
            gui::SliderFloat("Vignette strength" , &info.vignetteStrength , 0.0f , 1.0f , "%.2f");
            {
                gui::Text("Tone mapping : how the HDR light is compressed to the screen");
                const char *toneMappers[] = {"ACES" , "AgX" , "Khronos PBR Neutral"};
                int toneMapper = static_cast<int>(info.toneMapper);
                if(gui::Combo("Tone mapper" , &toneMapper , toneMappers , 3)){
                    info.toneMapper = static_cast<uint32_t>(toneMapper);
                }
            }
            gui::Separator();
            bool normalMapOpenGL = info.normalMapOpenGL != 0u;
            if(gui::Checkbox("Normal maps are OpenGL style" , &normalMapOpenGL)){
                info.normalMapOpenGL = normalMapOpenGL ? 1u : 0u;
            }

            bool blur = info.ReBLUR;
            bool lax = info.ReLAX;
            if(gui::Checkbox("Use ReBLUR" , &blur)){
                info.ReBLUR = blur ? 1u : 0u;
            }

            if(gui::Checkbox("Use ReLAX" , &lax)){
                info.ReLAX = lax ? 1u : 0u;
            }
        }

        void drawSettingsForBloom(GeneralFeatures &features , BloomInfo &info) noexcept{
            namespace gui = ImGui;

            bool enabled = features.bloomRequired != 0u;
            if(gui::Checkbox("Use Bloom" , &enabled)){
                features.bloomRequired = enabled ? 1u : 0u;
            }

            if(!enabled) return;

            gui::Separator();
            gui::Text("threshold : the brightness ( HDR , before the exposure ) , only what is brighter glows");
            gui::SliderFloat("Threshold" , &info.threhold , 0.0f , 10.0f , "%.2f" , ImGuiSliderFlags_Logarithmic);

            gui::Separator();
            gui::Text("intensity : how strong the glow is added to the picture");
            gui::SliderFloat("bloom Intensity" , &info.intensity , 0.0f , 2.0f , "%.3f");

            gui::Separator();
            gui::Text("range : how much of the wide levels is kept ( 0 : a tight glow , 1 : a wide one )");
            gui::SliderFloat("Range" , &info.range , 0.0f , 1.0f , "%.2f");
        }

        void drawSettingsForFog(FogVolume &info) noexcept{
            namespace gui = ImGui;

            gui::Text("this settings are for fog");
            
            gui::Text("Density : i think this doesnt require explanation");
            // a real fog is thin : 0.001 is a haze , 0.05 is a thick fog . the slider is logarithmic ( the step grows with the value ) and the range is small ,
            // so the small values are not squeezed into the first pixels of the slider . Ctrl + click types the number
            gui::SliderFloat("Density" , &info.density , 0.0f, 0.2f , "%.4f" , ImGuiSliderFlags_Logarithmic);

            gui::Separator();
            gui::Text("FallOff : how fast fog disapears per metr");
            gui::SliderFloat("HeightFallOff" , &info.heightFallOff , 0.0f, 1.0f , "%.3f" , ImGuiSliderFlags_Logarithmic);

            gui::Separator();
            gui::Text("baseHeight : at which point the fog is the most dens");
            // a drag : 0.05 m per pixel of the mouse , slow and precise
            gui::DragFloat("baseHeight" , &info.fogBaseHeight , 0.05f , -40.0f , 40.0f , "%.2f m");

            {
                gui::Separator();
                gui::Text("albedo : how does the light behaves in fog");
                // the colour is edited in place : the three floats of the vector
                gui::ColorEdit3("Albedo " , &info.albedo.x);
            }
            
            {
                // the glow of the fog is the product of the colour and the intensity : both are kept ( fogTint , fogGlow ) , so the colour is not lost when the glow is 0
                gui::Separator();
                gui::Text("fog Color : color of fog");
                bool changed = gui::ColorEdit3("Fog Color " , &fogTint.x);

                gui::Separator();
                gui::Text("fog Glow : same here , no explanation");
                changed |= gui::SliderFloat("Fog Glow" , &fogGlow , 0.0f , 2.0f , "%.3f" , ImGuiSliderFlags_Logarithmic);

                if(changed) info.color = fogTint * fogGlow;
            }

            gui::Separator();
            gui::Text("G : a twhich direction does the light go");
            gui::SliderFloat("G" , &info.g , -0.95f , 0.95f , "%.2f");

            // the dust ( the DUST button of the features ) : only the light of the sun and the lamps in the air , no fog
            gui::Separator();
            gui::Text("Dust ( god rays ) : the light of the sun and the lamps in the air , no fog");
            gui::SliderFloat("Dust density" , &info.dustDensity , 0.0f , 0.05f , "%.4f" , ImGuiSliderFlags_Logarithmic);
            gui::SliderFloat("Dust intensity" , &info.dustIntensity , 0.0f , 10.0f , "%.2f");
            gui::SliderFloat("Dust noise scale" , &info.dustScale , 0.02f , 2.0f , "%.2f" , ImGuiSliderFlags_Logarithmic);
            gui::SliderFloat("Dust wind speed" , &info.dustSpeed , 0.0f , 2.0f , "%.2f");
            gui::SliderFloat("Dust G" , &info.dustG , -0.95f , 0.95f , "%.2f");
        }
    
        void drawSettingsForSun(SunSource &sun , SkyViewData& sky) noexcept{

            float zenith = glm::degrees(std::acos(std::clamp(sky.sunCosZenith , -1.0f , 1.0f)));   // 0 .. 180 : 0 - overhead , 90 - horizon , more - under it
            float azimuth = glm::degrees(std::atan2(sky.sunSinAzimuth , sky.sunCosAzimuth));       // -180 .. 180
            static float powIntensity = 1.0f;
            if(azimuth < 0.0f) azimuth += 360.0f;                                                   // 0 .. 360 , 0 is +X

            static glm::vec3 diffuse = {1.0f , 1.0f , 1.0f};
            static float intensity = glm::sin(zenith);
            float color[3] = {diffuse.x , diffuse.y, diffuse.z};
            if(intensity > 1e-6f){
                color[0] = diffuse.x;
                color[1] = diffuse.y;
                color[2] = diffuse.z;
            }
            bool changed = false;
            namespace gui = ImGui;

            gui::Text("Zenith : the vertical orientation of the sun");
            changed |= gui::SliderFloat("Zenith" , &zenith , 0.0f , 97.5f , "%.1f deg");
            gui::Separator();

            gui::Text("Azimuth : the horizontal orientation of the sun");
            changed |= gui::SliderFloat("Azimuth" , &azimuth , 0.0f , 360.0f , "%.1f deg");
            gui::Separator();

            gui::Text("Sun color : the color of the sun");
            changed |= gui::ColorEdit3("Sun color" , color);
            gui::Separator();
            diffuse = {color[0] , color[1] , color[2]};
            // the size of the sun for the shadow : the half angle of the cone , radians ( the real sun is 0.00465 ) . the bigger , the softer the penumbra
            changed |= gui::SliderFloat("Sun source radius" , &sun.sourceRadius , 0.0f , 0.1f , "%.4f");
            gui::Separator();
            changed |= gui::SliderFloat("Intensity" , &powIntensity , 0.0f, 10.0f);
            if(changed){
                const float theta = glm::radians(zenith);
                const float phi = glm::radians(azimuth);

                const glm::vec3 toSun(std::sin(theta) * std::cos(phi) , std::cos(theta) , std::sin(theta) * std::sin(phi));
                intensity = glm::cos(glm::radians(glm::clamp(zenith , 0.0f  ,90.0f))) * powIntensity;
                sun.direction = -toSun;                 // the light travels away from the sun
                sun.intensity = intensity;
                sun.diffuse = glm::vec3(color[0] , color[1] , color[2]) * sun.intensity;

                sky.sunCosZenith = std::cos(theta);     // the same as toSun.y
                sky.sunCosAzimuth = std::cos(phi);
                sky.sunSinAzimuth = std::sin(phi);
            }

            sky.cameraHeight = std::max(context->user->position.y + 2.0f , 0.5f);
        }

        void drawSettingsForFeatures(GeneralFeatures &info) noexcept{
            namespace gui = ImGui;
            {
                gui::SliderFloat("min EV" , &info.minEV , -10.0f , 0.0f);
                gui::Separator();
                
                gui::Spacing();
                gui::SliderFloat("max EV" , &info.maxEV , 0.0f , 10.0f);
                gui::Spacing();
                gui::Separator();
            }

            {
                gui::SliderFloat("low Count" , &info.lowCount , 0.0f , 1.0f);
                gui::Separator();
                
                gui::Spacing();
                gui::SliderFloat("high Count" , &info.highCount , 0.0f , 1.0f);
                gui::Spacing();
                gui::Separator();
            }   

            if(gui::Button(info.Tesselation ? "Tesselation ON" : "Tesselation OFF")){
                info.Tesselation = !info.Tesselation;
            }
            gui::Spacing();
            gui::Separator();

            // AO
            gui::BeginDisabled(false);
            {
                // type
                if(gui::Button("SSAO")){
                    info.AO = SSAO_REQUIRED;
                }
                gui::SameLine();
                if(gui::Button("HBAO")){
                    info.AO = HBAO_REQUIRED;
                }
                gui::SameLine();
                if(gui::Button("NO AO")){
                    info.AO = AO_NOT_REQUIRED;
                }
                gui::BeginDisabled(info.AO == AO_NOT_REQUIRED);
                if(gui::CollapsingHeader("ao parameters"))
                {
                    gui::Separator();
                    ImGui::Spacing();
                    // intes
                    gui::SliderFloat("AO intesivity" , &info.AO_intens , 0.0f , 5.0f);
                    gui::Separator();
                    ImGui::Spacing();

                    // rate
                    gui::Separator();
                    gui::SliderInt("AO SampleCount" , std::bit_cast<int*>(&info.AO_iteration), 0 , 64);
                    gui::Separator();
                    ImGui::Spacing();

                    gui::Separator();
                    gui::SliderFloat("AO Radius" , &info.AOradius, 0 , 20.0f);
                    gui::Separator();
                }
                gui::EndDisabled();
            }

            gui::EndDisabled();
            gui::Separator();

            // shadows
            if(ImGui::CollapsingHeader("shader Parameters"))
            {
                {

                    gui::SliderFloat("shadow thickness" , &info.shadowThickness , 0.0f , 5.0f);
                    gui::Separator();
                    ImGui::Spacing();


                    gui::SliderFloat("light shadow fade" , &info.lightShadowFade , 0.0f , 2.0f);
                    gui::Separator();
                    gui::SliderFloat("sun shadow fade" , &info.sunShadowFade , 0.0f , 200.0f);
                    gui::Separator();
                }
            }
            gui::Separator();

            // RT PT rast

            {
                gui::SameLine();
                
                if(gui::Button("RAY TRACING")){
                    info.RT = 1;
                    info.PT = 0;
                    requiredMode = RayTracingRequired;
                }
                gui::SameLine();

                if(gui::Button("PATH TRACING")){
                    info.RT = 0;
                    info.PT = 1;
                    requiredMode = PathTracingRequired;
                }

                if(gui::Button("RASTERIZATION"))
                {
                    info.RT = 0;
                    info.PT = 0;
                    info.CSM = 1u;
                    requiredMode = RasterizationRequired;
                }
            }
            gui::Separator();
            ImGui::Spacing();

            // SSR / SSGI
            {
                if(gui::Button(info.ReSTIRSSS ? "ReSTIRSSS ON" : "ReSTIRSSS OFF"))
                {
                    info.ReSTIRSSS = !info.ReSTIRSSS;
                }
                gui::SliderFloat("roughness scale" , &info.roughnessScale , 0.0f , 3.0f);
                gui::SliderFloat("SSS scale" , &info.sssScale , 0.1f , 100.0f , "%.2f" , ImGuiSliderFlags_Logarithmic);
            }

            {
                {
                    if(gui::Button(info.NRC ? "NRC ON" : "NRC OFF"))
                    {
                        info.NRC = !info.NRC;
                    }
                }
                gui::Separator();
                gui::Spacing();
            }

            {
                // the denoiser of the frame : one of the three , a second press turns it off
                const auto denoiser = [&](const char* name , auto& value)
                {
                    bool enabled = value != 0u;
                    if(!gui::Checkbox(name , &enabled)) return;

                    info.JDU = 0u;
                    info.MUD = 0u;
                    info.SWAMP = 0u;
                    value = enabled ? 1u : 0u;
                };

                denoiser("JDU ( indirect )" , info.JDU);
                denoiser("MUD ( NKPD , ReBLUR off )" , info.MUD);
                denoiser("SWAMP ( NKPD , ReBLUR off )" , info.SWAMP);
                gui::Separator();
                gui::Spacing();
            }

            {
                // the training is on : NKPD can not be turned on
                gui::BeginDisabled(info.NKPDTrain != 0u || info.MUD != 0u || info.SWAMP != 0u);
                if(gui::Button(info.NKPD ? "NKPD USE ON" : "NKPD USE OFF"))
                {
                    info.NKPD = !info.NKPD;
                }
                gui::EndDisabled();

                // NKPD is on or ReBLUR is off : there is no ground truth to learn from
                gui::BeginDisabled(info.NKPD != 0u || info.ReBLUR == 0u || info.MUD != 0u || info.SWAMP != 0u);
                if(gui::Button(info.NKPDTrain ? "NKPD TRAIN ON" : "NKPD TRAIN OFF"))
                {
                    info.NKPDTrain = !info.NKPDTrain;
                }
                gui::EndDisabled();
                gui::Separator();
                gui::Spacing();
            }

            gui::Separator();

            if(gui::Button(Passes::mRTPass::enabled ? "G buffer : mRT ( ray tracing )" : "G buffer : raster ( mesh shaders )")){
                Passes::mRTPass::enabled = !Passes::mRTPass::enabled;
            }

            gui::Separator();
            {
                // the rasterization has no ray traced shadows : the cascades are the only source of the sun shadow and of the sky visibility , so they are always on there
                const bool csmRequired = (requiredMode == RasterizationRequired);
                if(csmRequired) info.CSM = 1u;

                gui::BeginDisabled(csmRequired);
                if(gui::Button(info.CSM ? "CSM ON" : "CSM OFF"))
                {
                    info.CSM = !info.CSM;
                }
                gui::EndDisabled();
                if(csmRequired)
                {
                    gui::SameLine();
                    gui::Text("required by the rasterization");
                }
            }

            gui::Separator();
            {
                if(gui::Button(info.RSP ? "RSP ON" : "RSP OFF"))
                {
                    info.RSP = !info.RSP;
                    info.RSPPT = info.PT ? true : info.RSPPT;
                    info.NRCFull = false;
                    if(info.RSP) info.MOSS = info.MOSSPT = false;
                    else info.MOSSRSP = false;
                }
            }

            gui::Separator();
            if(info.RSP)
            {
                if(gui::Button(info.RSPPT ? "RSPPT ON" : "RSPPT OFF"))
                {
                    info.RSPPT = !info.RSPPT;
                }

                // MOSS as the cache of RSP
                if(gui::Button(info.MOSSRSP ? "MOSS RSP ON" : "MOSS RSP OFF"))
                {
                    info.MOSSRSP = !info.MOSSRSP;
                    if(info.MOSSRSP) info.useLichen = false;   // one cache at a time
                }
            }

            gui::Separator();
            {
                if(gui::Button(info.MOSS ? "MOSS ON" : "MOSS OFF"))
                {
                    info.MOSS = !info.MOSS;
                    info.MOSSPT = info.MOSS && info.PT ? true : false;
                    info.NRCFull = false;
                    if(info.MOSS) info.RSP = false;   // RSP has the priority in the indirect pass
                    if(info.MOSS) info.MOSSRSP = false;
                }
            }

            gui::Separator();
            if(info.MOSS)
            {
                if(gui::Button(info.MOSSPT ? "MOSS PT ON" : "MOSS PT OFF"))
                {
                    info.MOSSPT = !info.MOSSPT;
                }
            }

            gui::Separator();

            if(!info.PT)
            {

                gui::Separator();

                if(gui::CollapsingHeader("GI"))
                {

                    gui::BeginDisabled(!info.RT);
                    {
                        if(gui::Button(info.NRCFull ? "NRCFull ON" : "NRCFull OFF"))
                        {
                            info.NRCFull = !info.NRCFull;
                            info.NRC = false;
                        }
                    }
                    gui::EndDisabled();
                }
            }
            gui::Separator();




            // fog render
            if(gui::Button("VOLUMENTRIC RENDER")){
                info.volumentricFog = !info.volumentricFog;
                info.RSV = false;
            }
            gui::Spacing();
            // the dust : god rays without the fog ( the light of the sun and the lamps in the air , added to the picture ) . it works without VOLUMENTRIC RENDER and replaces the fog while it is on
            if(gui::Button(info.dustMode ? "DUST ( GOD RAYS ) ON" : "DUST ( GOD RAYS ) OFF")){
                info.dustMode = !info.dustMode;
                info.RSV = false;
            }

            gui::Spacing();
            if(gui::Button(info.RSV ? "RSV ON" : "RSV OFF"))
            {
                info.dustMode = false;
                info.volumentricFog = false;
                info.RSV = !info.RSV;
            }

            gui::Separator();
            // Lichen : the probe cache ( works with RSP )
            if(gui::Button(info.useLichen ? "LICHEN ON" : "LICHEN OFF"))
            {
                info.useLichen = !info.useLichen;
            }
            gui::Spacing();
            if(gui::Button(info.viewLichen ? "LICHEN VIEW ON" : "LICHEN VIEW OFF"))
            {
                info.viewLichen = !info.viewLichen;
            }
            gui::Spacing();
            if(gui::Button("LICHEN RESET"))
            {
                info.resetLichen = 1u;
            }
            gui::Spacing();
            const char* mossViewNames[] = {"MOSS VIEW OFF" , "MOSS VIEW PROBES" , "MOSS VIEW RADIANCE" , "MOSS VIEW HISTORY" , "MOSS VIEW VALID" , "MOSS VIEW SOURCE"};
            if(gui::Button(mossViewNames[info.viewMOSS % 6u]))
            {
                info.viewMOSS = (info.viewMOSS + 1u) % 6u;
            }
        }


        void translateRecords(Image::FrameTarget* depth , Image::FrameTarget* motion , Image::FrameTarget* HUD , Image::FrameTarget* UI) noexcept
        {
            auto& stream = context->stream;
            if(!stream || !stream->pSetTagForFrame || !stream->currentFrame) return;

            sl::Resource depthRes = depth->translateToResource();
            sl::Resource motionRes = motion->translateToResource();
            sl::Resource hudRes = HUD->translateToResource();
            sl::Resource uiRes = UI->translateToResource();

            const sl::ResourceTag tags[4] = {
                sl::ResourceTag(&depthRes , sl::kBufferTypeDepth , sl::ResourceLifecycle::eValidUntilPresent),
                sl::ResourceTag(&motionRes , sl::kBufferTypeMotionVectors , sl::ResourceLifecycle::eValidUntilPresent),
                sl::ResourceTag(&hudRes , sl::kBufferTypeHUDLessColor , sl::ResourceLifecycle::eValidUntilPresent),
                sl::ResourceTag(&uiRes , sl::kBufferTypeUIColorAndAlpha , sl::ResourceLifecycle::eValidUntilPresent)
            };

            const sl::Result result = stream->pSetTagForFrame(*stream->currentFrame , sl::ViewportHandle(0) , tags , 4 , nullptr);
            if(result != sl::Result::eOk) std::cout << "slSetTagForFrame failed , result = " << static_cast<int>(result) << "\n";
        }

        std::string lastFrameError{};

        void logFrameError(const ErrorDataOutput<void>& result) noexcept
        {
            if(result.has_value()) return;
            if(result.error().second == lastFrameError) return;
            lastFrameError = result.error().second;
            engineLogger(result);
        }

#if MOX_GPU_TIMERS_REQUIRED
        // the time of the passes on the GPU ( GpuTimers.hpp ) : it is made at the first frame ( the context is ready ) , the graph only keeps the pointer
        std::unique_ptr<GpuTimers> gpuTimers{};
#endif

        void recordCmd(VkCommandBuffer& cmd , const uint32_t index) noexcept{
            {
                VkCommandBufferBeginInfo info{};
                info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                info.pInheritanceInfo = nullptr;
                info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                info.pNext = nullptr;

                const VkResult result = vkBeginCommandBuffer(cmd , &info);
                if(result != VK_SUCCESS)
                {
                    logFrameError(std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("failed to begin the command buffer of the frame , error ID -> {}" , static_cast<int32_t>(result))}));
                }
            }
            update(cmd);

#if MOX_GPU_TIMERS_REQUIRED
            if(!gpuTimers)
            {
                GpuTimers::CreateInfo timersInfo{};
                timersInfo.device = context->logicalDevice->device;
                timersInfo.physicalDevice = context->physicalDevice->device;
                timersInfo.slots = static_cast<uint32_t>(context->sc->frames_in_flight);
                gpuTimers = std::make_unique<GpuTimers>(timersInfo);
                graph.setTimers(gpuTimers.get());
                gpuTimers->setExtra([]() -> std::string
                {
                    const auto stats = Source::VertexHeap::getVisibleStats();
                    const double share = stats.capacity ? 100.0 * static_cast<double>(stats.meshlets) / static_cast<double>(stats.capacity) : 0.0;
                    std::string text = std::format("visible meshlets {} of {} ( {:.1f}% ) , instances {} of {}" , stats.meshlets , stats.capacity , share , stats.instances , stats.layouts);
                    if(stats.overflow > 0) text += std::format(" , OVERFLOW of the slots {}" , stats.overflow);
                    return text;
                });
            }
            gpuTimers->beginFrame(cmd , index);
#endif

            sources.images->cleanImages(cmd);
            if(sources.jdu) sources.jdu->cleanImages(cmd);   // the pool and the history of JDU : the first frame only
            if(sources.mud) sources.mud->cleanImages(cmd);   // the history of the diffuse of MUD : the first frame only
            if(sources.swamp) sources.swamp->cleanImages(cmd);   // the histories of SWAMP : the first frame only

            if(requiredMode == RasterizationRequired){
                const auto result = graph.executePath(cmd , RasterizationPath);
                if(!result.has_value()){
                    logFrameError(result);
                    vkEndCommandBuffer(cmd);
                    return;
                }
            }else if(requiredMode == RayTracingRequired){
                const auto result = graph.executePath(cmd , RayTracingPath);
                if(!result.has_value()){
                    logFrameError(result);
                    vkEndCommandBuffer(cmd);
                    return;
                }
            }else if(requiredMode == PathTracingRequired){
                const auto result = graph.executePath(cmd , PathTracingPath);
                if(!result.has_value()){
                    logFrameError(result);
                    vkEndCommandBuffer(cmd);
                    return;
                }
            }

            VkImageMemoryBarrier2 swapchainBarrier{};
            swapchainBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            swapchainBarrier.pNext = nullptr;
            swapchainBarrier.image = context->images[index];
            swapchainBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            swapchainBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            swapchainBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT , 0 , 1 , 0 , 1};

            // the final image is read by the copy , the swapchain image is written by it
            {
                std::array<VkImageMemoryBarrier2, 2> barriers;
                // guiImage : the colour with the UI over it . finalImage stays without the UI ( the HUDless of Streamline )
                barriers[0] = sources.images->guiImage->translate(VK_ACCESS_2_TRANSFER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);

                barriers[1] = swapchainBarrier;
                barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                barriers[1].srcAccessMask = 0;
                barriers[1].srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                barriers[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                barriers[1].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

                VkDependencyInfo info{};
                info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                info.bufferMemoryBarrierCount = 0;
                info.imageMemoryBarrierCount = 2;
                info.pMemoryBarriers = nullptr;
                info.pBufferMemoryBarriers = nullptr;
                info.pImageMemoryBarriers = barriers.data();
                info.memoryBarrierCount = 0;
                info.pNext = nullptr;
                info.dependencyFlags = 0;

                vkCmdPipelineBarrier2(cmd , &info);
            }

            {
                VkImageCopy region{};
                region.extent = {context->sc->extent.width , context->sc->extent.height , 1};
                region.dstOffset = {0 , 0};
                region.srcOffset = {0 , 0};
                region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                region.srcSubresource.baseArrayLayer = 0;
                region.srcSubresource.layerCount = 1;
                region.srcSubresource.mipLevel = 0;
                region.dstSubresource = region.srcSubresource;

                vkCmdCopyImage(cmd , sources.images->guiImage->Image() , VK_IMAGE_LAYOUT_GENERAL, context->images[index] , VK_IMAGE_LAYOUT_GENERAL , 1 , &region);
            }

            // the swapchain image is presented , and only PRESENT_SRC is a layout that can be presented
            {
                VkImageMemoryBarrier2 barrier = swapchainBarrier;
                barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
                barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                barrier.dstAccessMask = 0;
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

                VkDependencyInfo info{};
                info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                info.bufferMemoryBarrierCount = 0;
                info.imageMemoryBarrierCount = 1;
                info.pMemoryBarriers = nullptr;
                info.pBufferMemoryBarriers = nullptr;
                info.pImageMemoryBarriers = &barrier;
                info.memoryBarrierCount = 0;
                info.pNext = nullptr;
                info.dependencyFlags = 0;

                vkCmdPipelineBarrier2(cmd , &info);
            }

#if MOX_GPU_TIMERS_REQUIRED
            gpuTimers->endFrame(cmd);
#endif

            const auto result = vkEndCommandBuffer(cmd);
        }

        pMoxContext2 context{};

        utils::pEntityForge eForge{};
        utils::pSkyManager skyManager{};

        Passes::pmIndirectPass mindirect{};
        Passes::pmDeferredPass deferred{};
        pComputeNode csmMatrix{};
        pComputeNode rastIndirect{};
        pComputeNode lightPass{};
        Passes::pmCSMPass csmPass{};
        Passes::pForwardPlus forward{};
        pComputeNode ao{};
        Passes::pBF bf{};

        Passes::pReBLURNode reblurt;
        Passes::pReBLURNode reblurs;
        Passes::pReBLURNode reblurt_indirect;
        Passes::pReBLURNode reblurs_indirect;

        pComputeNode relaxt;
        pComputeNode relaxs;
        pComputeNode hdr{};
        pComputeNode hdrae{};
        Passes::pDLSSPass dlssPass{};
        pComputeNode evUpdate{};

        Passes::pPostProcess pProcess{};
        Passes::pVolumentric volumentric{};
        pComputeNode rsv{};
        Passes::pmRTPass mrt{};

        Passes::pRayTracing rt{};
        Passes::pPathTracingIndirect ptI{};
        Passes::pPathTracing pt{};
        Passes::pRayTracingIndirect rtI{};

        Passes::pNRCTrain nrct{};
        Passes::pNRCTrain nrctRSP{};
        Passes::pNRCBack nrcb{};
        Passes::pNRCApply nrcApply{};

        Passes::pNKPDTrain nkpdt{};
        Passes::pNKPDBack<0> nkpdb{};
        Passes::pNKPDBack<1> nkpdbi{};
        Passes::pNKPDInferenceNode nkpdi{};
        Passes::pNKPDInferenceNode nkpdd{};
        Passes::pNKPDApply nkpdApply{};

        Passes::pJDUTrain jdut{};
        Passes::pJDUBack jdub{};
        Passes::pJDUApply jdua{};
        pComputeNode jdup{};
        pComputeNode jdur{};

        pComputeNode rspUpdate{};
        pComputeNode rspTrace{};
        pComputeNode lichenRecycle{};
        pComputeNode lichenSpawn{};
        pComputeNode lichenView{};

        pComputeNode mudTrain{};
        pComputeNode mudCopyRaw{};
        pComputeNode swampCopyRaw{};
        pComputeNode swampTrain{};
        Passes::pSWAMPBackstep swampBack{};
        pComputeNode mudApply{};

        pComputeNode SWAMP1layer{};
        Passes::pSWAMPPass swampHidden{};
        Passes::pSWAMPOutputPass swampOutput{};

        Passes::pMUDPass mudp{};
        Passes::pMUDbackstep mudb{};

        Passes::pGUIPass guiPass{};
        #if MOX_MOSS_CONDITIONAL_ALLOCATION
        Passes::pMOSSAllocation mossAllocation{};
        #else
        pComputeNode mossAllocation{};
        #endif
        pComputeNode mossRequest{};
        pComputeNode mossReset{};
        pComputeNode mossTranslaterIndirect{};
        pComputeNode mossUpdateProbes{};
        pComputeNode mossSetupProbes{};
        pComputeNode mossSpatial{};
        pComputeNode mossWriteRadiance{};
        pComputeNode mossView{};

        QueueRecordTypeFunction recordFunction{};

    #if MVE_SPONZA_MODEL
        static constexpr uint32_t lightCount = 3;
    #elif MVE_SPONZA_INTEL_MODEL
        static constexpr uint32_t lightCount = 5;
    #else
        static constexpr uint32_t lightCount = 0;
    #endif
        float dt{0.0f};
        GeneralInfo generalSettings{};
        GeneralFeatures featureSettings{};
        FogVolume fogSettings{};
        SkyViewData skySettings{};
        SunSource sunSettings{};
        BloomInfo bloomData{};
        // the warm up of the NKPD training ( see update ) : the countdown ( seconds ) , is the history of ReBLUR still to be given its weight in the first frame of the training
        float nkpdTrainingTimer{MOX_TRAINING_START};
        // the frames of the accumulation of the ground truth : the training is on and the camera stands . 0 when the camera moves or the training is off
        uint32_t trainingFrames{0u};
        glm::vec3 fogTint{0.35f , 0.45f , 0.60f};
        float fogGlow{0.25f};
        uint32_t requiredMode = RasterizationRequired;
        RenderGraph graph{};
    };
}