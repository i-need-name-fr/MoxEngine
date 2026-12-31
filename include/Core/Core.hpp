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
            rspUpdateMOSS = nullptr;
            rspTraceMOSS = nullptr;
            families.clear();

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
                    using Condition = utils::ConditionFunction;
                    using Conditions = std::unordered_map<std::string , Condition>;
                    using Sizes = std::initializer_list<std::pair<const char* , VkExtent3D>>;

                    utils::NodeFamily* family = nullptr;
                    const auto makeFamily = [&](const char* name , Condition condition = {} , Conditions conditions = {} , std::unordered_set<std::string> skip = {}) -> utils::NodeFamily*
                    {
                        utils::NodeFamily::CreateInfo info{ctx , std::format("../include/GeneralPasses/{}.fmox" , name) , std::move(condition) , std::move(conditions) , std::move(skip)};
                        families.push_back(std::make_shared<utils::NodeFamily>(info));
                        return families.back().get();
                    };
                    const auto setSizes = [&](utils::NodeFamily* target , const Sizes sizes) -> ErrorDataOutput<void>
                    {
                        for(const auto& [name , size] : sizes)
                        {
                            const auto result = target->setupDispatch(name , size);
                            MOX_CHECK_RESULT(result)
                        }
                        return {};
                    };

                    const VkExtent3D screen = utils::NodeFamily::ThreadsFor(ctx->getResolutionExtent());
                    const VkExtent3D indirectScreen = utils::NodeFamily::ThreadsFor(Source::indirectExtent(ctx->getResolutionExtent()));
                    const VkExtent3D window = utils::NodeFamily::ThreadsFor(ctx->sc->extent);   // HDRAE and HDR read DLSSImage : the real size of the window
                    const VkExtent3D one{1u , 1u , 1u};

                    {
                        family = makeFamily("CSM" , {} , {{"CSMMatrix" , [](const GeneralFeatures& f) -> bool {return f.CSM;}}});
                        const auto result = setSizes(family , {{"CSMMatrix" , VkExtent3D{MOX_CSM_MAX_CASCADE , 1u , 1u}}});   // one thread = one cascade
                        MOX_CHECK_RESULT(result)
                        csmMatrix = family->getNode("CSMMatrix");
                        csmPass = static_cast<Passes::mCSMPass*>(family->getNode("mCSMPass"));
                    }
                    {
                        family = makeFamily("NRC");
                        nrct = family->getNode("NRCTrain");
                        nrctRSP = family->getNode("NRCTrainRSP");
                        nrcb = family->getNode("NRCBack");
                        nrcApply = family->getNode("NRCApply");   // ONE pass : Adam of both layers , the hash grid , the translate and the annulment
                    }
                    {
                        const Condition rspAlone = [](const GeneralFeatures& f) -> bool {return f.RSP != 0 && !f.MOSSRSP;};
                        const Condition lichen = [](const GeneralFeatures& f) -> bool {return f.RSP != 0 && f.useLichen != 0;};
                        family = makeFamily("LRSP" , {} , {
                            {"RSPUpdate" , rspAlone} , {"RSPTracePass" , rspAlone} , {"LichenRecycle" , lichen} , {"LichenSpawn" , lichen}
                            , {"LichenView" , [](const GeneralFeatures& f) -> bool {return f.viewLichen != 0;}}});
                        // the probes trace over the ATLAS ( every texel of a probe ) , the update goes over the PROBES
                        const ::RSP::RSPGeneralInfo& rspData = sources.rsp->generalData;
                        const auto result = setSizes(family , {
                            {"RSPTracePass" , utils::NodeFamily::ThreadsFor({rspData.atlasWidth , rspData.atlasHeight})} , {"RSPUpdate" , utils::NodeFamily::ThreadsFor({rspData.probesPerX , rspData.probesPerY})}
                            , {"LichenRecycle" , VkExtent3D{MOX_LICHEN_PROBES_PER_ROW * MOX_LICHEN_PROBES_PER_ROW , 1u , 1u}} , {"LichenView" , screen}});
                        MOX_CHECK_RESULT(result)
                        rspUpdate = family->getNode("RSPUpdate");
                        rspTrace = family->getNode("RSPTracePass");
                        lichenRecycle = family->getNode("LichenRecycle");   // frees the far probes and resets the requests ( before RSPUpdate )
                        lichenSpawn = family->getNode("LichenSpawn");       // takes the requests ( after it )
                        lichenView = family->getNode("LichenView");
                    }
                    {
                        const Condition rspWithMOSS = [](const GeneralFeatures& f) -> bool {return f.RSP != 0 && f.MOSSRSP;};
                        const Condition world = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT || f.MOSSRSP;};
                        const Condition own = [](const GeneralFeatures& f) -> bool {return f.MOSS || f.MOSSPT;};
                        const Condition cache = [](const GeneralFeatures& f) -> bool {return f.MOSSRSP;};
                        family = makeFamily("MRSP" , {} , {
                            {"RSPUpdateMOSS" , rspWithMOSS} , {"RSPTraceMOSS" , rspWithMOSS} , {"MOSSReset" , world} , {"MOSSRequest" , world} , {"MOSSSetupProbes" , world} , {"MOSSTranslate" , world}
                            , {"MOSSAllocation" , own} , {"MOSSUpdateProbe" , own} , {"MOSSWriteRadiance" , cache} , {"MOSSSpatial" , cache}
                            , {"MOSSView" , [](const GeneralFeatures& f) -> bool {return f.viewMOSS != 0 && f.viewMOSS != 5u;}}}   // 5 is drawn by the RT indirect pass
                            , {MOX_MOSS_CONDITIONAL_ALLOCATION ? "MOSSAllocation" : "MOSSAllocationConditional"});
                        const ::RSP::RSPGeneralInfo& rspData = sources.rsp->generalData;
                        const VkExtent3D tiles = utils::NodeFamily::ThreadsFor({(ctx->getResolutionExtent().width + MOX_MOSS_PROBE_DIVISOR - 1u) / MOX_MOSS_PROBE_DIVISOR ,
                            (ctx->getResolutionExtent().height + MOX_MOSS_PROBE_DIVISOR - 1u) / MOX_MOSS_PROBE_DIVISOR});   // one thread per tile
                        const auto result = setSizes(family , {
                            {"RSPTraceMOSS" , utils::NodeFamily::ThreadsFor({rspData.atlasWidth , rspData.atlasHeight})} , {"RSPUpdateMOSS" , utils::NodeFamily::ThreadsFor({rspData.probesPerX , rspData.probesPerY})}
                            , {"MOSSReset" , one} , {"MOSSTranslate" , one} , {"MOSSRequest" , tiles} , {"MOSSWriteRadiance" , tiles} , {"MOSSView" , screen}
#if !MOX_MOSS_CONDITIONAL_ALLOCATION
                            , {"MOSSAllocation" , VkExtent3D{sources.moss->getInfo().totalProbeCount , 1u , 1u}}
#endif
                        });
                        MOX_CHECK_RESULT(result)
                        rspUpdateMOSS = family->getNode("RSPUpdateMOSS");
                        rspTraceMOSS = family->getNode("RSPTraceMOSS");
                        mossReset = family->getNode("MOSSReset");
                        mossRequest = family->getNode("MOSSRequest");
                        mossAllocation = family->getNode(MOX_MOSS_CONDITIONAL_ALLOCATION ? "MOSSAllocationConditional" : "MOSSAllocation");
                        mossSetupProbes = family->getNode("MOSSSetupProbes");
                        mossTranslaterIndirect = family->getNode("MOSSTranslate");
                        mossUpdateProbes = family->getNode("MOSSUpdateProbe");
                        mossWriteRadiance = family->getNode("MOSSWriteRadiance");
                        mossSpatial = family->getNode("MOSSSpatial");
                        mossView = family->getNode("MOSSView");
                    }
                    {
                        family = makeFamily("ReBLUR_Direct" , [](const GeneralFeatures& f) -> bool {return f.ReBLUR != 0;});
                        const auto result = setSizes(family , {{"ReBLURT_Diffuse" , screen} , {"ReBLURS_Diffuse" , screen}});
                        MOX_CHECK_RESULT(result)
                        reblurt = family->getNode("ReBLURT_Diffuse");
                        reblurs = family->getNode("ReBLURS_Diffuse");
                    }
                    {
                        family = makeFamily("ReBLUR_Indirect" , [](const GeneralFeatures& f) -> bool {return f.NKPDTrain != 0 || (MOX_SWAMP_TRAINING_REQUIRED && f.SWAMP != 0);});
                        const auto result = setSizes(family , {{"ReBLURT_Indirect" , indirectScreen} , {"ReBLURS_Indirect" , indirectScreen}});
                        MOX_CHECK_RESULT(result)
                        reblurt_indirect = family->getNode("ReBLURT_Indirect");
                        reblurs_indirect = family->getNode("ReBLURS_Indirect");
                    }
                    {
                        family = makeFamily("ReLAX" , [](const GeneralFeatures& f) -> bool {return f.ReLAX != 0;});
                        const auto result = setSizes(family , {{"ReLAXT" , screen} , {"ReLAXS" , screen}});
                        MOX_CHECK_RESULT(result)
                        relaxt = family->getNode("ReLAXT");
                        relaxs = family->getNode("ReLAXS");
                    }
                    {
                        static_assert(Passes::NKPD_PASS_STEPS.size() == 1 , "the inference of NKPD is one node : one dispatch . for several steps it needs a loop with the barriers");
                        family = makeFamily("NKPD" , {} , {
                            {"NKPDInference_Indirect" , [](const GeneralFeatures& f) -> bool {return f.NKPD != 0 && MOX_INDIRECT_POOL_REQUIRED;}}
                            , {"NKPDInference_Diffuse" , [](const GeneralFeatures& f) -> bool {return f.NKPD != 0;}}});
                        const auto result = setSizes(family , {{"NKPDInference_Indirect" , indirectScreen} , {"NKPDInference_Diffuse" , screen}});
                        MOX_CHECK_RESULT(result)
                        nkpdt = family->getNode("NKPDTrain");
                        nkpdb = family->getNode("NKPDBack_Diffuse");
                        nkpdbi = family->getNode("NKPDBack_Indirect");
                        nkpdApply = family->getNode("NKPDApply");
                        nkpdi = family->getNode("NKPDInference_Indirect");
                        nkpdd = family->getNode("NKPDInference_Diffuse");
                    }
                    {
                        // the training of JDU is off while NKPD trains . the training of MUD : the last layer writes nothing , indirectFullImage comes from JDU
                        const Condition pass = [](const GeneralFeatures& f) -> bool {return !f.NKPDTrain && (f.JDU || (MOX_MUD_TRAINING_REQUIRED && f.MUD));};
                        family = makeFamily("JDU" , {} , {{"JDUPass" , pass} , {"JDURecord" , pass}});
#if MOX_INDIRECT_POOL_REQUIRED
                        const VkExtent3D record = utils::NodeFamily::ThreadsFor(Source::JDUExtent(ctx->getResolutionExtent()));
#else
                        const VkExtent3D record = indirectScreen;
#endif
                        const auto result = setSizes(family , {{"JDUPass" , screen} , {"JDURecord" , record}});
                        MOX_CHECK_RESULT(result)
                        jdut = family->getNode("JDUTrain");
                        jdub = family->getNode("JDUBack");
                        jdua = family->getNode("JDUApply");
                        jdup = family->getNode("JDUPass");
                        jdur = family->getNode("JDURecord");
                    }
                    {
                        const Condition training = [](const GeneralFeatures& f) -> bool {return MOX_MUD_TRAINING_REQUIRED && f.MUD != 0;};
                        std::unordered_set<std::string> skip{};
                        if(MOX_MUD_TRAINING_REQUIRED) skip = {"MUDPass" , "MUDApply"};
                        else skip = {"MUDPassTrain" , "MUDbackstep"};
                        family = makeFamily("MUD" , {} , {{"MUDTrain" , training} , {"MUDCopyRaw" , training} , {"MUDApply" , [](const GeneralFeatures& f) -> bool {return f.MUD != 0;}}} , std::move(skip));
                        const auto result = setSizes(family , {{"MUDTrain" , screen} , {"MUDCopyRaw" , screen} , {"MUDApply" , screen}});
                        MOX_CHECK_RESULT(result)
                        mudTrain = family->getNode("MUDTrain");
                        mudCopyRaw = family->getNode("MUDCopyRaw");
                        mudp = family->getNode(MOX_MUD_TRAINING_REQUIRED ? "MUDPassTrain" : "MUDPass");
                        mudb = family->getNode("MUDbackstep");
                        mudApply = family->getNode("MUDApply");   // the result of the net goes to diffuseImage ( the training : the teacher has made it , the net does not write there )
                    }
                    {
                        std::unordered_set<std::string> skip{};
                        if(!MOX_SWAMP_TRAINING_REQUIRED) skip = {"SWAMPCopyRaw" , "SWAMPTrain" , "SWAMPBackstep"};
                        family = makeFamily("SWAMP" , {} , {
                            {"SWAMP1layer" , [](const GeneralFeatures& f) -> bool {return f.SWAMP;}}
#if MOX_SWAMP_TRAINING_REQUIRED
                            , {"SWAMPCopyRaw" , [](const GeneralFeatures& f) -> bool {return f.SWAMP;}} , {"SWAMPTrain" , [](const GeneralFeatures& f) -> bool {return f.SWAMP;}}
#endif
                        } , std::move(skip));
                        const auto result = setSizes(family , {{"SWAMP1layer" , screen} , {"SWAMPCopyRaw" , screen} , {"SWAMPTrain" , one}});
                        MOX_CHECK_RESULT(result)
                        SWAMP1layer = family->getNode("SWAMP1layer");
                        swampCopyRaw = family->getNode("SWAMPCopyRaw");   // the raw signal for the backward pass : before ReBLUR ( the teacher ) cleans it in place
                        swampTrain = family->getNode("SWAMPTrain");       // the counters of Adam : one group , BEFORE the backward pass
                        swampBack = family->getNode("SWAMPBackstep");
                        swampHidden = family->getNode("SWAMPPass");
                        swampOutput = family->getNode("SWAMPOutputPass");
                    }
                    {
                        family = makeFamily("HDRProcess");
                        const auto result = setSizes(family , {{"HDRAE" , window} , {"EVUpdatePass" , one} , {"HDR" , window}});
                        MOX_CHECK_RESULT(result)
                        dlssPass = family->getNode("DLSSPass");
                        static_cast<Passes::DLSSPass*>(dlssPass)->setDepth(&deferred->depthBuffer);
                        hdrae = family->getNode("HDRAE");
                        evUpdate = family->getNode("EVUpdatePass");
                        hdr = family->getNode("HDR");
                        guiPass = family->getNode("GUIPass");
                    }
                }

                // the training of SWAMP : ReBLUR ( the teacher ) runs AFTER the forward of SWAMP and the copy of the raw signal
                const auto orderForSWAMPTraining = [&](std::vector<NodePass*>& order)
                {
                    if(!MOX_SWAMP_TRAINING_REQUIRED) return;

                    NodePass* const teacher[] = {reblurt , reblurs , reblurt_indirect , reblurs_indirect};
                    for(NodePass* pass : teacher) std::erase(order , pass);

                    const auto after = std::find(order.begin() , order.end() , static_cast<NodePass*>(swampCopyRaw));
                    order.insert(after == order.end() ? after : after + 1 , std::begin(teacher) , std::end(teacher));
                };

                {
                    std::vector<NodePass*> order = {
                        mindirect.get() , deferred.get() , csmMatrix , csmPass , mrt.get() , forward.get(), nrct , nrctRSP , nrcb , nrcApply
                        , lichenRecycle ,mossReset , rspUpdate , rspUpdateMOSS , lichenSpawn, rspTrace , rspTraceMOSS, mossRequest , mossAllocation , mossSetupProbes , mossTranslaterIndirect , mossUpdateProbes  , rtI.get() ,rt.get() , ao.get() , bf.get() ,
                        // the indirect one after the indirect spatial pass . the counters first , the Adam of the 3 layers ( and the translate of the weights ) after both backward passes
                        reblurt , reblurs , nkpdt , nkpdb ,
                        reblurt_indirect , reblurs_indirect , nkpdbi ,
                        nkpdApply ,
                        relaxt , relaxs , mudCopyRaw , nkpdd , nkpdi , jdut , jdub , jdua , jdup , jdur,
                        mudp , mudTrain , mudb , mudApply ,
                        // SWAMP : the first layer ( with the variance ) -> the other layers -> temporal and spatial
                        SWAMP1layer , swampHidden , swampOutput , swampCopyRaw , swampTrain , swampBack ,
                        // DLSS ( or the copy ) right after PostProcess : HDRAE and HDR read DLSSImage
                        volumentric.get() , rsv.get() , pProcess.get(), mossWriteRadiance , mossSpatial , lichenView , mossView , dlssPass , hdrae , evUpdate , hdr , guiPass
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
                        mindirect.get() , deferred.get() , csmMatrix , csmPass , forward.get() ,
                        lichenRecycle , rspUpdate , rspUpdateMOSS , lichenSpawn , rspTrace , rspTraceMOSS , rastIndirect.get() , lightPass.get() , ao.get() , bf.get() ,
                        reblurt , reblurs , nkpdt , nkpdb ,
                        reblurt_indirect , reblurs_indirect , nkpdbi ,
                        nkpdApply ,
                        relaxt , relaxs , mudCopyRaw , nkpdd , nkpdi , jdut , jdub , jdua , jdup , jdur,
                        mudp , mudTrain , mudb , mudApply ,
                        // SWAMP : the first layer ( with the variance ) -> the other layers -> temporal and spatial
                        SWAMP1layer , swampHidden , swampOutput , swampCopyRaw , swampTrain , swampBack ,
                        volumentric.get() , pProcess.get() , lichenView , mossView , dlssPass , hdrae , evUpdate , hdr , guiPass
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
                        mindirect.get() , deferred.get() , csmMatrix , csmPass , mrt.get() , forward.get(), nrct , nrctRSP , nrcb , nrcApply , lichenRecycle ,mossReset , rspUpdate , rspUpdateMOSS , lichenSpawn, mossRequest , mossAllocation , mossSetupProbes , mossTranslaterIndirect , mossUpdateProbes , rspTrace , rspTraceMOSS , ptI.get() ,  pt.get() , ao.get() , bf.get() ,
                        reblurt , reblurs , nkpdt , nkpdb ,
                        reblurt_indirect , reblurs_indirect , nkpdbi ,
                        nkpdApply ,
                        relaxt , relaxs , mudCopyRaw , nkpdd , nkpdi , jdut , jdub ,jdua , jdup , jdur,
                        mudp , mudTrain , mudb , mudApply ,
                        // SWAMP : the first layer ( with the variance ) -> the other layers -> temporal and spatial
                        SWAMP1layer , swampHidden , swampOutput , swampCopyRaw , swampTrain , swampBack ,
                        volumentric.get() , rsv.get() , pProcess.get(), mossWriteRadiance , mossSpatial , lichenView , mossView , dlssPass , hdrae , evUpdate , hdr , guiPass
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
        NodePass* csmMatrix{};
        pComputeNode rastIndirect{};
        pComputeNode lightPass{};
        Passes::mCSMPass* csmPass{};
        Passes::pForwardPlus forward{};
        pComputeNode ao{};
        Passes::pBF bf{};

        NodePass* reblurt{};
        NodePass* reblurs{};
        NodePass* reblurt_indirect{};
        NodePass* reblurs_indirect{};

        NodePass* relaxt{};
        NodePass* relaxs{};
        NodePass* hdr{};
        NodePass* hdrae{};
        NodePass* dlssPass{};
        NodePass* evUpdate{};

        Passes::pPostProcess pProcess{};
        Passes::pVolumentric volumentric{};
        pComputeNode rsv{};
        Passes::pmRTPass mrt{};

        Passes::pRayTracing rt{};
        Passes::pPathTracingIndirect ptI{};
        Passes::pPathTracing pt{};
        Passes::pRayTracingIndirect rtI{};

        NodePass* nrct{};
        NodePass* nrctRSP{};
        NodePass* nrcb{};
        NodePass* nrcApply{};

        NodePass* nkpdt{};
        NodePass* nkpdb{};
        NodePass* nkpdbi{};
        NodePass* nkpdi{};
        NodePass* nkpdd{};
        NodePass* nkpdApply{};

        NodePass* jdut{};
        NodePass* jdub{};
        NodePass* jdua{};
        NodePass* jdup{};
        NodePass* jdur{};

        NodePass* rspUpdate{};
        NodePass* rspTrace{};
        NodePass* rspUpdateMOSS{};
        NodePass* rspTraceMOSS{};
        std::vector<utils::pNodeFamily> families{};   // they own the nodes above
        NodePass* lichenRecycle{};
        NodePass* lichenSpawn{};
        NodePass* lichenView{};

        NodePass* mudTrain{};
        NodePass* mudCopyRaw{};
        NodePass* swampCopyRaw{};
        NodePass* swampTrain{};
        NodePass* swampBack{};
        NodePass* mudApply{};

        NodePass* SWAMP1layer{};
        NodePass* swampHidden{};
        NodePass* swampOutput{};

        NodePass* mudp{};
        NodePass* mudb{};

        NodePass* guiPass{};
                NodePass* mossAllocation{};
        NodePass* mossRequest{};
        NodePass* mossReset{};
        NodePass* mossTranslaterIndirect{};
        NodePass* mossUpdateProbes{};
        NodePass* mossSetupProbes{};
        NodePass* mossSpatial{};
        NodePass* mossWriteRadiance{};
        NodePass* mossView{};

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