#pragma once

#include "MDLAutoCluster.hpp"
#include "IndirectExtent.hpp"
#include "../Vulkan/Image/Images.hpp"
#include "../utils/MultiScatterRoughness/MSR.hpp"
#include "../SourceRegister/SourceRegister.hpp"

namespace mox
{
namespace Source
{
    class SceneImages final : public mox::MDL::MDLAutoCluster
    {
    public:

        SceneImages() = delete;
        SceneImages(const SceneImages& input) = delete;
        SceneImages(SceneImages& input) = delete;
        SceneImages& operator=(SceneImages& input) = delete;
        SceneImages& operator=(const SceneImages& input) = delete;
        SceneImages& operator=(SceneImages&& input) = delete;
        SceneImages(SceneImages&& input) = delete;

        ~SceneImages() noexcept
        {
            processDelete();
        }


        using RecordHiZFunctionType = std::function<ErrorDataOutput<void>(VkCommandBuffer& , Image::FrameTarget*)>; 
        inline static const std::string recordHiZFunctionName = "__recordHiZFunction__";

        inline static const std::string Name = "SceneImages";

        explicit SceneImages(moxContext2* context) : mox::MDL::MDLAutoCluster(context , Name)
        {
            {
                const auto result = _implInit();
                if(!result.has_value())
                {
                    engineLogger(result);
                    processDelete();
                    THROW_MESSAGE;
                }
            }

            _implUseView("HiZImage" , HiZImage->fullView);

            {
                const auto result = CreateDescriptorBuffer_Layouts();
                if(!result.has_value())
                {
                    engineLogger(result);
                    processDelete();
                    THROW_MESSAGE;
                }
            }

            engineLogger("the init for Scene images is complete");
        }

        std::array<Image::pFrameTarget , 2> positionImage; // done
        std::array<Image::pFrameTarget , 2> depthImage; // done
        std::array<Image::pFrameTarget , 2> normalImage; // done
        std::array<Image::pFrameTarget , 2> diffuseImage; // done
        std::array<Image::pFrameTarget , 2> diffuseDistance; // done
        std::array<Image::pFrameTarget , 2> specularImage; // done
        std::array<Image::pFrameTarget , 2> specularDistance; // done
        std::array<Image::pFrameTarget , 2> indirectImage; // done
        std::array<Image::pFrameTarget , 2> indirectDistance; // done
        
        // now the g buffer other sources
        Image::pFrameTarget albedoImage; // done
        Image::pFrameTarget roughnessImage;
        Image::pFrameTarget metallicImage;
        Image::pFrameTarget objectAOImage;

        // shadows and AO
        std::array<Image::pFrameTarget, 2> shadowImage;
        std::array<Image::pFrameTarget, 2> ambientImage;
        Image::pFrameTarget fShadowImage;
        Image::pFrameTarget fAmbientImage;

        // final Images
        std::array<Image::pFrameTarget, 2> HDRImage; // done
        Image::pFrameTarget finalImage; // done
        Image::pFrameTarget guiImage; // done 
        Image::pFrameTarget guiCleanImage; // done

        // utils
        Image::pFrameTarget pixelCheck; 
        Image::pFrameTarget motionVector; // done
        Image::pFrameTarget viewImage; // done

        // temporary images for the passes ( denoisers and so on ) , one image each , no ping pong
        Image::pFrameTarget tmpDiffuseImage;
        // the RAW signal of the frame ( the diffuse , then the indirect : the same order as tmpDiffuseImage ) : the temporal pass of ReBLUR copies it before it accumulates , the input of the NKPD training
        Image::pFrameTarget rawSignalImage;
        Image::pFrameTarget tmpSpecularImage;
        Image::pFrameTarget diffuseHistoryImage;
        Image::pFrameTarget specularHistoryImage;

        Image::pFrameTarget DLSSImage{};

        Image::pMultiView<8 , Image::ViewPerType::Mip> HiZImage{nullptr};

        static constexpr uint32_t multiScatterRoughnessSize = 512;
        Image::pFrameTarget MultiScatterRoughness{nullptr};
        Image::pFrameTarget indirectFullImage;
        // the clouds : RGB - the light , A - the transmittance
        Image::pFrameTarget cloudImage;

        MOX_NO_DISCARD VkImageMemoryBarrier2 requestHiZBarrier(const VkPipelineStageFlags2 stage , const VkAccessFlags2 access , const uint32_t mipCount , const uint32_t mipIndex) noexcept
        {
            return HiZImage->translateSlices(access , stage , mipCount , mipIndex);
        }

        bool historyCleared{false};

        void cleanImages(VkCommandBuffer& cmd) noexcept
        {
            if(!cmd || !context || !context->sc) return;

            const uint32_t id = static_cast<uint32_t>(context->sc->frameIndex % 2);
            const bool firstClear = !historyCleared;

            const std::array<Image::FrameTarget* , 29> images = {
                // the current half of the ping pong images
                positionImage[id].get() , normalImage[id].get() , depthImage[id].get() , diffuseImage[id].get() , diffuseDistance[id].get() ,
                specularImage[id].get() , specularDistance[id].get() , indirectImage[id].get() , indirectDistance[id].get() ,
                shadowImage[id].get() , ambientImage[id].get() , HDRImage[id].get() ,
                // the images without a pair
                albedoImage.get() , roughnessImage.get() , metallicImage.get() ,indirectFullImage.get() , objectAOImage.get() , fAmbientImage.get() ,
                finalImage.get() , motionVector.get() , viewImage.get() , guiImage.get() , guiCleanImage.get() ,
                // the temporary and the history images
                tmpDiffuseImage.get() , tmpSpecularImage.get() , cloudImage.get() ,
                // the HISTORY images keep the frame counts of the temporal accumulation from frame to frame : they are cleared ONCE ( the first call ) . cleared every frame they were always 0 ,
                // the counter never grew and the noise was never accumulated
                firstClear ? diffuseHistoryImage.get() : nullptr , firstClear ? specularHistoryImage.get() : nullptr ,
                // the filtered shadow is the history of the shadow of the next frame ( RayTracing ) : cleared ONCE ( to 1 : no shadow ) , not every frame
                firstClear ? fShadowImage.get() : nullptr
            };
            historyCleared = true;

            // one barrier for all the images : translateImage / translateImageUndefined also keep the state of the image
            const auto transition = [&](const bool fromUndefined , const VkAccessFlags2 access , const VkPipelineStageFlags2 stage) -> void
            {
                std::array<VkImageMemoryBarrier2 , images.size()> barriers{};
                uint32_t count = 0;
                for(Image::FrameTarget* image : images)
                {
                    if(!image) continue;
                    barriers[count] = fromUndefined ? image->translateUndefined(access , stage) : image->translate(access , stage);
                    count++;
                }

                if(count == 0) return;

                VkDependencyInfo info{};
                info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                info.imageMemoryBarrierCount = count;
                info.pImageMemoryBarriers = barriers.data();
                vkCmdPipelineBarrier2(cmd , &info);
            };

            // the old contents are not needed : the transition from UNDEFINED , and the clear after it
            transition(true , VK_ACCESS_2_TRANSFER_WRITE_BIT , VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);

            for(Image::FrameTarget* image : images)
            {
                if(image) image->clean(cmd);
            }

            // from here it is an ordinary transition : the passes take the images from this state
            transition(false , VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        }

    private:

        pShaderPipe2 HiZTranslate{};
        pShaderPipe2 HiZGenerate{};

        void processDelete() noexcept
        {
            viewImage = nullptr;
            tmpDiffuseImage = nullptr;
            rawSignalImage = nullptr;
            tmpSpecularImage = nullptr;
            diffuseHistoryImage = nullptr;
            specularHistoryImage = nullptr;
            pixelCheck = nullptr;
            motionVector = nullptr;
            finalImage = nullptr;
            guiImage = nullptr;
            guiCleanImage = nullptr;
            roughnessImage = nullptr;
            metallicImage = nullptr;
            fShadowImage = nullptr;
            fAmbientImage = nullptr;
            objectAOImage = nullptr;
            albedoImage = nullptr;
            HiZImage = nullptr;
            HiZTranslate = nullptr;
            HiZGenerate = nullptr;
            DLSSImage = nullptr;
            MultiScatterRoughness = nullptr;
            indirectFullImage = nullptr;
            cloudImage = nullptr;
            for(const auto& id : { 0 ,1})
            {
                positionImage[id] = nullptr;
                depthImage[id] = nullptr;
                normalImage[id] = nullptr;

                diffuseImage[id] = nullptr;
                diffuseDistance[id] = nullptr;
                specularImage[id] = nullptr;
                specularDistance[id] = nullptr;
                indirectImage[id] = nullptr;
                indirectDistance[id] = nullptr;

                shadowImage[id] = nullptr;
                ambientImage[id] = nullptr;

                HDRImage[id] = nullptr;

            }
        }


        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {
            try
            {
                Image::FrameTarget::CreateInfo info{};
                info.context = this->context;
                info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
                info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                info.clear.float32[0] = 0.0f;
                info.clear.float32[1] = 0.0f;
                info.clear.float32[2] = 0.0f;
                info.clear.float32[3] = 0.0f;
                info.layerCount = 1;
                info.mipMapCount = 1;
                info.extent = context->getResolutionExtent();
                info.imageType = VK_IMAGE_TYPE_2D;

                // all colored images except for final image / guiImage

                info.imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
                normalImage[0] = std::make_shared<Image::FrameTarget>(info);
                normalImage[1] = std::make_shared<Image::FrameTarget>(info);

                diffuseImage[0] = std::make_shared<Image::FrameTarget>(info);
                diffuseImage[1] = std::make_shared<Image::FrameTarget>(info);


                specularImage[0] = std::make_shared<Image::FrameTarget>(info);
                specularImage[1] = std::make_shared<Image::FrameTarget>(info);

                albedoImage = std::make_shared<Image::FrameTarget>(info);
                tmpDiffuseImage = std::make_shared<Image::FrameTarget>(info);
                rawSignalImage = std::make_shared<Image::FrameTarget>(info);
                tmpSpecularImage = std::make_shared<Image::FrameTarget>(info);
                diffuseHistoryImage = std::make_shared<Image::FrameTarget>(info);
                specularHistoryImage = std::make_shared<Image::FrameTarget>(info);

                HDRImage[0] = std::make_shared<Image::FrameTarget>(info);
                HDRImage[1] = std::make_shared<Image::FrameTarget>(info);

                indirectFullImage = std::make_shared<Image::FrameTarget>(info);

                // no light and the transmittance 1 : where nothing is written there are no clouds
                info.clear.float32[3] = 1.0f;
                info.extent = cloudExtent(context->getResolutionExtent());
                cloudImage = std::make_shared<Image::FrameTarget>(info);
                info.clear.float32[3] = 0.0f;

                info.extent = context->sc->extent; // the real extent 
                DLSSImage = std::make_shared<Image::FrameTarget>(info);
                // the other images are of the RESOLUTION of the render , not of the output
                info.extent = context->getResolutionExtent();

                // indirect has its own resolution : the extent of the screen / MOX_INDIRECT_DIVISOR_RESOLUTION
                const VkExtent2D fullExtent = info.extent;
                info.extent = indirectExtent(fullExtent);
                indirectImage[0] = std::make_shared<Image::FrameTarget>(info);
                indirectImage[1] = std::make_shared<Image::FrameTarget>(info);
                info.extent = fullExtent;
                
                info.imageFormat = VK_FORMAT_R8G8B8A8_UNORM;

                // the picture that goes to the window and the UI over it : the REAL size of the window ( DLSS makes it from the render ) , not the size of the render
                info.extent = context->sc->extent;
                guiCleanImage = std::make_shared<Image::FrameTarget>(info);
                finalImage = std::make_shared<Image::FrameTarget>(info);
                guiImage = std::make_shared<Image::FrameTarget>(info);
                // DEBUG ( remove later ) : the sizes of the images of the output and of the render
                std::cout << "[extents] DLSSImage " << DLSSImage->extent.width << " x " << DLSSImage->extent.height << " , finalImage " << finalImage->extent.width << " x " << finalImage->extent.height
                          << " , render images " << fullExtent.width << " x " << fullExtent.height << "\n";
                info.extent = fullExtent;

                info.imageFormat = VK_FORMAT_R16G16_SFLOAT;
                motionVector = std::make_shared<Image::FrameTarget>(info);

                info.imageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
                positionImage[0] = std::make_shared<Image::FrameTarget>(info);
                positionImage[1] = std::make_shared<Image::FrameTarget>(info);
                viewImage = std::make_shared<Image::FrameTarget>(info);

                info.imageFormat = VK_FORMAT_R32_SFLOAT;
                depthImage[0] = std::make_shared<Image::FrameTarget>(info);
                depthImage[1] = std::make_shared<Image::FrameTarget>(info);
                diffuseDistance[0] = std::make_shared<Image::FrameTarget>(info);
                diffuseDistance[1] = std::make_shared<Image::FrameTarget>(info);
                specularDistance[0] = std::make_shared<Image::FrameTarget>(info);
                specularDistance[1] = std::make_shared<Image::FrameTarget>(info);
                info.extent = indirectExtent(info.extent);
                indirectDistance[0] = std::make_shared<Image::FrameTarget>(info);
                indirectDistance[1] = std::make_shared<Image::FrameTarget>(info);
                info.extent = context->getResolutionExtent();
                roughnessImage = std::make_shared<Image::FrameTarget>(info);
                metallicImage = std::make_shared<Image::FrameTarget>(info);
                pixelCheck = std::make_shared<Image::FrameTarget>(info);

                // all the images after it have one channel , R is the value ( for the shadow the clear value is 1 : no shadow )
                info.clear.float32[0] = 1.0f;
                info.clear.float32[1] = 0.0f;
                info.clear.float32[2] = 0.0f;
                info.clear.float32[3] = 0.0f;

                info.imageFormat = VK_FORMAT_R32_SFLOAT;
                shadowImage[0] = std::make_shared<Image::FrameTarget>(info);
                shadowImage[1] = std::make_shared<Image::FrameTarget>(info);
                ambientImage[0] = std::make_shared<Image::FrameTarget>(info);
                ambientImage[1] = std::make_shared<Image::FrameTarget>(info);
                fShadowImage = std::make_shared<Image::FrameTarget>(info);
                fAmbientImage = std::make_shared<Image::FrameTarget>(info);
                objectAOImage = std::make_shared<Image::FrameTarget>(info);

                {
                    Image::MultiView<8 , Image::ViewPerType::Mip>::CreateInfo info{};
                    info.context = context;
                    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    info.imageType = VK_IMAGE_TYPE_2D;
                    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    info.clear.float32[0] = 1.0f;
                    info.clear.float32[1] = 1.0f;
                    info.clear.float32[2] = 1.0f;
                    info.clear.float32[3] = 1.0f;
                    info.extent = context->getResolutionExtent();
                    info.imageFormat = VK_FORMAT_R32_SFLOAT;

                    HiZImage = std::make_shared<Image::MultiView<8 , Image::ViewPerType::Mip>>(info);
                }

                {
                    // a 1D image : one row of texels ( the height is 1 ) and a 1D view
                    Image::FrameTarget::CreateInfo info{};
                    info.context = context;
                    info.imageFormat = VK_FORMAT_R16_SFLOAT;
                    info.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                    info.extent = {multiScatterRoughnessSize , 1};
                    info.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    info.viewType = VK_IMAGE_VIEW_TYPE_1D;
                    info.imageType = VK_IMAGE_TYPE_1D;
                    info.layerCount = 1;
                    info.mipMapCount = 1;
                    info.clear.float32[0] = 0.0f;
                    info.clear.float32[1] = 0.0f;
                    info.clear.float32[2] = 0.0f;
                    info.clear.float32[3] = 0.0f;

                    MultiScatterRoughness = std::make_shared<Image::FrameTarget>(info);
                }

                {
                    const auto result = _implAddSource(positionImage , "positionImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(depthImage, "depthImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(normalImage, "normalImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(diffuseImage, "diffuseImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(diffuseDistance, "diffuseDistance");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(specularImage, "specularImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(specularDistance, "specularDistance");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(indirectImage, "indirectImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(indirectDistance, "indirectDistance");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(shadowImage, "shadowImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(ambientImage, "ambientImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(HDRImage, "HDRImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(albedoImage.get() , "albedoImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(roughnessImage.get() , "roughnessImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(objectAOImage.get() , "objectAOImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(metallicImage.get() , "metallicImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(pixelCheck.get() , "pixelCheck");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(motionVector.get() , "motionVector");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(fShadowImage.get() , "fShadowImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(fAmbientImage.get() , "fAmbientImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(finalImage.get() , "finalImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(guiCleanImage.get() , "guiCleanImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(guiImage.get() , "guiImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(viewImage.get() , "viewImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(tmpDiffuseImage.get() , "tmpDiffuseImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(rawSignalImage.get() , "rawSignalImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(tmpSpecularImage.get() , "tmpSpecularImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(diffuseHistoryImage.get() , "diffuseHistoryImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(specularHistoryImage.get() , "specularHistoryImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(DLSSImage.get() , "DLSSImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(HiZImage.get() , "HiZImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(MultiScatterRoughness.get() , "MultiScatterRoughness");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(indirectFullImage.get() , "indirectFullImage");
                    if(!result.has_value()) return result;
                }

                {
                    const auto result = _implAddSource(cloudImage.get() , "cloudImage");
                    if(!result.has_value()) return result;
                }


            }
            catch(std::exception&e)
            {
                return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "failed to create SceneImages , please check the logs"});
            }

            // here the MSR is created

            {
                const auto path = getStringParameter("SceneImagesShaderMultiScatter");
                MOX_CHECK_RESULT(path)

                const auto result = utils::MSR::Execute(context , MultiScatterRoughness.get() , path.value());
                MOX_CHECK_RESULT(result)
            }

            {
                const auto translate = getStringParameter("SceneImagesShaderHiZTranslate");
                MOX_CHECK_RESULT(translate)

                const auto mips = getStringParameter("SceneImagesShaderHiZMips");
                MOX_CHECK_RESULT(mips)

                {
                    const auto result = _implCreatePipes(translate.value() , mips.value());
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddFunc();
                    MOX_CHECK_RESULT(result)
                }
            }

            return {};
        }


        MOX_NO_DISCARD ErrorDataOutput<void> _implCreatePipes(const std::string& translatePath , const std::string& mipsPath) noexcept
        {
            try
            {
                {
                    HiZTranslate = std::make_shared<ShaderPipe2>(context);

                    {
                        DescriptorLayout::CreateInfo info{};
                        info.context = context;
                        info.data = {{.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE , .count = 1} , {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , .count = 1}};
                        // push descriptor set : the set is written right in the command buffer , no descriptor buffer for it
                        info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
                        info.pNext = nullptr;
                        info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                        HiZTranslate->addDescriptorLayout(info);
                    }

                    {
                        PipelineLayout::CreateInfo info{};
                        info.layouts = {HiZTranslate->descriptorLayouts[0].get()};
                        info.context = context;
                        info.ranges = {};

                        HiZTranslate->layout = std::make_shared<PipelineLayout>(info);
                    }

                    {
                        ShaderObject2::CreateInfo info{};
                        info.context = context;
                        info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                        info.nextStage = 0;
                        info.layouts = {HiZTranslate->descriptorLayouts[0].get()};
                        info.filePath = translatePath;
                        info.pushes = {};

                        HiZTranslate->addShader(info);
                    }
                }

                {
                    HiZGenerate = std::make_shared<ShaderPipe2>(context);

                    {
                        DescriptorLayout::CreateInfo info{};
                        info.context = context;
                        info.data = {{.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , .count = 1} , {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , .count = 1}};
                        info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
                        info.pNext = nullptr;
                        info.stage = VK_SHADER_STAGE_COMPUTE_BIT;

                        HiZGenerate->addDescriptorLayout(info);
                    }

                    {
                        PipelineLayout::CreateInfo info{};
                        info.layouts = {HiZGenerate->descriptorLayouts[0].get()};
                        info.context = context;
                        info.ranges = {};

                        HiZGenerate->layout = std::make_shared<PipelineLayout>(info);
                    }

                    {
                        ShaderObject2::CreateInfo info{};
                        info.context = context;
                        info.currentStage = VK_SHADER_STAGE_COMPUTE_BIT;
                        info.nextStage = 0;
                        info.layouts = {HiZGenerate->descriptorLayouts[0].get()};
                        info.filePath = mipsPath;
                        info.pushes = {};

                        HiZGenerate->addShader(info);
                    }
                }
            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create pipes , please check the logs above");
            }

            return {};
        }

        // writes the two images of a pipe ( binding 0 and binding 1 , set 0 ) right into the command buffer , both are in the layout GENERAL
        void _implPushHiZImages(VkCommandBuffer& cmd , const ShaderPipe2* pipe , const VkDescriptorType srcType , const VkImageView src , const VkImageView dst) noexcept
        {
            std::array<VkDescriptorImageInfo , 2> images{};
            images[0].sampler = nullptr;
            images[0].imageView = src;
            images[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            images[1].sampler = nullptr;
            images[1].imageView = dst;
            images[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;

            std::array<VkWriteDescriptorSet , 2> writes{};
            for(uint32_t i = 0 ; i < 2 ; i++)
            {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].pNext = nullptr;
                writes[i].dstSet = nullptr; // ignored for push descriptors
                writes[i].dstBinding = i;
                writes[i].dstArrayElement = 0;
                writes[i].descriptorCount = 1;
                writes[i].pImageInfo = &images[i];
                writes[i].pBufferInfo = nullptr;
                writes[i].pTexelBufferView = nullptr;
            }
            writes[0].descriptorType = srcType;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

            cmdPushDescriptorSetKHR(cmd , VK_PIPELINE_BIND_POINT_COMPUTE , pipe->layout->layout , 0 , static_cast<uint32_t>(writes.size()) , writes.data());
        }

        // 1) depth -> mip 0 of HiZ : binding 0 = SAMPLED_IMAGE ( the depth ) , binding 1 = STORAGE_IMAGE ( mip 0 ) , one thread per pixel , group 8 x 8
        void _implTranslateBuffer(VkCommandBuffer& cmd , Image::FrameTarget* depth) noexcept
        #if defined(__clang__)
         __attribute__((nonnull))
        #endif
        {
            if(!HiZTranslate || !HiZImage) return;

            {
                std::array<VkImageMemoryBarrier2 , 2> barriers{};
                barriers[0] = depth->translate(VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                barriers[1] = HiZImage->translateSlices(VK_ACCESS_2_SHADER_WRITE_BIT , VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT , 1 , 0);
                const auto dep = TypicalDependency<2>(barriers.data());
                vkCmdPipelineBarrier2(cmd , &dep);
            }

            const VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};
            VkShaderEXT shaders[1] = {HiZTranslate->shaders[0]->shader};
            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            _implPushHiZImages(cmd , HiZTranslate.get() , VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE , depth->view , HiZImage->views[0]);

            vkCmdDispatch(cmd , (HiZImage->extent.width + 7) / 8 , (HiZImage->extent.height + 7) / 8 , 1);

            shaders[0] = nullptr;
            cmdBindShadersEXT(cmd , 1 , stage , shaders);
        }

        // 2) mip i -> mip i + 1 , one dispatch per level : binding 0 = STORAGE_IMAGE ( the source mip , only read ) , binding 1 = STORAGE_IMAGE ( the next mip , written )
        // the dispatch is over the size of the DESTINATION mip , group 8 x 8
        void _implGenerateMips(VkCommandBuffer& cmd) noexcept
        {
            if(!HiZGenerate || !HiZImage) return;

            constexpr uint32_t mipCount = 8;

            const VkShaderStageFlagBits stage[1] = {VK_SHADER_STAGE_COMPUTE_BIT};
            VkShaderEXT shaders[1] = {HiZGenerate->shaders[0]->shader};
            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            for(uint32_t mip = 0 ; mip + 1 < mipCount ; mip++)
            {
                // the mip we have just written becomes the source , the next one is going to be written
                std::array<VkImageMemoryBarrier2 , 2> barriers{};
                barriers[0] = HiZImage->translateSlices(VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT , 1 , mip);
                barriers[1] = HiZImage->translateSlices(VK_ACCESS_2_SHADER_WRITE_BIT , VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT , 1 , mip + 1);
                const auto dep = TypicalDependency<2>(barriers.data());
                vkCmdPipelineBarrier2(cmd , &dep);

                _implPushHiZImages(cmd , HiZGenerate.get() , VK_DESCRIPTOR_TYPE_STORAGE_IMAGE , HiZImage->views[mip] , HiZImage->views[mip + 1]);

                const uint32_t width = std::max(HiZImage->extent.width >> (mip + 1) , 1u);
                const uint32_t height = std::max(HiZImage->extent.height >> (mip + 1) , 1u);
                vkCmdDispatch(cmd , (width + 7) / 8 , (height + 7) / 8 , 1);
            }

            shaders[0] = nullptr;
            cmdBindShadersEXT(cmd , 1 , stage , shaders);

            // all the mips for everyone : the task shader reads them through the full view
            {
                auto barrier = HiZImage->translate(VK_ACCESS_2_SHADER_READ_BIT , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            }
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implRecordHiZ(VkCommandBuffer& cmd , Image::FrameTarget* depth) noexcept
        #if defined(__clang__)
         __attribute__((nonnull))
        #endif
        {
            if(context->user->fixedPosition) return {};
            if(!HiZTranslate || !HiZGenerate) return {};

            _implTranslateBuffer(cmd , depth);
            _implGenerateMips(cmd);

            return {};
        }

        ErrorDataOutput<void> _implAddFunc()
        {
            const RecordHiZFunctionType function = [&](VkCommandBuffer& cmd , Image::FrameTarget* depth) ->ErrorDataOutput<void> 
            {
                return _implRecordHiZ(cmd , depth);
            };
            return _implAddFunction(function , recordHiZFunctionName);
        }
    };

    MOX_REGISTRATE_SOURCE_CLUSTER(SceneImages)
    MOX_DECLARE_PTR_STRUCTURE(SceneImages)
}
}