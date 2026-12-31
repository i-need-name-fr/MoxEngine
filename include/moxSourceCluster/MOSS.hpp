#pragma once

#include "../shaderStructures/shaderStructure.h"
#include "MDLAutoCluster.hpp"
#include "../Vulkan/ShaderPipe2/ShaderPipe2.hpp"
#include "../SourceRegister/SourceRegister.hpp"
#include "IndirectExtent.hpp"
#include <numeric>

namespace mox
{
namespace Source
{
    class MOSS : public MDL::MDLAutoCluster
    {
    public:

        SetTypicalOperators(MOSS)

        inline static const std::string Name = "MOSS";
        inline static const std::string ProbesCount = "MOSSProbeCount"; // probe count is only a row count , so the real count will be x * x

        inline static const std::string BeginFunctionName = "__MOX_MOSS_FUNCTION_BEGIN_CMD__";
        inline static const std::string EndFunctionName =  "__MOX_MOSS_FUNCTION_END_CMD__";
        inline static const std::string GetGeneralInfoFunctionName = "__MOX_MOSS_FUNCTION_GET_GENERAL_INFO__";

        using FunctionType = std::function<void(VkCommandBuffer&)>;
        using FunctionGeneralInfo = std::function<const ::MOSS::GeneralInfo(void)>;

        explicit MOSS(moxContext2* context) : MDL::MDLAutoCluster(context , Name)
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                engineLogger(result);
                Destroy();
                THROW_MESSAGE;
            }
        }

        Buffer::pDeviceStaticBuffer hashGridBuffer{};                       // done
        Buffer::pDeviceStaticBuffer cascadeBuffer{};                        // done    
        Buffer::pDeviceStaticBuffer indirectBuffer{};                       // done
        Buffer::pDeviceStaticBuffer atlasBuffer{};                          // done
        Buffer::pDeviceStaticBuffer probeBuffer{};          // done
        Buffer::pDeviceStaticBuffer generalBuffer{};                        // done
        Buffer::pDeviceStaticBuffer requestBuffer{};                        // done
        Buffer::pDeviceStaticBuffer freeBuffer{};                           // done
        Buffer::pDeviceStaticBuffer frustumBuffer{};
        Buffer::pDeviceStaticBuffer frameBuffer{};


        std::array<Buffer::pDeviceStaticBuffer , 2> screenBuffer{};

        ::MOSS::GeneralInfo getInfo() const noexcept
        {
            return generalData;
        }

        ~MOSS() noexcept
        {
            Destroy();
        }

    private:

        ::MOSS::GeneralInfo generalData{}; // just for storage , if smth will be required later on

        void Destroy(...) noexcept
        {   
            hashGridBuffer = nullptr;
            cascadeBuffer = nullptr;
            indirectBuffer = nullptr;
            atlasBuffer = nullptr;
            requestBuffer = nullptr;
            probeBuffer = nullptr;
            generalBuffer = nullptr;
            freeBuffer = nullptr;

            screenBuffer[0] = nullptr;
            screenBuffer[1] = nullptr;

            frustumBuffer = nullptr;
            frameBuffer = nullptr;

            generalData = {};
        }

        void _implBeginCmd(VkCommandBuffer& cmd) const noexcept __attribute__((nonnull))
        {
            if(!generalBuffer) return;

            {
                auto barrier = generalBuffer->translateBuffer(VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT , VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT);
                const auto dep = TypicalDependency<1>(&barrier);
                vkCmdPipelineBarrier2(cmd , &dep);
            }

            VkConditionalRenderingBeginInfoEXT info{};
            info.buffer = generalBuffer->buffer;
            info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
            info.flags = 0;
            info.pNext = nullptr;
            info.offset = __builtin_offsetof(::MOSS::GeneralInfo , requestedCount);

            cmdBeginConditionalRenderingEXT(cmd , &info);
        }

        void _implEndCmd(VkCommandBuffer& cmd) const noexcept 
        __attribute__((nonnull))
        {
            cmdEndConditionalRenderingEXT(cmd);
        }

        const ::MOSS::GeneralInfo _implGetGeneralInfO(...) const noexcept
        {
            return generalData;
        }

        ErrorDataOutput<void> _implInit()
        {
            try
            {

                uint32_t probeCountPerRow;
                {
                    const auto answer = this->getParameter(ProbesCount);

                    MOX_CHECK_RESULT(answer)

                    const MDL::MVEParameter& param = answer.value();
                    if(param.type != MDL::MVEParameterType::Int) 
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create MOSS Source Cluster , since the value of Probe count isnt float , please consider to check the value");
                    }

                    probeCountPerRow = param.iValue;
                }

                const uint32_t probeCount = probeCountPerRow * probeCountPerRow;
                VkExtent2D extent{};

                extent.width = probeCountPerRow * MOX_MOSS_BASE_BUILD_SIZE;
                extent.height = probeCountPerRow * MOX_MOSS_BASE_BUILD_SIZE;

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(VkDispatchIndirectCommand);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

                    VkDispatchIndirectCommand cmd{};
                    

                    indirectBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , &cmd);
                }

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(uint32_t) * probeCount;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    std::vector<uint32_t> buff( probeCount , 0);
                    frustumBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , Buffer::translateToSpan(buff));
                    frameBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , Buffer::translateToSpan(buff));

                    // every tile is free at the start : freeCount = probeCount
                    std::iota(buff.begin() , buff.end() , 0u);
                    freeBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , Buffer::translateToSpan(buff));
                }

                {
                    const auto direct = context->getResolutionExtent();
                    const uint32_t requestCount = ((direct.width + MOX_MOSS_PROBE_DIVISOR - 1) / MOX_MOSS_PROBE_DIVISOR)
                                                * ((direct.height + MOX_MOSS_PROBE_DIVISOR - 1) / MOX_MOSS_PROBE_DIVISOR);

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::MOSS::RequestedShape) * requestCount;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    requestBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info);
                }

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::MOSS::GeneralInfo);
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;

                    ::MOSS::GeneralInfo data{};

                    data.freeCount = probeCount;
                    data.totalProbeCount = data.freeCount;
                    data.requestedCount = 0;
                    data.height = extent.height;
                    data.width = extent.width;
                    data.probePerRow = probeCountPerRow;
                    generalData = data;

                    generalBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , &data);
                }
                
                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::MOSS::Probe) * probeCount;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    ::MOSS::Probe data{};
                    data.cascadeIndex = -1;
                    data.lastSeenFrame = 0;
                    data.normal = -1;
                    data.valid = 0;
                    data.position = glm::vec3(0.0f);
                    std::vector<::MOSS::Probe> probes(probeCount , data);

                    probeBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , Buffer::translateToSpan(probes));
                    
                }

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::MOSS::TexelReservoir) * extent.width * extent.height;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                    ::MOSS::TexelReservoir data{};
                    data.normal = -1;
                    data.valid = 0;

                    std::vector<::MOSS::TexelReservoir> texels(extent.width * extent.height , data);
                    atlasBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , Buffer::translateToSpan(texels));
                }

                {
                    std::array<::MOSS::Cascade , MOX_MOSS_CASCADE_COUNT> cascades{};

                    std::array<float , MOX_MOSS_CASCADE_COUNT> distances = {10.0f , 25.0f , 50.0f , 75.0f , 100.0f , 200.0f};
                    // std::array<float , MOX_MOSS_CASCADE_COUNT> distances = {1000.0f , 1001.0f , 1002.0f , 1003.0f , 1004.0f , 1005.0f};

                    constexpr uint32_t hashCellsPerCascade = MOX_MOSS_HASH_GRID_SIZE * MOX_MOSS_HASH_GRID_SIZE * MOX_MOSS_HASH_GRID_SIZE;
                    constexpr uint32_t hashSlotsPerCascade = hashCellsPerCascade * MOX_MOSS_FACE_COUNT;

                    for(auto&& [id , cas] : cascades | std::views::enumerate)
                    {
                        cas.hashOffset = static_cast<uint32_t>(id) * hashSlotsPerCascade;
                        cas.texelBase = MOX_MOSS_BASE_TEXEL_SIZE * float(1 << id);
                        cas.cellSize = cas.texelBase * float(MOX_MOSS_BASE_BUILD_SIZE);
                        cas.minDistanceToCamera = distances[id];
                    }

                    {
                        Buffer::DeviceStaticBuffer::CreateInfo info{};
                        info.context = context;
                        info.size = sizeof(::MOSS::Cascade) * cascades.size();
                        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                        cascadeBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , cascades.data());
                    }

                    {
                        // flat hash table : the key is cell + face + cascade , the value is the probe index , -1 is an empty slot
                        std::vector<int32_t> grid(probeCount * MOX_MOSS_HASH_SLOTS_PER_PROBE , -1);

                        Buffer::DeviceStaticBuffer::CreateInfo info{};
                        info.context = context;
                        info.size = sizeof(int32_t) * grid.size();
                        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                        hashGridBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , grid.data());
                    }
                }

                {

                    const auto resolution = Source::indirectExtent(context->getResolutionExtent());

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::MOSS::ScreenReservoir) * resolution.width * resolution.height;
                    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                    
                    screenBuffer[0] = std::make_shared<Buffer::DeviceStaticBuffer>(info);
                    screenBuffer[1] = std::make_shared<Buffer::DeviceStaticBuffer>(info);

                }

            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , "failed to create MOSS source cluster");
            }

            {
                const auto result = _implAddSource(generalBuffer.get() , "generalBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(hashGridBuffer.get() , "hashBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(cascadeBuffer.get() , "cascadeBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(requestBuffer.get() , "requestBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(freeBuffer.get() , "freeBuffer");
                MOX_CHECK_RESULT(result)
            }
            
            {
                const auto result = _implAddSource(indirectBuffer.get() , "indirectBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddIndirectBuffer("indirectBuffer" , indirectBuffer.get());
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(atlasBuffer.get() , "atlasBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(frustumBuffer.get() , "frustumBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(frameBuffer.get() , "frameBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource({screenBuffer[0].get() , screenBuffer[1].get()} , "screenBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = _implAddSource(probeBuffer.get(), "probeBuffer");
                MOX_CHECK_RESULT(result)
            }

            {
                const auto result = CreateDescriptorBuffer_Layouts();
                MOX_CHECK_RESULT(result)
            }

            {
                const FunctionType function = [this](VkCommandBuffer& cmd) -> void {_implBeginCmd(cmd);};
                const auto result = _implAddFunction( function, BeginFunctionName);
                MOX_CHECK_RESULT(result)
            }

            {
                const FunctionType function = [this](VkCommandBuffer& cmd) -> void {_implEndCmd(cmd);};
                const auto result = _implAddFunction( function, EndFunctionName);
                MOX_CHECK_RESULT(result)
            }

            {
                FunctionGeneralInfo function = [this](void) -> const ::MOSS::GeneralInfo {return _implGetGeneralInfO();};
                const auto result = _implAddFunction( function, GetGeneralInfoFunctionName);
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

    };


    MOX_DECLARE_PTR_STRUCTURE(MOSS)
    MOX_REGISTRATE_SOURCE_CLUSTER(MOSS)
}
}