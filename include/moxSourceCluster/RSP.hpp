#pragma once

#include <random>
#include "../shaderStructures/shaderStructure.h"
#include "SourceCluster.hpp"
#include "../Vulkan/ShaderPipe2/ShaderPipe2.hpp"
#include "IndirectExtent.hpp"

namespace mox
{
namespace Source
{   
    /*

    RSP is a personal method of Global Illumanation based on Cascade Radiance and Diffuse Directional Global Illumination
    RSP stands for **Reservoir Screen Probes**
    Idea of RSP is pretty simple

    IDEA:
    i personally love Cascade Radiance as a variant of GI , however trully beauty CR comes in 2D only,
    since the formula and idea of CS is suitable for 2D only

    DDGI on the other hand can be used for 3D , however it doesnt really that type of the history
    
    therefore i decided to make DDGI but with Reservoirs based on methods from ReSTIR family ( ReSTIR GI , ReSTIR SSS , ResTIR DI and ReSTIR PT )
    
    each pixel of atlas has a reservoir , that contains the M  , W and weight sum with radiance
    based on that we can easily make a temporal accumulation with many other weights for making it look clear

    */

    class RSP final : public SourceCluster
    {
    public:

        // make a function for update the poses
        inline static const std::string Name = "RSP";
        inline static const std::string ProbeResolutionFunctionName = "__MOX_RSP_REQUEST_PROBE_EXTEND_FUNCTION_NAME__";
        using FunctionType = std::function<VkExtent2D(void)>;
        inline static const std::string AtlasResolutionFunctionName = "__MOX_RSP_REQUEST_ATLAS_EXTEND_FUNCTION_NAME__";

        // ping-pong like the reservoirs : the reservoirs of the previous frame belong to the probes of the previous frame ( their position and normal )
        std::array<Buffer::pDeviceStaticBuffer , 2> probeBuffers{};
        Buffer::pDeviceStaticBuffer RSPGeneral{};

        std::array<Buffer::pDeviceStaticBuffer , 2> reservoirBuffers{};
        std::array<Buffer::pDeviceStaticBuffer , 2> reservoirIndirect{};
        
        explicit RSP(moxContext2* context) : SourceCluster(context , Name)
        {
            const auto result = _implInit();
            if(!result.has_value())
            {
                engineLogger(result);
                processDelete();
                THROW_MESSAGE;
            }
        }

        ~RSP() noexcept
        {
            processDelete();
        }

        ::RSP::RSPGeneralInfo generalData{};

    private:

        void processDelete(void) noexcept override
        {
            probeBuffers[0] = nullptr;
            probeBuffers[1] = nullptr;
            RSPGeneral = nullptr;

            reservoirBuffers[0] = nullptr;
            reservoirBuffers[1] = nullptr;

            reservoirIndirect[0] = nullptr;
            reservoirIndirect[1] = nullptr;
            SourceCluster::processDelete();
        }


        MOX_NO_DISCARD ErrorDataOutput<void> _implInit() noexcept
        {
            try
            {   
                // resolution of indirect image
                const auto indirect = Source::indirectExtent(context->getResolutionExtent());
                // resolution of atlasPool
                const VkExtent2D extent = {indirect.width / MOX_RSP_PROBE_RESOLUTION_DIVISOR , indirect.height / MOX_RSP_PROBE_RESOLUTION_DIVISOR };

                const uint32_t probesPerRow = (extent.width + MOX_RSP_PROBE_BUILD_SIZE - 1) / MOX_RSP_PROBE_BUILD_SIZE;
                const uint32_t probesPerColun = (extent.height + MOX_RSP_PROBE_BUILD_SIZE - 1) / MOX_RSP_PROBE_BUILD_SIZE;

                ::RSP::RSPGeneralInfo gen{};
                gen.probesPerY = probesPerColun;
                gen.probesPerX = probesPerRow;
                const uint32_t atlasWidth = probesPerRow * static_cast<uint32_t>(MOX_RSP_PROBE_BUILD_SIZE);
                const uint32_t atlasHeight = probesPerColun * static_cast<uint32_t>(MOX_RSP_PROBE_BUILD_SIZE);
                gen.atlasWidth = atlasWidth;
                gen.atlasHeight = atlasHeight;

                generalData = gen;

                VkBufferUsageFlags flags = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::RSP::RSPGeneralInfo);
                    info.usage = flags;

                    RSPGeneral = std::make_shared<Buffer::DeviceStaticBuffer>(info , &gen);
                }

                {
                    ::RSP::Reservoir s{};
                    s.M = 0;
                    s.radiance = glm::vec4(0.0f);
                    s.W = 0.0f;
                    s.weightSum = 0.0f;
                    std::vector<::RSP::Reservoir> buffer(static_cast<std::size_t>(atlasWidth) * atlasHeight , s);
                
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::RSP::Reservoir) * buffer.size();
                    info.usage = flags;

                    reservoirBuffers[0] = std::make_shared<Buffer::DeviceStaticBuffer>(info , buffer.data());
                    reservoirBuffers[1] = std::make_shared<Buffer::DeviceStaticBuffer>(info , buffer.data());
                }

                {
                    ::RSP::Probe probe{};
                    probe.normal = glm::vec3(0.0f);
                    probe.position = glm::vec3(0.0f);
                    std::vector<::RSP::Probe> buffer(probesPerRow * probesPerColun , probe);

                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.size = sizeof(::RSP::Probe) * buffer.size();
                    info.usage = flags;

                    probeBuffers[0] = std::make_shared<Buffer::DeviceStaticBuffer>(info , buffer.data());
                    probeBuffers[1] = std::make_shared<Buffer::DeviceStaticBuffer>(info , buffer.data());
                }   

                {
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
                    const auto indirectExtent = Source::indirectExtent(context->getResolutionExtent());
                    info.size = sizeof(ReservoirRSP) * indirectExtent.width * indirectExtent.height;

                    reservoirIndirect[0] = std::make_shared<Buffer::DeviceStaticBuffer>(info);
                    reservoirIndirect[1] = std::make_shared<Buffer::DeviceStaticBuffer>(info);
                }

                {
                    std::vector<DescriptorLayoutData> data(7);
                    data[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
                    data[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
                    data[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
                    data[3] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
                    data[4] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
                    data[5] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
                    data[6] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};


                    DescriptorLayout::CreateInfo info{};
                    info.context = context;
                    info.data = data;
                    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    info.pNext = nullptr; 
                    info.stage = VK_SHADER_STAGE_ALL;

                    dlayouts.push_back(std::make_shared<DescriptorLayout>(info));
                }

                {
                    for(const auto id : {0 , 1})
                    {
                        std::vector<DescriptorData2> data(7);
                        data[0] = DescriptorData2::createData(RSPGeneral.get() , VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER , 0 , 0 );
                        data[1] = DescriptorData2::createData(reservoirBuffers[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1 , 0 );
                        data[2] = DescriptorData2::createData(reservoirBuffers[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 2 , 0 );
                        data[3] = DescriptorData2::createData(probeBuffers[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 3 , 0 );
                        data[4] = DescriptorData2::createData(probeBuffers[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 4 , 0 );
                        data[5] = DescriptorData2::createData(reservoirIndirect[id].get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 5 , 0 );
                        data[6] = DescriptorData2::createData(reservoirIndirect[!id].get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 6 , 0 );

                        DescriptorBuffer2::CreateInfo info{};
                        info.data = data;
                        info.context = context;
                        info.layout = dlayouts[0].get();

                        dbuffers.push_back(std::make_shared<DescriptorBuffer2>(info));
                    }
                }

                {
                    const auto result = _implAddSource(RSPGeneral.get(), "RSPGeneral");
                    MOX_CHECK_RESULT(result)
                }
                
                {
                    const auto result = _implAddSource({reservoirBuffers[0].get() , reservoirBuffers[1].get()}, "reservoirBuffer");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource({probeBuffers[0].get() , probeBuffers[1].get()}, "probeBuffer");
                    MOX_CHECK_RESULT(result)
                }

                {
                    const auto result = _implAddSource({reservoirIndirect[0].get() , reservoirIndirect[1].get()}, "RSPImage");
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception& e) 
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to create sources for RSP , please check the logs above");
            }

            {
                FunctionType function = [this]()->VkExtent2D{return {generalData.probesPerX , generalData.probesPerY};};
                const auto result = _implAddFunction( function , ProbeResolutionFunctionName);
                MOX_CHECK_RESULT(result)
            }

            {
                FunctionType function = [this]()->VkExtent2D{return {generalData.atlasWidth , generalData.atlasHeight};};
                const auto result = _implAddFunction( function , AtlasResolutionFunctionName);
                MOX_CHECK_RESULT(result)
            }

            containsPingPong = true;
            return {};
        }  
    };

    MOX_DECLARE_PTR_STRUCTURE(RSP)
}
}