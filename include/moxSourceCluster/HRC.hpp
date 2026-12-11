#pragma once

#include "SourceCluster.hpp"

namespace mox
{
namespace Source
{
    // HRC : Hashed Reservoir Caching . an empty cluster for now : no buffers and no descriptor set , no .mox file includes it yet

    /*
    
    IDEA OF HRC:
    problem with multibounce of RSP , probes are located in SS (screen space ) therefore i find the only solution in recreating SHaRC algorithm but for RSP

    named HRC : Hashed Reservoir Caching

    WORKTHROUGH:

    RSP outputs 2 result , one is direct for caching of HRC and other is combination of RSP and HRC as a tail or as a replacement for 2 bounces of PT
    For example we are reading exact Reservoir N , N res should have minimum required history to be used a as a valid sample , otherwise we will continue to trace Ray or askPrevRSP or other fancy algorithm

    HOW THE CACHE WILL WORK:

    as i said earlier askRSP will output 2 different radiances , one is for pure direct in postion X1 ( object we hit as a GI hit ) and multibounce if RSP is combined with smth else , for example NRC or HRC as a default
    the reason for that kind of output is pretty simple , if the cache contains direct light combined with sun light , but now its night , we either have to rewrite history fully ( since its hard to update all positions at one time )
    or clean it for no artifacts ( i had that issue with SHaRC , if i change time set from day to night instantly , the cache needs a lot of time to adapt)
    Therefore i thought that pure direct from position X1 will be enough to show SHaRC what is the current state of that position , without asking RSP that is attached to SS

    */

    class HRC : public SourceCluster
    {
    public:

        SetTypicalOperators(HRC)

        inline static const std::string Name = "HRC";

        struct CreateInfo
        {
            moxContext2* context;
        };

        explicit HRC(const CreateInfo& info) : SourceCluster(info.context , Name)
        {
            const auto result = _implInit(info.context);
            if(!result.has_value())
            {
                processDelete();
                engineLogger(result);
                THROW_MESSAGE;
            }
        }

        Buffer::pDeviceStaticBuffer HRCReservoirBuffer;

        ~HRC() noexcept
        {
            processDelete();
        }

    private:

        void processDelete() noexcept
        {
            HRCReservoirBuffer = nullptr;
        }

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit(moxContext2* context) noexcept
        __attribute__((nonnull))
        {
            // the buffers , the descriptor layout , the descriptor buffer and _implAddSource go here

            try
            {
                {
                    ReservoirRSP a{};
                    a.M  = 0;
                    std::vector<ReservoirRSP> buf( (uint32_t)MOX_HRC_GRID_X * (uint32_t)MOX_HRC_GRID_Y * (uint32_t)MOX_HRC_GRID_Z * 8 , a);
                    Buffer::DeviceStaticBuffer::CreateInfo info{};
                    info.context = context;
                    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    info.size = sizeof(ReservoirRSP) * (uint32_t)MOX_HRC_GRID_X * (uint32_t)MOX_HRC_GRID_Y * (uint32_t)MOX_HRC_GRID_Z * 8;

                    HRCReservoirBuffer = std::make_shared<Buffer::DeviceStaticBuffer>(info , buf.data());
                }

                {
                    std::vector<DescriptorLayoutData> data(1);
                    data[0] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 1};

                    DescriptorLayout::CreateInfo info{};
                    info.data = data;
                    info.context = context;
                    info.pNext = nullptr;
                    info.stage = VK_SHADER_STAGE_ALL;
                    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;

                    dlayouts.push_back(std::make_shared<DescriptorLayout>(info));
                }

                {
                    std::vector<DescriptorData2> data(1);

                    data[0] = DescriptorData2::createData(HRCReservoirBuffer.get() , VK_DESCRIPTOR_TYPE_STORAGE_BUFFER , 0 , 0);

                    DescriptorBuffer2::CreateInfo info{};
                    info.context = context;
                    info.data = data;
                    info.layout = dlayouts[0].get();

                    dbuffers.push_back(std::make_shared<DescriptorBuffer2>(info));
                }

                {
                    const auto result = _implAddSource(HRCReservoirBuffer.get() , "HRCReservoirBuffer");
                    MOX_CHECK_RESULT(result)
                }
            }
            catch(std::exception& e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , "failed to create source for HRC");
            }

            containsPingPong = false;
            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(HRC)
}
}
