#pragma once

#include <vulkan/vulkan.h>
#include <atomic>
#include <format>
#include <string>
#include <vector>
#include <mutex>
#include <algorithm>
#include "../../logger/logger.hpp"

namespace mox
{
    namespace DeviceFault
    {
        inline std::atomic<bool> reported{false};

        // ---------------------------------------------------------------- VK_EXT_device_address_binding_report : every range of the virtual addresses that the driver bound ( buffers , images , ... ) .
        // the debug messenger gives them ( onAddressBinding ) , the report of the fault looks for the address of the fault in them . an address that is in NO range is the memory of the driver itself ( the scratch of a shader , ... )
        struct Binding
        {
            VkDeviceAddress base;
            VkDeviceSize size;
            VkObjectType objectType;
            uint64_t handle;
            std::string name;
            bool internal;    // VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT : the memory of the driver for the object
            bool alive;       // false after the unbind
        };

        inline std::mutex bindingMutex{};
        inline std::vector<Binding> bindings{};

        [[nodiscard]] inline const char* objectTypeName(const VkObjectType type) noexcept
        {
            switch(type)
            {
                case VK_OBJECT_TYPE_BUFFER : return "BUFFER";
                case VK_OBJECT_TYPE_IMAGE : return "IMAGE";
                case VK_OBJECT_TYPE_DEVICE_MEMORY : return "DEVICE_MEMORY";
                case VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR : return "ACCELERATION_STRUCTURE";
                case VK_OBJECT_TYPE_COMMAND_BUFFER : return "COMMAND_BUFFER";
                case VK_OBJECT_TYPE_COMMAND_POOL : return "COMMAND_POOL";
                case VK_OBJECT_TYPE_SHADER_EXT : return "SHADER_OBJECT";
                case VK_OBJECT_TYPE_PIPELINE : return "PIPELINE";
                case VK_OBJECT_TYPE_QUEUE : return "QUEUE";
                case VK_OBJECT_TYPE_DEVICE : return "DEVICE";
                case VK_OBJECT_TYPE_DESCRIPTOR_SET : return "DESCRIPTOR_SET";
                case VK_OBJECT_TYPE_QUERY_POOL : return "QUERY_POOL";
                default : return "OTHER";
            }
        }

        // called by the debug messenger for VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT
        inline void onAddressBinding(const VkDebugUtilsMessengerCallbackDataEXT* message) noexcept
        {
            if(!message) return;
            const VkDeviceAddressBindingCallbackDataEXT* data = nullptr;
            for(const VkBaseInStructure* next = static_cast<const VkBaseInStructure*>(message->pNext) ; next ; next = next->pNext)
            {
                if(next->sType == VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT)
                {
                    data = reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(next);
                    break;
                }
            }
            if(!data) return;

            // one line in the log : the report works ( the table is filled )
            static std::atomic<bool> first{true};
            if(first.exchange(false)) engineLogger(ErrorDataType{MOX_ERROR_TYPE_NONE , "DEVICE FAULT MAP : the first address binding has come , VK_EXT_device_address_binding_report works"});

            Binding binding{};
            binding.base = data->baseAddress;
            binding.size = data->size;
            binding.internal = (data->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) != 0;
            binding.alive = (data->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
            binding.objectType = VK_OBJECT_TYPE_UNKNOWN;
            binding.handle = 0;
            if(message->objectCount > 0 && message->pObjects)
            {
                binding.objectType = message->pObjects[0].objectType;
                binding.handle = message->pObjects[0].objectHandle;
                if(message->pObjects[0].pObjectName) binding.name = message->pObjects[0].pObjectName;
            }

            std::lock_guard<std::mutex> lock(bindingMutex);
            if(!binding.alive)
            {
                // the unbind : the range stays in the table ( a fault can be on a FREED range ) , it is only marked
                for(auto& b : bindings) if(b.base == binding.base && b.size == binding.size && b.alive) { b.alive = false; break; }
                return;
            }
            bindings.push_back(std::move(binding));
        }

        inline void logAddressOwner(const VkDeviceAddress address) noexcept
        {
            std::lock_guard<std::mutex> lock(bindingMutex);
            if(bindings.empty())
            {
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "DEVICE FAULT : the table of the address bindings is empty ( VK_EXT_device_address_binding_report works only with the validation layers / the debug messenger )"});
                return;
            }

            const auto describe = [](const Binding& b) -> std::string
            {
                return std::format("{} 0x{:X} \"{}\" [ 0x{:016X} , 0x{:016X} ) {} bytes{}{}" , objectTypeName(b.objectType) , b.handle , b.name , b.base , b.base + b.size , b.size ,
                                   b.internal ? " , INTERNAL" : "" , b.alive ? "" : " , FREED");
            };

            bool found = false;
            const Binding* below = nullptr;
            const Binding* above = nullptr;
            for(const auto& b : bindings)
            {
                if(address >= b.base && address < b.base + b.size)
                {
                    found = true;
                    engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT :   inside {}" , describe(b))});
                }
                if(b.base + b.size <= address && (!below || b.base + b.size > below->base + below->size)) below = &b;
                if(b.base > address && (!above || b.base < above->base)) above = &b;
            }

            if(!found) engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT :   0x{:016X} is in NO bound range ( {} ranges known ) : the memory of the driver ( the scratch of a shader ... ) or a garbage pointer" , address , bindings.size())});
            if(below) engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT :   the nearest below ( {} bytes before ) : {}" , address - (below->base + below->size) , describe(*below))});
            if(above) engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT :   the nearest above ( {} bytes after ) : {}" , above->base - address , describe(*above))});
        }

        [[nodiscard]] inline const char* addressTypeName(const VkDeviceFaultAddressTypeEXT type) noexcept
        {
            switch(type)
            {
                case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT : return "NONE";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT : return "READ_INVALID ( a read of an address that is not mapped )";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT : return "WRITE_INVALID ( a write to an address that is not mapped )";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT : return "EXECUTE_INVALID";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT : return "INSTRUCTION_POINTER_UNKNOWN";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT : return "INSTRUCTION_POINTER_INVALID";
                case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT : return "INSTRUCTION_POINTER_FAULT";
                default : return "UNKNOWN";
            }
        }

        // the range of a buffer in the log : [ address , address + size ) and its name
        inline void logBufferRange(const std::string& name , const VkDeviceAddress address , const VkDeviceSize size) noexcept
        {
            engineLogger(ErrorDataType{MOX_ERROR_TYPE_NONE , std::format("DEVICE FAULT MAP : {} = [ 0x{:016X} , 0x{:016X} ) , {} bytes" , name , address , address + size , size)});
        }

        // writes what the driver knows about the lost device into the log . only the first call works ( every submit / wait after the loss returns DEVICE_LOST too )
        inline void report(VkDevice device , const VkResult result , const char* where) noexcept
        {
            if(result != VK_ERROR_DEVICE_LOST || !device) return;
            if(reported.exchange(true)) return;

            engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE LOST at {} : the fault info of the driver follows" , where)});

            const auto getFaultInfo = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(vkGetDeviceProcAddr(device , "vkGetDeviceFaultInfoEXT"));
            if(!getFaultInfo)
            {
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , "DEVICE FAULT : vkGetDeviceFaultInfoEXT is not loaded ( VK_EXT_device_fault is not enabled )"});
                return;
            }

            VkDeviceFaultCountsEXT counts{};
            counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
            VkResult status = getFaultInfo(device , &counts , nullptr);
            if(status != VK_SUCCESS && status != VK_INCOMPLETE)
            {
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT : the counts are not given , error ID -> {}" , static_cast<int32_t>(status))});
                return;
            }

            std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
            // the vendor binary is not asked for ( deviceFaultVendorBinary is off ) : only the text and the addresses
            counts.vendorBinarySize = 0;

            VkDeviceFaultInfoEXT info{};
            info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
            info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
            info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
            info.pVendorBinaryData = nullptr;

            status = getFaultInfo(device , &counts , &info);
            if(status != VK_SUCCESS && status != VK_INCOMPLETE)
            {
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT : the info is not given , error ID -> {}" , static_cast<int32_t>(status))});
                return;
            }

            engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT : description -> \"{}\" , addresses -> {} , vendor infos -> {}" , info.description , counts.addressInfoCount , counts.vendorInfoCount)});

            for(uint32_t i = 0 ; i < counts.addressInfoCount ; i++)
            {
                const VkDeviceFaultAddressInfoEXT& a = addresses[i];
                // the real address is somewhere in [ reported & ~( precision - 1 ) , reported | ( precision - 1 ) ]
                const VkDeviceSize precision = a.addressPrecision > 0 ? a.addressPrecision : 1;
                const VkDeviceAddress low = a.reportedAddress & ~(precision - 1);
                const VkDeviceAddress high = a.reportedAddress | (precision - 1);
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT : address {} : {} , reported 0x{:016X} , the range [ 0x{:016X} , 0x{:016X} ] ( precision {} )" ,
                    i , addressTypeName(a.addressType) , a.reportedAddress , low , high , precision)});
                // the instruction pointer is in the code of the shader : no binding of the engine has it
                if(a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT || a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT || a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT)
                {
                    logAddressOwner(a.reportedAddress);
                }
            }

            for(uint32_t i = 0 ; i < counts.vendorInfoCount ; i++)
            {
                const VkDeviceFaultVendorInfoEXT& v = vendors[i];
                engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("DEVICE FAULT : vendor {} : \"{}\" , code 0x{:X} , data 0x{:X}" , i , v.description , v.vendorFaultCode , v.vendorFaultData)});
            }
        }
    }
}
