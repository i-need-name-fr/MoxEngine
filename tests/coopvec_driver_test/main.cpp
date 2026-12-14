// Standalone repro of the DEVICE_LOST in outerProduct ( VK_NV_cooperative_vector ) , no code of MoxEngine is used.
//
// build ( MSYS2 UCRT64 , from this folder ) :
//   g++ -std=c++20 -O2 main.cpp -I"$VULKAN_SDK/Include" "$VULKAN_SDK/Lib/vulkan-1.lib" -o coopvec_test.exe
// run :
//   ./coopvec_test.exe            all the sizes , every size in its own process
//   ./coopvec_test.exe 128 320    one size : N neurons x I inputs
//   ./coopvec_test.exe 128 592 forward    the same without outerProduct ( matMul + reduceSum of its result )
//   ./coopvec_test.exe 128 592 one        one workgroup ( 64 threads ) and 1 dispatch : rules out a timeout
//
// the shader of one dispatch , 1920x1080 threads : x ( I ) -> matMul -> a ( N ) , outerProduct(gradients , a , x)
// the gradient matrix lies between two guard zones : a write outside of the size that the driver reports is detected

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
    constexpr int EXIT_OK = 0 , EXIT_SETUP = 1 , EXIT_DEVICE_LOST = 2 , EXIT_GUARD_BROKEN = 3;
    uint32_t GROUPS_X = 1920 / 8 , GROUPS_Y = 1080 / 8;
    uint32_t SUBMITS = 300;
    bool forwardOnly = false;
    constexpr VkDeviceSize GUARD = 16ull << 20;
    constexpr uint32_t PATTERN = 0xCDCDCDCDu;

    int validationErrors = 0;

    void die(const std::string& text) { std::cout << "SETUP ERROR : " << text << std::endl; std::exit(EXIT_SETUP); }
    void check(VkResult r , const char* what) { if(r != VK_SUCCESS) die(std::string(what) + " -> " + std::to_string(r)); }

    VKAPI_ATTR VkBool32 VKAPI_CALL onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity , VkDebugUtilsMessageTypeFlagsEXT type ,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data , void*)
    {
        if((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) && (type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT))
        {
            if(validationErrors++ < 5) std::cout << "VALIDATION : " << data->pMessage << std::endl;
        }
        return VK_FALSE;
    }

    std::string shaderSource(int N , int I)
    {
        auto constructor = [](const std::string& type , const std::string& name , int count)
        {
            std::string s = "[[vk::ext_capability(5394)]]\n[[vk::ext_extension(\"SPV_NV_cooperative_vector\")]]\n[[vk::ext_instruction(80)]]\n" + type + " " + name + "(";
            for(int i = 0 ; i < count ; i++) s += (i ? " , " : "") + std::string("float16_t a") + std::to_string(i);
            return s + ");\n";
        };

        std::string s;
        s += "template<int N> using Coop = vk::SpirvType<5288 , N * 2 , 2 , float16_t , vk::integral_constant<int , N> >;\n";
        s += "typedef Coop<" + std::to_string(I) + "> CoopIn;\ntypedef Coop<" + std::to_string(N) + "> CoopHidden;\n";
        s += "struct Blob { uint data[1 << 20]; };\ntypedef vk::BufferPointer<Blob , 64> BufPtr;\n";
        s += "struct Push { BufPtr weights; BufPtr grads; };\n[[vk::push_constant]] Push pc;\n";
        s += "[[vk::ext_capability(5394)]]\n[[vk::ext_extension(\"SPV_NV_cooperative_vector\")]]\n[[vk::ext_instruction(5289)]]\n"
             "CoopHidden matMul(CoopIn input , int inputInterp , [[vk::ext_reference]] uint matrix[1 << 20] , int matrixOffset , int matrixInterp , int M , int K , int layout , bool transpose , uint stride , [[vk::ext_literal]] int memoryOperand);\n";
        s += "[[vk::ext_capability(5435)]]\n[[vk::ext_capability(5394)]]\n[[vk::ext_extension(\"SPV_NV_cooperative_vector\")]]\n[[vk::ext_instruction(5290)]]\n"
             "void outerProduct([[vk::ext_reference]] uint pointer[1 << 20] , int offset , CoopHidden a , CoopIn b , int layout , int matrixInterp , uint stride);\n";
        s += "[[vk::ext_capability(5435)]]\n[[vk::ext_capability(5394)]]\n[[vk::ext_extension(\"SPV_NV_cooperative_vector\")]]\n[[vk::ext_instruction(5291)]]\n"
             "void reduceSum([[vk::ext_reference]] uint pointer[1 << 20] , int offset , CoopHidden v);\n";
        s += constructor("CoopIn" , "constructIn" , I);
        s += "float16_t value(uint seed)\n{\n    seed = seed * 747796405u + 2891336453u;\n    seed = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;\n"
             "    return float16_t(float((seed >> 22u) ^ seed) % 1024.0f / 1024.0f - 0.5f);\n}\n";
        s += "[shader(\"compute\")]\n[numthreads(8 , 8 , 1)]\nvoid main(uint3 id : SV_DispatchThreadID)\n{\n";
        s += "    const uint seed = (id.y * 1920u + id.x) * 1024u;\n    const CoopIn x = constructIn(";
        for(int i = 0 ; i < I ; i++) s += (i ? " , " : "") + std::string("value(seed + ") + std::to_string(i) + "u)";
        s += ");\n";
        // F16 = 0 , row major = 0 , training optimal = 3
        s += "    const CoopHidden a = matMul(x , 0 , pc.weights.Get().data , 0 , 0 , " + std::to_string(N) + " , " + std::to_string(I) + " , 0 , false , " + std::to_string(I * 2) + " , 0);\n";
        if(forwardOnly) s += "    reduceSum(pc.grads.Get().data , 0 , a);\n}\n";
        else s += "    outerProduct(pc.grads.Get().data , 0 , a , x , 3 , 0 , " + std::to_string(I * 2) + ");\n}\n";
        return s;
    }

    std::vector<uint32_t> compile(int N , int I)
    {
        const char* sdk = std::getenv("VULKAN_SDK");
        if(!sdk) die("VULKAN_SDK is not set");

        const std::string base = "shader_" + std::to_string(N) + "x" + std::to_string(I);
        std::ofstream(base + ".hlsl" , std::ios::binary) << shaderSource(N , I);

        // the outer quotes : cmd.exe strips the first and the last one of the whole line
        const std::string command = "\"\"" + std::string(sdk) + "\\Bin\\dxc.exe\" -spirv -T cs_6_7 -E main -HV 202x -enable-16bit-types -fspv-target-env=vulkan1.3 -Fo "
                                    + base + ".spv " + base + ".hlsl\"";
        if(std::system(command.c_str()) != 0) die("dxc failed");

        std::ifstream file(base + ".spv" , std::ios::binary | std::ios::ate);
        std::vector<uint32_t> code(static_cast<size_t>(file.tellg()) / 4);
        file.seekg(0);
        file.read(reinterpret_cast<char*>(code.data()) , static_cast<std::streamsize>(code.size() * 4));
        return code;
    }

    struct Buffer { VkBuffer buffer{}; VkDeviceMemory memory{}; VkDeviceAddress address{}; };

    Buffer makeBuffer(VkPhysicalDevice gpu , VkDevice device , VkDeviceSize size , VkMemoryPropertyFlags wanted)
    {
        Buffer out;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        check(vkCreateBuffer(device , &info , nullptr , &out.buffer) , "vkCreateBuffer");

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device , out.buffer , &req);
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(gpu , &props);

        uint32_t type = UINT32_MAX;
        for(uint32_t i = 0 ; i < props.memoryTypeCount && type == UINT32_MAX ; i++)
            if((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & wanted) == wanted) type = i;
        if(type == UINT32_MAX) die("no memory type");

        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO , &flags};
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = type;
        check(vkAllocateMemory(device , &alloc , nullptr , &out.memory) , "vkAllocateMemory");
        check(vkBindBufferMemory(device , out.buffer , out.memory , 0) , "vkBindBufferMemory");

        VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address.buffer = out.buffer;
        out.address = vkGetBufferDeviceAddress(device , &address);
        return out;
    }

    void barrier(VkCommandBuffer cmd)
    {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT , VK_PIPELINE_STAGE_ALL_COMMANDS_BIT , 0 , 1 , &b , 0 , nullptr , 0 , nullptr);
    }

    void printFault(VkDevice device)
    {
        const auto get = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(vkGetDeviceProcAddr(device , "vkGetDeviceFaultInfoEXT"));
        if(!get) return;
        VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
        if(get(device , &counts , nullptr) != VK_SUCCESS) return;
        std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
        counts.vendorBinarySize = 0;
        VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
        info.pAddressInfos = addresses.data();
        info.pVendorInfos = vendor.data();
        get(device , &counts , &info);
        std::cout << "  fault : " << info.description << std::endl;
        for(uint32_t i = 0 ; i < counts.addressInfoCount ; i++)
            std::cout << "  address type " << addresses[i].addressType << " : 0x" << std::hex << addresses[i].reportedAddress << std::dec << std::endl;
    }

    int runCase(int N , int I)
    {
        const std::vector<uint32_t> code = compile(N , I);

        // ---------------------------------------------------------------- instance
        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount , nullptr);
        std::vector<VkLayerProperties> layers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount , layers.data());
        const bool validation = std::any_of(layers.begin() , layers.end() , [](const VkLayerProperties& l){ return std::strcmp(l.layerName , "VK_LAYER_KHRONOS_validation") == 0; });

        VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        debug.pfnUserCallback = onMessage;

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        const char* layerName = "VK_LAYER_KHRONOS_validation";
        const char* debugName = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instanceInfo.pApplicationInfo = &app;
        if(validation)
        {
            instanceInfo.pNext = &debug;
            instanceInfo.enabledLayerCount = 1;
            instanceInfo.ppEnabledLayerNames = &layerName;
            instanceInfo.enabledExtensionCount = 1;
            instanceInfo.ppEnabledExtensionNames = &debugName;
        }
        VkInstance instance{};
        check(vkCreateInstance(&instanceInfo , nullptr , &instance) , "vkCreateInstance");
        if(validation)
        {
            const auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance , "vkCreateDebugUtilsMessengerEXT"));
            VkDebugUtilsMessengerEXT messenger{};
            if(create) create(instance , &debug , nullptr , &messenger);
        }

        // ---------------------------------------------------------------- device
        uint32_t gpuCount = 0;
        vkEnumeratePhysicalDevices(instance , &gpuCount , nullptr);
        std::vector<VkPhysicalDevice> gpus(gpuCount);
        vkEnumeratePhysicalDevices(instance , &gpuCount , gpus.data());

        VkPhysicalDevice gpu{};
        bool hasFault = false;
        for(const VkPhysicalDevice candidate : gpus)
        {
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(candidate , nullptr , &count , nullptr);
            std::vector<VkExtensionProperties> extensions(count);
            vkEnumerateDeviceExtensionProperties(candidate , nullptr , &count , extensions.data());
            auto has = [&](const char* name){ return std::any_of(extensions.begin() , extensions.end() , [&](const VkExtensionProperties& e){ return std::strcmp(e.extensionName , name) == 0; }); };
            if(!has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME)) continue;
            gpu = candidate;
            hasFault = has(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
            break;
        }
        if(!gpu) die("no GPU with VK_NV_cooperative_vector");

        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 , &driver};
        vkGetPhysicalDeviceProperties2(gpu , &props);

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu , &familyCount , nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu , &familyCount , families.data());
        uint32_t family = 0;
        while(family < familyCount && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;

        VkPhysicalDeviceFaultFeaturesEXT fault{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
        fault.deviceFault = VK_TRUE;
        VkPhysicalDeviceCooperativeVectorFeaturesNV coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
        coop.cooperativeVector = VK_TRUE;
        coop.cooperativeVectorTraining = VK_TRUE;
        coop.pNext = hasFault ? &fault : nullptr;
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES , &coop};
        v12.bufferDeviceAddress = VK_TRUE;
        v12.shaderFloat16 = VK_TRUE;
        v12.vulkanMemoryModel = VK_TRUE;
        v12.vulkanMemoryModelDeviceScope = VK_TRUE;
        VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES , &v12};
        v11.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 , &v11};
        features.features.shaderInt64 = VK_TRUE;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        std::vector<const char*> deviceExtensions{VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME};
        if(hasFault) deviceExtensions.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO , &features};
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        deviceInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        deviceInfo.ppEnabledExtensionNames = deviceExtensions.data();
        VkDevice device{};
        check(vkCreateDevice(gpu , &deviceInfo , nullptr , &device) , "vkCreateDevice");
        VkQueue queue{};
        vkGetDeviceQueue(device , family , 0 , &queue);

        // ---------------------------------------------------------------- the size of the gradient matrix , as the driver reports it
        const auto convert = reinterpret_cast<PFN_vkConvertCooperativeVectorMatrixNV>(vkGetDeviceProcAddr(device , "vkConvertCooperativeVectorMatrixNV"));
        if(!convert) die("no vkConvertCooperativeVectorMatrixNV");
        const std::vector<float> zeros(static_cast<size_t>(N) * I , 0.0f);
        size_t matrixSize = 0;
        VkConvertCooperativeVectorMatrixInfoNV query{VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
        query.srcSize = zeros.size() * sizeof(float);
        query.srcData.hostAddress = zeros.data();
        query.pDstSize = &matrixSize;
        query.srcComponentType = VK_COMPONENT_TYPE_FLOAT32_KHR;
        query.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        query.numRows = N;
        query.numColumns = I;
        query.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
        query.srcStride = I * sizeof(float);
        query.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV;
        check(convert(device , &query) , "size of the matrix");

        const VkDeviceSize total = GUARD + matrixSize + GUARD;
        VkPhysicalDeviceCooperativeVectorPropertiesNV limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV};
        VkPhysicalDeviceProperties2 limitProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 , &limits};
        vkGetPhysicalDeviceProperties2(gpu , &limitProps);
        std::cout << "  maxCooperativeVectorComponents " << limits.maxCooperativeVectorComponents << std::endl;
        std::cout << "  " << props.properties.deviceName << " , driver " << driver.driverInfo << " , validation " << (validation ? "on" : "off")
                  << " , gradient matrix " << matrixSize << " bytes" << std::endl;

        const Buffer weights = makeBuffer(gpu , device , static_cast<VkDeviceSize>(N) * I * 2 , VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const Buffer grads = makeBuffer(gpu , device , total , VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const Buffer readback = makeBuffer(gpu , device , total , VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        // ---------------------------------------------------------------- pipeline
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(VkDeviceAddress) * 2};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &range;
        VkPipelineLayout layout{};
        check(vkCreatePipelineLayout(device , &layoutInfo , nullptr , &layout) , "vkCreatePipelineLayout");

        VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = code.size() * 4;
        moduleInfo.pCode = code.data();
        VkShaderModule module{};
        check(vkCreateShaderModule(device , &moduleInfo , nullptr , &module) , "vkCreateShaderModule");

        VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO , nullptr , 0 , VK_SHADER_STAGE_COMPUTE_BIT , module , "main" , nullptr};
        pipelineInfo.layout = layout;
        VkPipeline pipeline{};
        check(vkCreateComputePipelines(device , VK_NULL_HANDLE , 1 , &pipelineInfo , nullptr , &pipeline) , "vkCreateComputePipelines");

        // ---------------------------------------------------------------- commands
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = family;
        VkCommandPool pool{};
        check(vkCreateCommandPool(device , &poolInfo , nullptr , &pool) , "vkCreateCommandPool");
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 3;
        VkCommandBuffer cmd[3]{};
        check(vkAllocateCommandBuffers(device , &allocate , cmd) , "vkAllocateCommandBuffers");

        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd[0] , &begin);
        vkCmdFillBuffer(cmd[0] , weights.buffer , 0 , VK_WHOLE_SIZE , 0x1c001c00u);   // a small value in fp16
        vkCmdFillBuffer(cmd[0] , grads.buffer , 0 , VK_WHOLE_SIZE , PATTERN);
        barrier(cmd[0]);
        vkCmdFillBuffer(cmd[0] , grads.buffer , GUARD , matrixSize , 0u);
        barrier(cmd[0]);
        vkEndCommandBuffer(cmd[0]);

        const VkDeviceAddress push[2] = {weights.address , grads.address + GUARD};
        vkBeginCommandBuffer(cmd[1] , &begin);
        vkCmdBindPipeline(cmd[1] , VK_PIPELINE_BIND_POINT_COMPUTE , pipeline);
        vkCmdPushConstants(cmd[1] , layout , VK_SHADER_STAGE_COMPUTE_BIT , 0 , sizeof(push) , push);
        barrier(cmd[1]);
        vkCmdDispatch(cmd[1] , GROUPS_X , GROUPS_Y , 1);
        vkEndCommandBuffer(cmd[1]);

        vkBeginCommandBuffer(cmd[2] , &begin);
        barrier(cmd[2]);
        const VkBufferCopy copy{0 , 0 , total};
        vkCmdCopyBuffer(cmd[2] , grads.buffer , readback.buffer , 1 , &copy);
        barrier(cmd[2]);
        vkEndCommandBuffer(cmd[2]);

        auto submit = [&](VkCommandBuffer c)
        {
            VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            s.commandBufferCount = 1;
            s.pCommandBuffers = &c;
            VkResult r = vkQueueSubmit(queue , 1 , &s , VK_NULL_HANDLE);
            if(r == VK_SUCCESS) r = vkQueueWaitIdle(queue);
            return r;
        };

        check(submit(cmd[0]) , "fill");
        for(uint32_t i = 0 ; i < SUBMITS ; i++)
        {
            const auto start = std::chrono::steady_clock::now();
            const VkResult r = submit(cmd[1]);
            if(i == 0) std::cout << "  first dispatch : " << std::chrono::duration<double , std::milli>(std::chrono::steady_clock::now() - start).count() << " ms" << std::endl;
            if(r == VK_ERROR_DEVICE_LOST)
            {
                std::cout << "  DEVICE_LOST at submit " << i << " , guard addresses : matrix 0x" << std::hex << push[1] << " .. 0x" << push[1] + matrixSize
                          << " , weights 0x" << weights.address << std::dec << " , validation errors " << validationErrors << std::endl;
                if(hasFault) printFault(device);
                return EXIT_DEVICE_LOST;
            }
            check(r , "dispatch");
        }
        check(submit(cmd[2]) , "readback");

        void* mapped = nullptr;
        check(vkMapMemory(device , readback.memory , 0 , VK_WHOLE_SIZE , 0 , &mapped) , "vkMapMemory");
        const uint32_t* words = static_cast<const uint32_t*>(mapped);
        const size_t first = GUARD / 4 , last = (GUARD + matrixSize) / 4 , end = total / 4;
        size_t broken = 0 , written = 0;
        for(size_t w = 0 ; w < first ; w++) broken += words[w] != PATTERN;
        for(size_t w = last ; w < end ; w++) broken += words[w] != PATTERN;
        for(size_t w = first ; w < last ; w++) written += words[w] != 0u;

        std::cout << "  " << SUBMITS << " dispatches done , words written in the matrix " << written << " , words broken in the guards " << broken
                  << " , validation errors " << validationErrors << std::endl;
        return broken ? EXIT_GUARD_BROKEN : EXIT_OK;
        // the process ends here : the driver frees everything
    }
}

int main(int argc , char** argv)
{
    if(argc >= 3)
    {
        for(int i = 3 ; i < argc ; i++)
        {
            if(std::string(argv[i]) == "forward") forwardOnly = true;
            if(std::string(argv[i]) == "one") { GROUPS_X = 1; GROUPS_Y = 1; SUBMITS = 1; }
        }
        return runCase(std::atoi(argv[1]) , std::atoi(argv[2]));
    }

    // the sizes of the vectors have to be multiples of 16
    const int cases[][2] = {{64 , 320} , {128 , 160} , {128 , 272} , {128 , 288} , {128 , 320} , {128 , 416} , {128 , 592}};
    std::vector<std::string> table;
    for(const auto& c : cases)
    {
        const std::string name = std::to_string(c[0]) + " x " + std::to_string(c[1]);
        std::cout << "== " << name << std::endl;
        const std::string command = "\"\"" + std::string(argv[0]) + "\" " + std::to_string(c[0]) + " " + std::to_string(c[1]) + "\"";
        const int code = std::system(command.c_str());
        table.push_back(name + " : " + (code == EXIT_OK ? "ok" : code == EXIT_DEVICE_LOST ? "DEVICE LOST" : code == EXIT_GUARD_BROKEN ? "WRITE OUTSIDE OF THE MATRIX" : "failed , exit " + std::to_string(code)));
        if(code == EXIT_DEVICE_LOST) std::this_thread::sleep_for(std::chrono::seconds(5));   // the driver restarts the GPU
    }

    std::cout << "\n== result ( N neurons x I inputs )\n";
    for(const std::string& line : table) std::cout << line << "\n";
    return 0;
}
