#pragma once

#include "../Vulkan/vulkanContext/moxContext2.hpp"
#include <filesystem>
#include <unordered_map>
#include <fstream>
#include <cstdio>
#include <format>
#include <algorithm>
#include <optional>
#include <unordered_set>
#include "MDLLib.hpp"


namespace mox
{
    // the data that MDL::Compiler outputs : the sets of a file and the attachments of every set

    inline static const std::string moxUndefinedBehavior = "3094t030fvhj0405";

    #define MOX_GENERAL_SET_DEFAULT_INDEX 0ul

        enum class MDLOptions
        {   
            Undefined,
            None,
            Clean,
            Discard,
            Skip // no barrier for this attachment ( the resource is always in the right state )
            // thats kinda will be all , since the are no more guess for now
        };

        // PIPELINE STAGE , NOT SHADER
        enum class MDLStage
        {
            Undefined,
            Compute,
            Graphics,
            Transfer,
            RayTracing,
        };

    struct DescriptorAttachment
    {
        // source
        std::string source{moxUndefinedBehavior};
        std::string name{moxUndefinedBehavior};
        VkDescriptorType type{};
        uint32_t pingPongSystem{0};
        uint32_t pingPongIndex{0};
        // the access is stored directly as Vulkan flags , VK_ACCESS_2_NONE = undefined
        VkAccessFlags2 action{VK_ACCESS_2_NONE};
        std::vector<MDLOptions> options;
        uint32_t binding{0};
        // how many descriptors are in this binding , 1 for a simple one , more for an array
        uint32_t count{1};
    };

    struct SetData
    {
        std::string source{moxUndefinedBehavior};
        uint32_t index{0};
        // every attachment belongs to the set which is written above it in the file
        std::unordered_map<std::string , DescriptorAttachment> attachments{};
    };

    struct FileData
    {
        std::unordered_map<std::string , SetData> sets{};
        uint8_t containsPingPong{};
        uint32_t totalBindingUsage{};
        VkPipelineStageFlags2 stage{};
        VkExtent3D dispatch{1 , 1 , 1};     // the size of one work group : [dispatch: X , Y , Z]
        bool dispatchDeclared{false};
    };

    /*
    
    NOTE: SOURCES WITH ARRAYS ARE NOT SUPPORTED 
    Example is TextureHub , it has a massive amount of textures , and its not supported yet                                                                        
    
    */

}


namespace mox
{
namespace MDL
{
    class Compiler final
    {
    public:

        inline static ErrorDataOutput<FileData> Compile(const std::filesystem::path &path) noexcept
        {
            return _implCompileFile(path);
        }

        // CompileSource

        /*
        
        during the compilation , the MDL will check included files
        format:
        
        import<<index>> "path to the .smox"


        it will go to that file , the path is counted from the root of the project ( the folder with CMakeLists.txt above the .mox file )
        "include/moxSourceCluster/HRC.smox" for example
        the name of the set is the name after export in that file , and every variable of [name] is checked against it
        
        */

    private:

        inline static constexpr std::string_view StorageBuffer = "StorageBuffer";
        inline static constexpr std::string_view UniformBuffer = "UniformBuffer";
        inline static constexpr std::string_view StorageImage = "StorageImage";
        inline static constexpr std::string_view Texture = "Texture";
        inline static constexpr std::string_view ConstantBuffer = "ConstantBuffer";
        inline static constexpr std::string_view SampledImage = "SampledImage";

        inline static constexpr std::string_view ShaderRead = "ShaderRead";
        inline static constexpr std::string_view ShaderWrite = "ShaderWrite";
        inline static constexpr std::string_view ShaderBoth = "ShaderBoth";
        inline static constexpr std::string_view MemoryRead = "MemoryRead";
        inline static constexpr std::string_view MemoryWrite = "MemoryWrite";
        inline static constexpr std::string_view MemoryBoth = "MemoryBoth";
        inline static constexpr std::string_view ColorWrite = "ColorWrite";
        inline static constexpr std::string_view ColorRead = "ColorRead";
        inline static constexpr std::string_view DepthRead = "DepthRead";
        inline static constexpr std::string_view DepthBoth = "DepthBoth";
        inline static constexpr std::string_view ColorBoth = "ColorBoth";
        inline static constexpr std::string_view DepthWrite = "DepthWrite";

        inline static constexpr std::string_view PPCurrent = "CURRENT";
        inline static constexpr std::string_view PPPrev = "PREV";

        inline static constexpr std::string_view OptionNone = "none";
        inline static constexpr std::string_view OptionClean = "clean";
        inline static constexpr std::string_view OptionDiscard = "discard";
        inline static constexpr std::string_view OptionSkip = "skip";

        inline static constexpr std::string_view StageCompute = "compute";
        inline static constexpr std::string_view StageGraphics = "graphics";
        inline static constexpr std::string_view StageRayTracing = "raytracing";
        inline static constexpr std::string_view StageTransfer = "transfer";

        inline static std::unordered_map<std::string , pMDLImporter> libs{};

        inline static VkDescriptorType TranslateToDescriptorType(const std::string_view name) noexcept
        {
            if(name == StorageBuffer) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if(name == UniformBuffer || name == ConstantBuffer) return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            if(name == StorageImage) return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            if(name == Texture || name == SampledImage) return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            return VK_DESCRIPTOR_TYPE_MAX_ENUM;   // unknown name
        }

        inline static VkAccessFlags2 TranslateToAccessFlags(const std::string_view name) noexcept
        {
            if(name == ShaderRead)  return VK_ACCESS_2_SHADER_READ_BIT;
            if(name == ShaderWrite) return VK_ACCESS_2_SHADER_WRITE_BIT;
            if(name == ShaderBoth)  return VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

            if(name == MemoryRead)  return VK_ACCESS_2_MEMORY_READ_BIT;
            if(name == MemoryWrite) return VK_ACCESS_2_MEMORY_WRITE_BIT;
            if(name == MemoryBoth)  return VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

            if(name == ColorRead)   return VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
            if(name == ColorWrite)  return VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            if(name == ColorBoth)   return VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

            if(name == DepthRead)   return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            if(name == DepthWrite)  return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            if(name == DepthBoth)   return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

            return VK_ACCESS_2_NONE;   // unknown name
        }

        inline static ErrorDataOutput<pMDLImporter> _implCompileIncluder(const std::string &path) noexcept 
        {
            const auto it = libs.find(path);
            [[likely]] if (it != libs.end()) return it->second;
            ErrorDataOutput<void> error{};
            pMDLImporter lib = std::make_shared<MDLImporter>(path , error);
            MOX_CHECK_RESULT(error)
            libs.insert({path ,lib });
            return lib;
        }

        inline static const MDLOptions _implTranslateToOption(const std::string option)
        {
            if(option == OptionClean) return MDLOptions::Clean;
            if(option == OptionNone) return MDLOptions::None;
            if(option == OptionDiscard) return MDLOptions::Discard;
            if(option == OptionSkip) return MDLOptions::Skip;

            return MDLOptions::Undefined;
        }

        inline static MDLStage _implTranslateToStage(const std::string_view stage) noexcept
        {
            if(stage == StageCompute) return MDLStage::Compute;
            if(stage == StageGraphics) return MDLStage::Graphics;
            if(stage == StageRayTracing) return MDLStage::RayTracing;
            if(stage == StageTransfer) return MDLStage::Transfer;

            return MDLStage::Undefined;
        }

        inline static VkPipelineStageFlags2 _implTranslateStageToFlags(const MDLStage stage) noexcept
        {
            switch(stage)
            {
                case MDLStage::Compute: return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                case MDLStage::Graphics: return VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
                case MDLStage::RayTracing: return VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
                case MDLStage::Transfer: return VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                default: break;
            }

            return VK_PIPELINE_STAGE_2_NONE;
        }

        inline static constexpr uint32_t maxBuffer = 256;

        inline static std::string_view _implDescriptorTypeName(const VkDescriptorType type) noexcept
        {
            switch(type)
            {
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return StorageBuffer;
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return UniformBuffer;
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return StorageImage;
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return SampledImage;
                default: break;
            }

            return "Unknown";
        }

        // the closest folder above the file which has CMakeLists.txt , empty if there is no such folder
        // ( then the path of an import is counted from the working directory )
        inline static std::filesystem::path _implProjectRoot(const std::filesystem::path& file) noexcept
        {
            std::error_code error{};
            std::filesystem::path dir = std::filesystem::absolute(file , error).lexically_normal().parent_path();
            while(!error && !dir.empty())
            {
                if(std::filesystem::exists(dir / "CMakeLists.txt" , error)) return dir;
                if(dir == dir.parent_path()) break;
                dir = dir.parent_path();
            }

            return {};
        }

        // the variable of an imported set has to exist in its .smox with the same type and ping pong
        inline static ErrorDataOutput<void> _implCheckImported(const MDLImporter& importer , const DescriptorAttachment& descriptor) noexcept
        {
            const MVEDescriptorInfo* info = importer.getInfo(descriptor.name , descriptor.pingPongSystem , descriptor.pingPongIndex);
            if(!info)
            {
                if(!importer.containsAttachment(descriptor.name))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the set {} has no descriptor {}" , descriptor.source , descriptor.name));
                }

                if(!descriptor.pingPongSystem)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the descriptor {} of the set {} is a ping pong one , it needs {} or {}" , descriptor.name , descriptor.source , PPCurrent , PPPrev));
                }

                if(importer.getInfo(descriptor.name))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the descriptor {} of the set {} is not a ping pong one , remove {} / {}" , descriptor.name , descriptor.source , PPCurrent , PPPrev));
                }

                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the descriptor {} of the set {} has no {} side in the .smox" , descriptor.name , descriptor.source , descriptor.pingPongIndex ? PPCurrent : PPPrev));
            }

            if(info->dType != descriptor.type)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong type of the descriptor {} , it is {} here , but {} in the .smox of the set {}" , descriptor.name , _implDescriptorTypeName(descriptor.type) , _implDescriptorTypeName(info->dType) , descriptor.source));
            }

            return {};
        }

        inline static ErrorDataOutput<void> _implProcessAttachmentDeclaration(const std::string __declaration , DescriptorAttachment& __descriptor) noexcept
        {   
            if(__declaration.empty())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to process file , since the descriptor in the file doesnt have a declaration <<>> , descriptor name -> {}" , __descriptor.name));
            }

            const std::string errFormat = std::format("failed to process descriptor in the mox file , since the declaration <<>> has unsuitable format , declaration [[{}]] , descriptor name -> {}" , __declaration , __descriptor.name);
            const bool general = (__descriptor.source == "GENERAL");

            int32_t binding = 999;
            char access[maxBuffer];
            char state[maxBuffer];
            bool pingPong = false;

            if(general)
            {
                if(sscanf(__declaration.c_str() , "%d , %255s , %255s" , &binding , state , access) == 3)
                {
                    pingPong = true;
                }
                else if(sscanf(__declaration.c_str() , "%d , %255s" , &binding , access) != 2)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , errFormat);
                }
            }
            else
            {
                if(sscanf(__declaration.c_str() , "%255s , %255s" , state , access) == 2)
                {
                    pingPong = true;
                }
                else if(sscanf(__declaration.c_str() , "%255s" , access) != 1)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , errFormat);
                }
            }

            __descriptor.pingPongSystem = 0;
            __descriptor.pingPongIndex = 0;
            if(pingPong)
            {
                const std::string ppState = state;
                if(ppState == PPCurrent)
                {
                    __descriptor.pingPongIndex = 1;
                }
                else if(ppState != PPPrev)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , errFormat);
                }
                __descriptor.pingPongSystem = 1;
            }

            const std::string action = access;
            __descriptor.action = TranslateToAccessFlags(action);
            if(__descriptor.action == VK_ACCESS_2_NONE)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to process descriptor in the mox file , since the access [[{}]] is unknown , declaration [[{}]] , descriptor name -> {}" , action , __declaration , __descriptor.name));
            }

            __descriptor.binding = static_cast<uint32_t>(binding);
            __descriptor.count = 1;
            return {};
        }
        
        inline static ErrorDataOutput<void> _implProcessVariable( const std::string line ,DescriptorAttachment& descriptor) noexcept
        {
            char type[maxBuffer];
            char name[maxBuffer];
            char declaration[maxBuffer];
            int consumed = 0;
            // %s stops only on a space , so the name and the declaration have to be read with scansets
            if(sscanf(line.c_str() , "%255s %255[^ <] <<%255[^>]>>%n" , type , name , declaration , &consumed) == 3 && line[consumed] == '\0')
            {
                const std::string sType = type;
                const std::string sName = name;
                const std::string sDecleration = declaration;

                // the set already has source
                VkDescriptorType dType = TranslateToDescriptorType(type);
                if(dType == VK_DESCRIPTOR_TYPE_MAX_ENUM)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to process descriptor , since the format is undefined , type -> {}" , sType));
                }

                descriptor.type = dType;
                descriptor.name = sName;
                {
                    const auto result = _implProcessAttachmentDeclaration(sDecleration , descriptor);
                    MOX_CHECK_RESULT(result)
                }

                return {};
            }
            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to process line , undefined format , line -> {}" , line));
        }

        inline static ErrorDataOutput<FileData> _implCompileFile(const std::filesystem::path filePath) noexcept
        {
            if(!std::filesystem::exists(filePath))
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to compile mox file , since it doesnt exist , file -> {}" , filePath.string()));
            }

            std::ifstream file(filePath.string(), std::ios::in);
            MOX_UNLIKELY if(!file.is_open()) return std::unexpected(ErrorDataType{MOX_ERROR_TYPE_FAILED , std::format("failed to process File | {} | , due to fail at opening the file" , filePath.string())});

            std::unordered_map<std::string ,pMDLImporter> importers{};     // the key is the name of the set ( export <name> )
            std::unordered_set<std::string> importedPaths{};

            uint32_t lineNumber = 0;
            std::optional<std::string> currentOpenedSource{};
            std::optional<std::string> currentBinding{};
            bool openedBracketForSet{false};
            std::string line{};
            FileData data{};
            bool declaredExtent = false;
            /*
            
                struct SetData
                {
                    std::string source{moxUndefinedBehavior};
                    uint32_t index{0};
                    // every attachment belongs to the set which is written above it in the file
                    std::unordered_map<std::string , DescriptorAttachment> attachments{};
                };
            
            */

            const std::string fileName = filePath.string();

            while(std::getline(file , line))
            {
                lineNumber++;
                while(!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
                line.erase(0 , line.find_first_not_of(" \t")); // the spaces at the start do not matter too , so an indented [options:...] or { is fine
                if(line.empty()) continue;

                if(line.starts_with("//")) continue;

                if(line.starts_with("#include"))
                {
                    char source[maxBuffer];
                    int32_t index = -1;
                    int consumed = 0;
                    if(sscanf(line.c_str() , "#include %255[^ <] <<%d>>%n" , source , &index , &consumed) != 2 || line[consumed] != '\0' || index < 0)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong #include , expected : #include <SetName><<index>> , line -> {}" , fileName , lineNumber , line));
                    }

                    const std::string sSource = source;

                    if(sSource == "GENERAL" && static_cast<uint64_t>(index) != MOX_GENERAL_SET_DEFAULT_INDEX)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the general set has to have the index {} , but it is {}" , fileName , lineNumber , MOX_GENERAL_SET_DEFAULT_INDEX , index));
                    }

                    if(data.sets.contains(sSource))
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the set {} is already included" , fileName , lineNumber , sSource));
                    }

                    // the index of a set has to be unique , otherwise 2 sets would be bound to the same descriptor set
                    for(const auto& other : data.sets)
                    {
                        if(other.second.index == static_cast<uint32_t>(index))
                        {
                            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the index {} of the set {} is already used by the set {}" , fileName , lineNumber , index , sSource , other.second.source));
                        }
                    }

                    SetData set{};
                    set.attachments = {};
                    set.index = static_cast<uint32_t>(index);
                    set.source = sSource;

                    data.sets.insert({sSource , set});
                    continue;
                }

                if(line.starts_with("import"))
                {
                    char source[maxBuffer];
                    int32_t index = -1;
                    int consumed = 0;
                    // %n is written only if the closing quote was found
                    if(sscanf(line.c_str() , "import <<%d>> \"%255[^\"]\"%n" , &index , source , &consumed) != 2 || consumed == 0 || line[consumed] != '\0' || index < 0)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong import , expected : import<<index>> \"path\" , line -> {}" , fileName , lineNumber , line));
                    }

                    if(currentOpenedSource.has_value())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the import has to be outside of the sets , but the set {} is open" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    const std::string sPath = source;
                    const std::filesystem::path p = _implProjectRoot(filePath) / sPath;
                    const std::string fileS = p.string();
                    if(importedPaths.contains(sPath)) continue; // wont be counted as a mistake

                    const auto libResult = _implCompileIncluder(fileS);
                    if(!libResult.has_value())
                    {
                        MOX_RETURN_ERROR(libResult.error().first , std::format("File | {} | line {} : failed to import {} : {}" , fileName , lineNumber , sPath , libResult.error().second));
                    }
                    const auto imp = libResult.value();

                    const std::string setName = imp->name();

                    if(setName == "GENERAL")
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the general set can not be imported , file -> {}" , fileName , lineNumber , sPath));
                    }

                    if(data.sets.contains(setName))
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the set {} is already included" , fileName , lineNumber , setName));
                    }

                    for(const auto& other : data.sets)
                    {
                        if(other.second.index == static_cast<uint32_t>(index))
                        {
                            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the index {} of the set {} is already used by the set {}" , fileName , lineNumber , index , setName , other.second.source));
                        }
                    }

                    SetData set{};
                    set.attachments = {};
                    set.index = static_cast<uint32_t>(index);
                    set.source = setName;

                    data.sets.insert({setName , set});
                    importers.insert({setName , imp});
                    importedPaths.insert(sPath);
                    continue;
                }

                if(line.starts_with("{"))
                {
                    // the source should be declared before the brackets , for example [SceneBuffers] and then {
                    if(!currentOpenedSource)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket {{ has no set before it , expected : [SetName] and then {{" , fileName , lineNumber));
                    }

                    if(openedBracketForSet)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket {{ is opened twice , the set {} is not closed" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    openedBracketForSet = true;

                    continue;
                }

                if(line.starts_with("}"))
                {
                    if(!currentOpenedSource || !openedBracketForSet)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket }} has no opened set , every }} needs [SetName] and {{ before it" , fileName , lineNumber));
                    }

                    openedBracketForSet = false;
                    currentOpenedSource.reset();
                    currentBinding.reset();

                    continue;
                }

                if(line.starts_with("[stage:"))
                {
                    /*

                    [stage:compute] or [stage:graphics] or [stage:raytracing] or [stage:transfer]

                    */
                    char source[maxBuffer];
                    int consumed = 0;
                    if(sscanf(line.c_str() , "[stage:%255[^]]]%n" , source , &consumed) != 1 || line[consumed] != '\0')
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong stage line , expected : [stage:{}] , [stage:{}] , [stage:{}] or [stage:{}] , line -> {}" , fileName , lineNumber , StageCompute , StageGraphics , StageRayTracing , StageTransfer , line));
                    }

                    const std::string sSource = source;
                    const MDLStage stage = _implTranslateToStage(sSource);
                    if(stage == MDLStage::Undefined)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : undefined stage -> {} , expected : {} , {} , {} or {}" , fileName , lineNumber , sSource , StageCompute , StageGraphics , StageRayTracing , StageTransfer));
                    }

                    if(currentOpenedSource.has_value())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the stage has to be outside of the sets , but the set {} is open" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    if(data.stage != VK_PIPELINE_STAGE_2_NONE)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the stage is already declared , it can be only one per file" , fileName , lineNumber));
                    }

                    data.stage = _implTranslateStageToFlags(stage);
                    continue;
                }

                if(line.starts_with("[options:"))
                {
                    /*

                    StorageBuffer buffer<<CURRENT>>
                    [options:clean]
                    [options:discard]       ( one line for each option , right after the variable )

                    */
                    char source[maxBuffer];
                    int consumed = 0;
                    if(sscanf(line.c_str() , "[options:%255[^]]]%n" , source , &consumed) != 1 || line[consumed] != '\0')
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong options line , expected : [options:{}] , [options:{}] , [options:{}] or [options:{}] , line -> {}" , fileName , lineNumber , OptionClean , OptionNone , OptionDiscard , OptionSkip , line));
                    }

                    const std::string sSource = source;
                    const MDLOptions option = _implTranslateToOption(sSource);
                    if(option == MDLOptions::Undefined)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : undefined option -> {} , expected : {} , {} , {} or {}" , fileName , lineNumber , sSource , OptionClean , OptionNone , OptionDiscard , OptionSkip));
                    }

                    if(!currentOpenedSource.has_value())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the options line has no set , it has to be inside [SetName] {{ ... }} after a variable" , fileName , lineNumber));
                    }

                    if(!openedBracketForSet)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the options line has to be inside of the brackets of the set {}" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    if(!currentBinding.has_value())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the options line has no variable before it in the set {} , it has to go right after the variable" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    const auto set = data.sets.find(currentOpenedSource.value());
                    if(set == data.sets.end())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : no such set -> {}" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    const auto binding = set->second.attachments.find(currentBinding.value());
                    if(binding == set->second.attachments.end())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : no such attachment -> {} in the set {}" , fileName , lineNumber , currentBinding.value() , currentOpenedSource.value()));
                    }

                    auto& options = binding->second.options;
                    if(std::find(options.begin() , options.end() , option) != options.end())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the option {} is already set for the variable {}" , fileName , lineNumber , sSource , binding->second.name));
                    }

                    if(option != MDLOptions::None) options.push_back(option);
                    continue;
                }

                if(line.starts_with("[dispatch:"))
                {
                    /*
                        [dispatch: 8 , 8 , 1]       the size of ONE work group ( the same as [numthreads(8 , 8 , 1)] of the shader ) , once per file
                        the node divides the amount of threads that it wants by this size and gets the amount of groups
                    */
                    uint32_t x = 0 , y = 0 , z = 0;
                    int consumed = 0;
                    if(sscanf(line.c_str() , "[dispatch: %u , %u , %u]%n" , &x , &y , &z , &consumed) != 3 || line[consumed] != '\0')
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong dispatch line , expected : [dispatch: X , Y , Z] , for example [dispatch: 8 , 8 , 1] , line -> {}" , fileName , lineNumber , line));
                    }

                    if(x == 0 || y == 0 || z == 0)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the size of the work group can not be 0 , line -> {}" , fileName , lineNumber , line));
                    }

                    if(declaredExtent)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the dispatch is already declared , it can be only one per file" , fileName , lineNumber));
                    }

                    if(currentOpenedSource.has_value())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the dispatch has to be outside of the sets , but the set {} is open" , fileName , lineNumber , currentOpenedSource.value()));
                    }

                    data.dispatch = {x , y , z};
                    declaredExtent = true;
                    continue;
                }

                if(line.starts_with("["))
                {
                    char source[maxBuffer];
                    int consumed = 0;
                    if(sscanf(line.c_str() , "[%255[^]]]%n" , source , &consumed) != 1 || line[consumed] != '\0')
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong set line , expected : [SetName] or [options], line -> {}" , fileName , lineNumber , line));
                    }

                    if(currentOpenedSource)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the set {} is not closed with }} , but the set [{}] starts" , fileName , lineNumber , currentOpenedSource.value() , source));
                    }

                    const std::string sSource = source;
                    if(!data.sets.contains(sSource))
                    {
                        if(sSource != "GENERAL")
                        {
                            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : no set {} was found , it has to be included above : #include {}<<index>>" , fileName , lineNumber , sSource , sSource));
                        }

                        // GENERAL can be used without #include , it is always the index 0
                        SetData general{};
                        general.source = sSource;
                        general.index = static_cast<uint32_t>(MOX_GENERAL_SET_DEFAULT_INDEX);
                        for(const auto& other : data.sets)
                        {
                            if(other.second.index == general.index)
                            {
                                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the index {} of the general set is already used by the set {}" , fileName , lineNumber , general.index , other.second.source));
                            }
                        }
                        data.sets.insert({sSource , general});
                    }

                    currentOpenedSource = sSource;
                    currentBinding.reset();

                    continue;
                }

                // other lines are about variables

                if(!currentOpenedSource || !openedBracketForSet)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the variable has no set , it has to be inside [SetName] {{ ... }} , line -> {}" , fileName , lineNumber , line));
                }

                DescriptorAttachment descriptor{};
                descriptor.source = currentOpenedSource.value();

                {
                    const auto result = _implProcessVariable(line , descriptor );
                    if(!result.has_value())
                    {
                        // the error of the line gets the place in the file , the type stays the same
                        MOX_RETURN_ERROR(result.error().first , std::format("File | {} | line {} : {}" , fileName , lineNumber , result.error().second));
                    }
                }

                if(const auto imported = importers.find(descriptor.source); imported != importers.end())
                {
                    const auto result = _implCheckImported(*imported->second , descriptor);
                    if(!result.has_value())
                    {
                        MOX_RETURN_ERROR(result.error().first , std::format("File | {} | line {} : {}" , fileName , lineNumber , result.error().second));
                    }
                }

                SetData& set = data.sets.at(descriptor.source);

                const std::string key = DescriptorFile::AttachmentKey(descriptor.name , descriptor.pingPongSystem , descriptor.pingPongIndex);
                if(set.attachments.contains(key))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the descriptor {} is already declared in the set {}" , fileName , lineNumber , descriptor.name , set.source));
                }

                for(const auto& other : set.attachments)
                {
                    if(other.second.name == descriptor.name && !(other.second.pingPongSystem && descriptor.pingPongSystem))
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the descriptor {} is already declared in the set {} , the same name twice is allowed only for a ping pong resource ( CURRENT and PREV )" , fileName , lineNumber , descriptor.name , set.source));
                    }
                }

                if(descriptor.source == "GENERAL")
                {
                    for(const auto& other : set.attachments)
                    {
                        if(other.second.binding == descriptor.binding)
                        {
                            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the binding {} is already used in the GENERAL set by {} , descriptor -> {}" , fileName , lineNumber , descriptor.binding , other.second.name , descriptor.name));
                        }
                    }
                }

                if(descriptor.pingPongSystem) data.containsPingPong = true;
                data.totalBindingUsage++;

                set.attachments.insert({key , descriptor});
                currentBinding = key; // the options line after this variable belongs to it
            }

            if(currentOpenedSource)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | the set {} is not closed , the file ended without }}" , fileName , currentOpenedSource.value()));
            }

            if(data.stage == VK_PIPELINE_STAGE_2_NONE)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | the stage is not defined , add one of [stage:{}] , [stage:{}] , [stage:{}] , [stage:{}] to the file" , fileName , StageCompute , StageGraphics , StageRayTracing , StageTransfer));
            }

            file.close();

            data.dispatchDeclared = declaredExtent;
            return data;
        }
    };
}
}