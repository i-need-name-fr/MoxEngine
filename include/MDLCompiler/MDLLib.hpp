#pragma once

#include <functional>
#include "../Vulkan/vulkanContext/moxContext2.hpp"
#include <filesystem>
#include <unordered_map>
#include <fstream>
#include <cstdio>
#include <format>
#include <algorithm>
#include <optional>


namespace mox
{
    // the old name is kept , since NodePass and DescriptorLayout use DescriptorFile::_moxGeneralSet
    class DescriptorFile final 
    {
    public:
        inline static const std::string _moxGeneralSet = "GENERAL";

        inline static std::string AttachmentKey(const std::string& name , const uint32_t pingPongRequired , const uint32_t pingPongCurrent) noexcept
        {
            if(!pingPongRequired) return name;
            return name + "_" + std::to_string(pingPongCurrent);
        }
    };

namespace MDL
{
    struct MVEDescriptorInfo
    {
        std::string name;
        VkDescriptorType dType;
        uint32_t binding = 0; 
        uint32_t hasPingpong;
        uint32_t pingPongIndex;
    };  

    struct MVESourceSet // for multiple sets , however will be used in MDLCompiler
    {
        std::string Name;
        std::unordered_map<std::string , MVEDescriptorInfo> attachments;
    };

    enum class MVEParameterType
    {
        Int,
        Float,
        String
    };

    struct MVEParameter
    {
        std::string name;
        std::string sValue;
        float fValue;
        int32_t iValue;
        MVEParameterType type;
    };

    class MDLImporter final
    {
    public:

        SetTypicalOperators(MDLImporter)

        explicit MDLImporter(const std::filesystem::path &path , ErrorDataOutput<void>& error) noexcept
        {
            const auto result = _implAnalyzeFile(path);
            if(!result.has_value())
            {
                error = result;
                return;
            }
        }

        const std::string name() const noexcept
        {
            return __Name;
        }

        // true for a simple attachment and for any side of a ping pong one
        bool containsAttachment(const std::string name) const noexcept
        {
            return getInfo(name) || getInfo(name , 1 , 0) || getInfo(name , 1 , 1);
        }

        bool containsAttachment(const std::string name , const uint32_t pingpongIndex) const noexcept
        {
            return getInfo(name , 1 , pingpongIndex) != nullptr;
        }

        const MVEDescriptorInfo* getInfo(const std::string name , const uint32_t hasPingpong = 0 , const uint32_t pingpongIndex = 0) const noexcept
        {
            const auto it = __data.find(DescriptorFile::AttachmentKey(name , hasPingpong , pingpongIndex));
            if(it == __data.end() || it->second.hasPingpong != hasPingpong) return nullptr;
            return &it->second;
        }

        // a reference to the parameter of the importer , valid while the importer is alive
        ErrorDataOutput<std::reference_wrapper<const MVEParameter>> getParameter(const std::string& name) const noexcept
        {
            const auto it = parameters.find(name);
            if(it == parameters.end()) 
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to find a suitable parameter named {} , please check exact type of parameter required" , name));
            }
            return std::cref(it->second);
        }

        ErrorDataOutput<std::vector<MVEDescriptorInfo>> getSortedBindings() const noexcept
        {
            std::vector<MVEDescriptorInfo> infos(__data.size());

            for(const auto& [name , data] : __data)
            {
                if(data.binding >= infos.size()) MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to sort binding , since the binding has unsupported index , Name -> {}" , __Name ));
                infos[data.binding] = data;
                // the name without _0 / _1 , the side is in pingPongIndex
                infos[data.binding].name = data.hasPingpong ? name.substr(0 , name.size() - 2) : name;
            }
            
            return infos;
        }

        ~MDLImporter() = default;

    private:

        std::string __Name = {};
        std::unordered_map<std::string , MVEDescriptorInfo> __data{};
        std::unordered_map<std::string , MVEParameter> parameters;

        inline static VkDescriptorType TranslateToDescriptorType(const std::string_view name) noexcept
        {
            if(name == StorageBuffer) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if(name == UniformBuffer || name == ConstantBuffer) return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            if(name == StorageImage) return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            if(name == Texture || name == SampledImage) return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            if(name == Sampler) return VK_DESCRIPTOR_TYPE_SAMPLER;
            if(name == AccelerationStructure) return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            return VK_DESCRIPTOR_TYPE_MAX_ENUM;   // unknown name
        }

        [[nodiscard]] ErrorDataOutput<MVEParameter> _implProcessParameter(const std::string& line , const std::string& fileName , const uint32_t lineCount) const noexcept
        {

            char name[maxBuffer];
            char sValue[maxBuffer];
            MVEParameter info{};
            int consumed = 0;

            // %n is written only if everything before it has matched , so line[consumed] == '\0' means the whole line
            const auto matched = [&](const int result) { return result == 2 && consumed > 0 && line[consumed] == '\0'; };

            if(matched(sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , \"%255[^\"]\" )]%n" , name , sValue , &consumed)))
            {
                info.type = MVEParameterType::String;
                info.sValue = sValue;
            }
            // int goes before float , since %f reads "5" too
            else if(consumed = 0; matched(sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , %d )]%n" , name , &info.iValue , &consumed)))
            {
                info.type = MVEParameterType::Int;
            }
            else if(consumed = 0; matched(sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , %f )]%n" , name , &info.fValue , &consumed)))
            {
                info.type = MVEParameterType::Float;
                info.iValue = 0; // the int attempt above has already written the part before the dot
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong parameter line , expected : [Parameter( name , value )] , where value is int , float or \"string\" , line -> {}" , fileName , lineCount , line));
            }

            info.name = name;
            return info;
        }

        inline static constexpr std::string_view StorageBuffer = "StorageBuffer";
        inline static constexpr std::string_view UniformBuffer = "UniformBuffer";
        inline static constexpr std::string_view StorageImage = "StorageImage";
        inline static constexpr std::string_view Texture = "Texture";
        inline static constexpr std::string_view ConstantBuffer = "ConstantBuffer";
        inline static constexpr std::string_view SampledImage = "SampledImage";
        inline static constexpr std::string_view Sampler = "Sampler";
        inline static constexpr std::string_view AccelerationStructure = "AccelerationStructure";

        inline static constexpr std::string_view PPCurrent = "CURRENT";
        inline static constexpr std::string_view PPPrev = "PREV";

        inline static constexpr uint32_t maxBuffer = 256;

        ErrorDataOutput<void> _implAnalyzeFile(const std::filesystem::path &path)
        {
            const std::string fileName = path.string();

            if(!std::filesystem::exists(path)) MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to find file for MDLLib , path -> {}" , fileName));

            std::ifstream file(fileName , std::ios::in);
            if(!file.is_open()) MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to open file for MDLLib , path -> {}" , fileName));

            std::string line;

            /*
            
            the format :

            export <name>
            {
                StorageImage <name>
                StorageImage <name><<PREV>> or <name><<CURRENT>>
            }

            the binding is the order of the lines

            [Parameter( name , value )] can be on any line , value is int , float or "string" , it takes no binding

            */

            bool exportDeclared = false;
            bool closedBrackets = true;
            bool blockFinished = false;
            uint32_t lineCount = 0;
            uint32_t currentBinding = 0;
            while(std::getline(file , line))
            {
                lineCount++;
                while(!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
                line.erase(0 , line.find_first_not_of(" \t")); // the spaces at the start do not matter too , so an indented [options:...] or { is fine

                if(line.empty() || line.starts_with("//")) continue;

                if(line.starts_with("[Parameter"))
                {
                    const auto result = _implProcessParameter(line , fileName , lineCount);
                    MOX_CHECK_RESULT(result)

                    const MVEParameter& parameter = result.value();
                    if(!parameters.insert({parameter.name , parameter}).second)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the parameter {} is declared twice" , fileName , lineCount , parameter.name));
                    }

                    continue;
                }

                if(line.starts_with("export"))
                {
                    char buffer[maxBuffer];
                    int consumed = 0;
                    // %*[ \t] requires at least one space after export
                    if(sscanf(line.c_str() , "export%*[ \t]%255s%n" , buffer , &consumed) != 1 || line[consumed] != '\0')
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : wrong export line , expected : export <name> , line -> {}" , fileName , lineCount , line));
                    }

                    if(exportDeclared)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the export is already declared as {} , it can be only one per file" , fileName , lineCount , __Name));
                    }

                    __Name = buffer;
                    exportDeclared = true;
                    continue;
                }

                if(line == "{")
                {
                    if(!exportDeclared)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket {{ has no export before it , expected : export <name> and then {{" , fileName , lineCount));
                    }

                    if(!closedBrackets || blockFinished)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket {{ is opened twice , the export {} can have only one block" , fileName , lineCount , __Name));
                    }

                    closedBrackets = false;
                    continue;
                }

                if(line == "}")
                {
                    if(closedBrackets)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket }} has no opened {{ before it" , fileName , lineCount));
                    }

                    closedBrackets = true;
                    blockFinished = true;
                    continue;
                }

                if(closedBrackets)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the variable has to be inside export <name> {{ ... }} , line -> {}" , fileName , lineCount , line));
                }

                char type[maxBuffer];
                char name[maxBuffer];
                char side[maxBuffer];
                int32_t pingpongIndex = 0;
                int consumed = 0;
                bool hasPingpong = false;

                if(sscanf(line.c_str() , "%255s %255[^ \t<>] << %255[^ \t<>] >>%n" , type , name , side , &consumed) == 3 && consumed > 0 && line[consumed] == '\0')
                {
                    const std::string_view sSide = side;
                    if(sSide != PPPrev && sSide != PPCurrent)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : unknown ping pong side -> {} , expected : {} or {}" , fileName , lineCount , sSide , PPPrev , PPCurrent));
                    }

                    pingpongIndex = (sSide == PPCurrent) ? 1 : 0;
                    hasPingpong = true;
                }
                else
                {
                    consumed = 0;
                    if(sscanf(line.c_str() , "%255s %255[^ \t<>]%n" , type , name , &consumed) != 2 || line[consumed] != '\0')
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : unsupported format , expected : <Type> <name> , <Type> <name><<{}>> or <Type> <name><<{}>> , line -> {}" , fileName , lineCount , PPPrev , PPCurrent , line));
                    }
                }

                const std::string sName = name;
                const VkDescriptorType dType = TranslateToDescriptorType(type);
                if(dType == VK_DESCRIPTOR_TYPE_MAX_ENUM)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : unknown descriptor type -> {} , expected : {} , {} , {} , {} , {} , {} , {} or {}" , fileName , lineCount , type , StorageBuffer , UniformBuffer , ConstantBuffer , StorageImage , Texture , SampledImage , Sampler , AccelerationStructure));
                }

                if(hasPingpong ? __data.contains(sName) : (containsAttachment(sName , 0) || containsAttachment(sName , 1)))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the descriptor {} is declared both with and without {} / {}" , fileName , lineCount , sName , PPPrev , PPCurrent));
                }

                if(hasPingpong)
                {
                    const MVEDescriptorInfo* otherSide = getInfo(sName , 1 , 1 - pingpongIndex);
                    if(otherSide && otherSide->dType != dType)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the ping pong descriptor {} has a different type on its other side" , fileName , lineCount , sName));
                    }
                }

                const std::string key = DescriptorFile::AttachmentKey(sName , hasPingpong , pingpongIndex);

                const auto it = __data.find(key);
                if(it != __data.end())
                {
                    if(it->second.dType != dType)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the descriptor {} is already declared with another type" , fileName , lineCount , sName));
                    }

                    continue; // the same descriptor again , it does not take a new binding
                }

                MVEDescriptorInfo info{};
                info.binding = currentBinding;
                info.dType = dType;
                info.hasPingpong = hasPingpong;
                info.pingPongIndex = static_cast<uint32_t>(pingpongIndex);
                __data.insert({key , info});

                currentBinding++;
            }

            if(!exportDeclared)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | no export was found , expected : export <name>" , fileName));
            }

            if(!closedBrackets)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | the export {} is not closed , the file ended without }}" , fileName , __Name));
            }

            if(!blockFinished)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | the export {} has no block {{ ... }}" , fileName , __Name));
            }

            return {};
        }
    };

    MOX_DECLARE_PTR_STRUCTURE(MDLImporter)
}
}