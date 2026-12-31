#pragma once

#include <iostream>
#include <vector>
#include <optional>
#include "../Vulkan/vulkanContext/moxContext2.hpp"

namespace mox
{
namespace MDL
{

    enum class MDLNodeParameterType
    {
        Undefined,
        String,
        Integer,
        Float
    };

    struct MDLNodeParameter
    {
        std::string name;
        std::optional<std::string> sValue;
        std::optional<uint32_t> iValue;
        std::optional<float> fValue;
        MDLNodeParameterType type;
    };

    struct MDLNodeIndirectData
    {
        std::string BufferName;
        std::string BufferSource;
    };

    enum class MDLPushConstantType
    {
        Undefined,
        Integer,
        Float,
        BasedOnSource
    };

    struct MDLNodePushConstant
    {   
        MDLPushConstantType type;
        std::string pushConstantSource;
        std::string pushConstantName;
        uint32_t iValue;
        float fValue;
    };

    enum class MDLNodeType
    {
        Undefined,
        Unique, 
        Compute,
        Typical,
        Multipass
    };

    enum class MDLNodePathType
    {
        Undefined,
        Short,
        Full
    };

    struct MDLNodePath
    {
        MDLNodePathType type{};
        std::optional<std::string> shaderShortPath;
        std::optional<std::string> shaderFullPath;
        std::optional<std::string> moxPath;
        std::string fileName;
    };

    struct MDLNode
    {
        std::string name; // name of the node
        std::unordered_map<std::string , MDLNodePath> nodePathes;

        std::optional<std::string> sharedMoxFile; // for multiple shaders that use only one mox barrier

        std::unordered_map<std::string , MDLNodeParameter> parameters;
        std::optional<MDLNodeIndirectData> indirectData;
        std::optional<MDLNodePushConstant> pushConstant;
        MDLNodeType type{};
    };

    inline static const std::string MDLDefaultShaderName = "__MOX_MDL_DEFAULT_SHADER__";

    // the system here is pretty simple 
    // the node might not have a a single shader path
    // therefore we can provide a general Mox barriers file
    // and other shader pathes are provided from Parameter() 


    class MDLNodeCompiler final 
    {   
    public:

        // ask for a node 

        SetTypicalOperators(MDLNodeCompiler)
        explicit MDLNodeCompiler(const std::filesystem::path& path) 
        {
            const auto result = _implCompileFile(path);
            if(!result.has_value())
            {
                engineLogger(result);
                compileError = result.error();
                nodes.clear();   // a half read file must not be used
                familyName.clear();
            }
        }

        // empty : the file was compiled . there is no throw , the caller has to check it
        const std::optional<ErrorDataType>& GetError() const noexcept
        {
            return compileError;
        }

        const std::string& GetName() const noexcept
        {
            return familyName;    
        }

        std::vector<MDLNode> nodes{};

        ~MDLNodeCompiler() = default;

    private:

        std::string familyName{};
        std::optional<ErrorDataType> compileError{};
        
        inline static const std::string AttributeUniqueNode = "__unique__";
        inline static const std::string AttributeComputeNode = "__compute__";
        inline static const std::string AttributeTypicalNode = "__typical__";
        inline static const std::string AttributeMultiPassNode = "__multipass__";

        inline static const std::string NodeStructureIndirectData = "IndirectData";
        inline static const std::string NodeStructurePathCombined = "Path"; // will be like < Shader , Mox file > 
        inline static const std::string NodeStructureMoxShaderPath = "MoxPath"; // not required tbn
        
        inline static const std::string NodeStructurePushConstantData = "PushConstantData";
        inline static const std::string NodeStructurePushConstant = "PushConstant";

        [[gnu::cold]] inline static ErrorDataOutput<std::string> _implProcessFamily(const std::string& line) noexcept
        {
            char name[256];
            int consumed = 0;
            if(std::sscanf(line.c_str() , "Family %255s%n" , name , &consumed) != 1 || line[consumed] != '\0')
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong Family line , expected : Family Name , line -> {}" , line));
            }

            return std::string(name);
        }

        inline static ErrorDataOutput<MDLNodeParameter> _implAnalyzeParameter(const std::string line) noexcept
        {
            if(line.empty()) MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , "failed to process the Parameter , since the line is empty");
            // the format here is [Parameter( <name> , value)]
            // [Parameter(MoxNRC , 0.0f)] or "" or 0

            MDLNodeParameter parameter{};

            char name[256];
            uint32_t iValue;
            char cValue[256];
            float fValue;
            int consumed = 0;

            // %n is written only if everything before it has matched , so line[consumed] == '\0' means the whole line
            const auto matched = [&](const int result , const int expected) { return result == expected && consumed > 0 && line[consumed] == '\0'; };

            if(matched(std::sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , \"%255[^\"]\" )]%n" , name , cValue , &consumed) , 2))
            {
                parameter.type = MDLNodeParameterType::String;
                parameter.sValue = cValue;
            }
            // %255[...] needs at least 1 symbol , so the empty string is a separate case
            else if(consumed = 0; matched(std::sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , \"\" )]%n" , name , &consumed) , 1))
            {
                parameter.type = MDLNodeParameterType::String;
                parameter.sValue = "";
            }
            // int goes before float , since %f reads "5" too
            else if(consumed = 0; matched(std::sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , %u )]%n" , name , &iValue , &consumed) , 2))
            {
                parameter.type = MDLNodeParameterType::Integer;
                parameter.iValue = iValue;
            }
            else if(consumed = 0; matched(std::sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , %f )]%n" , name , &fValue , &consumed) , 2))
            {
                parameter.type = MDLNodeParameterType::Float;
                parameter.fValue = fValue;
            }
            // 0.5f
            else if(consumed = 0; matched(std::sscanf(line.c_str() , "[Parameter( %255[^\" \t,()] , %ff )]%n" , name , &fValue , &consumed) , 2))
            {
                parameter.type = MDLNodeParameterType::Float;
                parameter.fValue = fValue;
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong Parameter line , expected : [Parameter( name , value )] , line -> {}" , line));
            }
            parameter.name = name;

            return parameter;
        }

        [[gnu::cold]] inline static ErrorDataOutput<MDLNodePushConstant> _implAnalyzePushConstant(const std::string& line) noexcept
        {
            MDLNodePushConstant info{};

            // PushConstantData = mostly will be for parameters that are in the source cluster
            // PushConstant = 0.0f 

            if(line.starts_with("PushConstantData"))
            {
                info.type = MDLPushConstantType::BasedOnSource;

                char name[256];
                char source[256];
                int consumed = 0;
                if(std::sscanf(line.c_str() , "PushConstantData = %255[^. \t].%255[^. \t]%n" , source , name , &consumed) == 2 && line[consumed] == '\0')
                {
                    info.pushConstantName = name;
                    info.pushConstantSource = source;
                }
                else [[unlikely]]
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong PushConstantData line , expected : PushConstantData = Source.name , line -> {}" , line));
                }
            }
            else if(line.starts_with("PushConstant"))
            {
                float fValue;
                uint32_t iValue;
                int consumed = 0;
                const auto matched = [&](const int result) { return result == 1 && consumed > 0 && line[consumed] == '\0'; };

                // int goes before float , since %f reads "5" too
                if(matched(std::sscanf(line.c_str() , "PushConstant = %u%n" , &iValue , &consumed)))
                {
                    info.iValue = iValue;
                    info.type = MDLPushConstantType::Integer;
                }
                else if(consumed = 0; matched(std::sscanf(line.c_str() , "PushConstant = %f%n" , &fValue , &consumed)))
                {
                    info.fValue = fValue;
                    info.type = MDLPushConstantType::Float;
                }
                // 0.5f
                else if(consumed = 0; matched(std::sscanf(line.c_str() , "PushConstant = %ff%n" , &fValue , &consumed)))
                {
                    info.fValue = fValue;
                    info.type = MDLPushConstantType::Float;
                }
                else [[unlikely]]
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong PushConstant line , expected : PushConstant = value , line -> {}" , line));
                }
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("undefined push constant line , expected : PushConstant or PushConstantData , line -> {}" , line));
            }

            return info;
        }

        inline static ErrorDataOutput<MDLNodeIndirectData> _implProcessIndirect(const std::string& line) noexcept
        {
            MDLNodeIndirectData info{};

            char name[256];
            char source[256];

            int consumed = 0;

            if(std::sscanf(line.c_str() , "IndirectData = %255[^. \t].%255[^. \t]%n" , source , name , &consumed) == 2 && line[consumed] == '\0')
            {
                info.BufferName = name;
                info.BufferSource= source;
            }
            else
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong IndirectData line , expected : IndirectData = Source.name , line -> {}" , line));
            }


            return info;
        }

        inline static ErrorDataOutput<MDLNodePath> _implProcessNodePath(const std::string& line , const MDLNodeType& type) noexcept
        {
            MDLNodePath info{};

            char path[256];
            char moxPath[256];
            int consumed = 0;
            const auto matched = [&](const int result , const int expected) { return result == expected && consumed > 0 && line[consumed] == '\0'; };

            const bool onlyShader = matched(std::sscanf(line.c_str() , "Path = < \"%255[^\"]\" >%n" , path , &consumed) , 1);
            consumed = 0;
            const bool shaderAndMox = !onlyShader && matched(std::sscanf(line.c_str() , "Path = < \"%255[^\"]\" , \"%255[^\"]\" >%n" , path , moxPath , &consumed) , 2);

            if(type == MDLNodeType::Multipass)
            {
                // only full paths , with only the shader the mox file comes from the shared MoxPath
                if(!shaderAndMox && !(onlyShader && std::filesystem::path(path).extension() == ".hlsl")) [[unlikely]]
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong Path line of a multipass node , expected : Path = <\"shader.hlsl\"> or Path = <\"shader.hlsl\" , \"mox\"> , line -> {}" , line));
                }

                info.type = MDLNodePathType::Full;
                info.shaderFullPath = path;
                if(shaderAndMox) info.moxPath = moxPath;
                info.fileName = (std::filesystem::path(path).stem()).string();
            }
            else if(onlyShader)
            {
                info.type = MDLNodePathType::Short;
                info.shaderShortPath = path;
                info.fileName = MDLDefaultShaderName; // since the shader is NOT in multipass type , which means he is the only one
            }
            else if(shaderAndMox)
            {
                info.type = MDLNodePathType::Full;
                info.moxPath = moxPath;
                info.shaderFullPath = path;
                info.fileName = MDLDefaultShaderName; // one shader , the same as in the short format
            }
            else [[unlikely]]
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong Path line , expected : Path = <\"shader\"> or Path = <\"shader\" , \"mox\"> , line -> {}" , line));
            }

            return info;
        }

        inline static ErrorDataOutput<void> _implAnalyzeBindings(MDLNode& currentNode , const std::string& line) noexcept
        {

            // the line can be
            // IndirectData = SWAMP.indirect for example

            // (line.starts_with(""))

            if(line.starts_with("Push"))
            {
                if(currentNode.type == MDLNodeType::Multipass)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("push constants are not supported for a multipass node , node -> {} , line -> {}" , currentNode.name , line));
                }

                if(currentNode.pushConstant.has_value())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the node {} already has a push constant , only one is allowed per node , line -> {}" , currentNode.name , line));
                }

                const auto result = _implAnalyzePushConstant(line);
                MOX_CHECK_RESULT(result)
                currentNode.pushConstant = result.value();
                return {};
            }
            else if(line.starts_with("Indirect"))
            {
                if(currentNode.indirectData.has_value())
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the node {} already has an IndirectData , only one is allowed per node , line -> {}" , currentNode.name , line));
                }

                const auto result = _implProcessIndirect(line);
                MOX_CHECK_RESULT(result)
                currentNode.indirectData = result.value();
                return {};
            }
            else if(line.starts_with("Path"))
            {
                const auto result = _implProcessNodePath(line , currentNode.type);
                MOX_CHECK_RESULT(result)

                const auto& data = result.value();

                {
                    const auto it = currentNode.nodePathes.find(data.fileName);
                    if(it != currentNode.nodePathes.end())
                    {
                        // the same path can be declared again , but it has to match the previous one
                        const auto& old = it->second;
                        if(old.shaderShortPath != data.shaderShortPath || old.shaderFullPath != data.shaderFullPath || old.moxPath != data.moxPath)
                        {
                            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the node {} already has a different path for this shader , line -> {}" , currentNode.name , line));
                        }
                    }
                }

                if(currentNode.type != MDLNodeType::Multipass && !currentNode.nodePathes.empty() && !currentNode.nodePathes.contains(data.fileName))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("only a multipass node can have several shaders , node -> {} , line -> {}" , currentNode.name , line));
                }

                currentNode.nodePathes.insert({data.fileName , data});
                return {};
            }
            else if(line.starts_with("MoxPath"))
            {

                if(currentNode.type != MDLNodeType::Multipass)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("only a multipass node can declare a MoxPath , node -> {} , line -> {}" , currentNode.name , line));
                }

                char path[256];
                int consumed = 0;
                if(std::sscanf(line.c_str() , "MoxPath = \"%255[^\"]\"%n" , path , &consumed) == 1 && consumed > 0 && line[consumed] == '\0')
                {
                    currentNode.sharedMoxFile = path;
                }
                else
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong MoxPath line , expected : MoxPath = \"path\" , line -> {}" , line));
                }
                return {};
            }
            else if(line.starts_with("[Parameter"))
            {

                const auto result = _implAnalyzeParameter(line);
                MOX_CHECK_RESULT(result)

                if(currentNode.parameters.contains(result.value().name))
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("the parameter {} is already declared in the node {} , line -> {}" , result.value().name , currentNode.name , line));
                }

                currentNode.parameters.insert({result.value().name , result.value()});
                return {};
            }

            // MoxPath = __shared__ ""
            // Path = <"NRC/apply"> is a short format
            // Path = <"NRC/apply.hlsl" , "NRC/applyMOX.mox"> if the path is different
            // also if the Node is __multipass__ , only full path are supported
            // Parameter same as always

            MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("unsupported line in the node {} , line -> {}" , currentNode.name , line));
        }

        [[gnu::cold]] inline static MDLNodeType _implStringToNodeType(const std::string& data ) noexcept
        {
            if(data == AttributeMultiPassNode) return MDLNodeType::Multipass;
            if(data == AttributeComputeNode) return MDLNodeType::Compute;
            if(data == AttributeTypicalNode) return MDLNodeType::Typical;
            if(data == AttributeUniqueNode) return MDLNodeType::Unique;

            return MDLNodeType::Undefined;
        }

        inline static ErrorDataOutput<MDLNode> _implProcessNode(const std::string& line) noexcept
        {
            MDLNode node{};

            char name[256];
            char type[256];
            int consumed = 0;
            if(std::sscanf(line.c_str() , "Node %255s %255s%n" , type , name , &consumed) != 2 || line[consumed] != '\0')
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("wrong Node line , expected : Node __attribute__ Name , line -> {}" , line));
            }

            node.type = _implStringToNodeType(type);
            if(node.type == MDLNodeType::Undefined)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("undefined attribute -> {} , expected : {} , {} , {} or {} , line -> {}" , type , AttributeComputeNode , AttributeTypicalNode , AttributeUniqueNode , AttributeMultiPassNode , line));
            }

            node.name = name;

            return node;
        }

        inline constexpr static int32_t MDLNoCurrentNode = -1;

        ErrorDataOutput<void> _implCompileFile(const std::filesystem::path& path) noexcept
        {
            const std::string fileName = path.string();

            if(!std::filesystem::exists(path))
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to compile the node file , since it doesnt exist , file -> {}" , fileName));
            }

            std::ifstream file(fileName , std::ios::in);
            if(!file.is_open())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED , std::format("failed to process File | {} | , due to fail at opening the file" , fileName));
            }

            std::string line;
            bool openedBrackets{false};
            int32_t currentNode = MDLNoCurrentNode;
            uint32_t lineNumber = 0;

            while(std::getline(file , line))
            {
                lineNumber++;

                while(!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
                line.erase(0 , line.find_first_not_of(" \t")); // the spaces at the start do not matter too , so an indented [options:...] or { is fine
                if(line.empty()) continue;

                if(line.starts_with("//")) continue;

                if(line.starts_with("Family"))
                {
                    if(currentNode != MDLNoCurrentNode)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : Family has to be outside of the nodes , node -> {}" , fileName , lineNumber , nodes[currentNode].name));
                    }

                    if(!familyName.empty())
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the family is already declared -> {}" , fileName , lineNumber , familyName));
                    }

                    const auto result = _implProcessFamily(line);
                    if(!result.has_value())
                    {
                        MOX_RETURN_ERROR(result.error().first , std::format("File | {} | line {} : {}" , fileName , lineNumber , result.error().second));
                    }
                    familyName = result.value();
                    continue;
                }

                if(line.starts_with("Node"))
                {

                    if(currentNode != MDLNoCurrentNode)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the node {} is not finished , it needs {{ ... }} before the next node" , fileName , lineNumber , nodes[currentNode].name));
                    }

                    const auto result = _implProcessNode(line);
                    if(!result.has_value())
                    {
                        MOX_RETURN_ERROR(result.error().first , std::format("File | {} | line {} : {}" , fileName , lineNumber , result.error().second));
                    }
                    const auto& node = result.value();

                    if(!nodes.empty())
                    {
                        for(auto& n : nodes)
                        {
                            if(n.name == node.name)
                            {
                                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the node {} is already declared" , fileName , lineNumber , node.name));
                            }
                        }
                    }

                    currentNode = nodes.size();
                    nodes.push_back(node);
                    continue;
                }
                else if(line == "{")
                {

                    if(currentNode == MDLNoCurrentNode)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket {{ has no node before it" , fileName , lineNumber));
                    }

                    if(openedBrackets)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket {{ is opened twice , the node {} is not closed" , fileName , lineNumber , nodes[currentNode].name));
                    }

                    openedBrackets = true;
                    continue;
                }
                else if(line == "}")
                {
                    if(!openedBrackets || currentNode == MDLNoCurrentNode)
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the bracket }} has no opened node" , fileName , lineNumber));
                    }

                    // a path without its own mox file needs the shared one
                    const MDLNode& node = nodes[currentNode];
                    if(node.type == MDLNodeType::Multipass && !node.sharedMoxFile.has_value())
                    {
                        for(const auto& [shader , nodePath] : node.nodePathes)
                        {
                            if(!nodePath.moxPath.has_value())
                            {
                                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the shader {} of the node {} has no mox file , give it in Path or declare a MoxPath" , fileName , lineNumber , shader , node.name));
                            }
                        }
                    }

                    openedBrackets = false;
                    currentNode = MDLNoCurrentNode;
                    continue;
                }

                if(!openedBrackets || currentNode == MDLNoCurrentNode)
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | line {} : the line has to be inside of the brackets of a node , line -> {}" , fileName , lineNumber , line));
                }

                const auto result = _implAnalyzeBindings(nodes[currentNode] , line);
                if(!result.has_value())
                {
                    MOX_RETURN_ERROR(result.error().first , std::format("File | {} | line {} : {}" , fileName , lineNumber , result.error().second));
                }
            }

            if(currentNode != MDLNoCurrentNode)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | the node {} is not finished , the file ended without {}" , fileName , nodes[currentNode].name , openedBrackets ? "}" : "{ ... }"));
            }

            if(familyName.empty())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | has no Family , expected : Family Name" , fileName));
            }

            if(nodes.empty())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("File | {} | has no nodes" , fileName));
            }

            file.close();
            return {};
        }

    };

    MOX_DECLARE_PTR_STRUCTURE(MDLNodeCompiler)
}
}