#pragma once

#include "../moxNode/NodePass.hpp"
#include "../MDLCompiler/MDLNodeLib.hpp"

namespace mox
{
namespace utils
{

    // declared here : NodeChild.hpp includes this file , not the other way around
    using ConditionFunction = std::function<bool(const GeneralFeatures&)>;
    class NodeRegister 
    {
    public:

        MOX_NO_DISCARD inline static ErrorDataOutput<std::shared_ptr<NodePass>> CreateNode(moxContext2* context , const MDL::MDLNode& node , const std::string& name , ConditionFunction condition = {}) noexcept
        {
            const auto it = functions.find(name);
            if(it == functions.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create Node , with name {} , since it wasnt registered" , name));
            }

            return it->second(context , node , std::move(condition));
        }


    protected:

        inline static std::unordered_map<std::string , std::function<std::shared_ptr<NodePass>(moxContext2*, const MDL::MDLNode& , ConditionFunction&&)>> functions;
        
    };

    template<typename T>
    concept NodeConvertable = std::derived_from<T , NodePass> && requires
    {
        {T::Name} -> std::convertible_to<const std::string&>;
    };
    
    template<NodeConvertable T>
    class NodeRegistration final : public NodeRegister
    {   
    public:

        explicit NodeRegistration()
        {
            if(functions.contains(T::Name)) return;

            std::function<std::shared_ptr<NodePass>(moxContext2*, const MDL::MDLNode& , ConditionFunction&&)> func = [](moxContext2* context , const MDL::MDLNode& node , ConditionFunction&& condition) -> std::shared_ptr<NodePass>
            {
                if(condition) return std::make_shared<T>(context , node , std::move(condition));
                return std::make_shared<T>(context , node);
            };

            functions.insert({T::Name , func});
        }
    };

    #define MOX_REGISTRATE_NODE_CHILD(T) inline ::mox::utils::NodeRegistration<T> T##TemplateRegistration__{};
}
}