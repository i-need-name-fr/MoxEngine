#include <algorithm>
#include <unordered_set>
#include "NodeChild.hpp"


namespace mox
{
namespace utils
{

    class NodeFamily 
    {
    public:

        SetTypicalOperators(NodeFamily)

        struct CreateInfo
        {   
            moxContext2* context;
            std::filesystem::path path;
            ConditionFunction function{};                                    // of every node which is not in the map
            std::unordered_map<std::string , ConditionFunction> conditions{};   // name of the node -> its own condition
            std::unordered_set<std::string> skip{};                            // the nodes which this build does not create
        };

        explicit NodeFamily(const CreateInfo info)
        {
            this->context = info.context;
            const auto& result = _implInit(info);
            if(!result.has_value())
            {
                Destroy();
                MVE_LOG(result)
                THROW_MESSAGE;
            }
        }

        inline static const VkExtent3D ThreadsFor(VkExtent2D extent) noexcept
        {
            return VkExtent3D{extent.width , extent.height , 1};
        }

        // add a dispatch size (name , VkExtent3D)

        ErrorDataOutput<void> setupDispatch(const std::string& name, const VkExtent3D dispatch) noexcept
        {

            if(skipped.contains(name)) return {};

            auto it = nodeChildren.find(name);
            if(it == nodeChildren.end())
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to set dispatch for NodeFamily -> {} , since the Node requested is not on the list  ,Name: {}" , compiler->GetName() , name));
            }

            it->second->setDispatch(dispatch);

            return {};
        }

        NodeChild* getNode(const std::string& name) const
        {
            const auto it = nodeChildren.find(name);
            if(it != nodeChildren.end()) return it->second.get();
            if(skipped.contains(name)) return nullptr;

            engineLogger(ErrorDataType{MOX_ERROR_TYPE_CRITICAL , std::format("NodeFamily -> {} has no node named -> {}" , compiler->GetName() , name)});
            THROW_MESSAGE;
        }

        // execute passes

        ErrorDataOutput<void> Execute(VkCommandBuffer& cmd) noexcept
        {

            [[unlikely]] if(!cmd)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to execute NodeFamily named -> {} , since the CommandBuffer is nullptr" , compiler->GetName()));
            }

            for(auto& node : requiredOrder)
            {
                [[unlikely]] if(!node) 
                {
                    MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to execute the pass , since the NodeFamily named -> {} , contains nullptr node" , compiler->GetName()));
                }

                const auto result = node->executePass(cmd);
                MOX_CHECK_RESULT(result)
            }

            return {};
        }

        const std::string GetName() const noexcept
        {
            [[unlikely]] if(!compiler) return {};
            return compiler->GetName();
        }

        std::vector<NodeChild*> requiredOrder{};

        ~NodeFamily() noexcept
        {
            Destroy();
        }

    private:

        
        void Destroy() noexcept
        {
            compiler = nullptr;
            context = nullptr;
            nodeChildren = {};
        }

        MDL::pMDLNodeCompiler compiler{};
        std::unordered_map<std::string , pNodeChild> nodeChildren{};
        moxContext2* context;
        std::unordered_set<std::string> skipped{};

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit(const CreateInfo& input) noexcept
        {
            compiler = std::make_shared<MDL::MDLNodeCompiler>(input.path);
            if(const auto& error = compiler->GetError())
            {
                return std::unexpected(*error);
            }

            skipped = input.skip;

            // a name in the map or in the skip list which is not in the file is a mistake
            const auto isNode = [&](const std::string& name) -> bool
            {
                return std::ranges::any_of(compiler->nodes , [&](const MDL::MDLNode& node){return node.name == name;});
            };
            for(const auto& [name , function] : input.conditions)
            {
                if(!isNode(name)) MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeFamily -> {} : there is a condition for the unknown node -> {}" , compiler->GetName() , name));
            }
            for(const auto& name : input.skip)
            {
                if(!isNode(name)) MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("NodeFamily -> {} : the unknown node is skipped -> {}" , compiler->GetName() , name));
            }

            // the constructors of the nodes throw , and this function is noexcept
            try
            {
                for(const MDL::MDLNode& node : compiler->nodes)
                {
                    if(input.skip.contains(node.name)) continue;

                    const auto own = input.conditions.find(node.name);
                    const ConditionFunction condition = own != input.conditions.end() ? own->second : input.function;

                    if(node.type == MDL::MDLNodeType::Multipass || node.type == MDL::MDLNodeType::Unique)
                    {

                        const auto result = NodeRegister::CreateNode(context , node , node.name , condition);
                        MOX_CHECK_RESULT(result)

                        pNodeChild child = std::dynamic_pointer_cast<NodeChild>(result.value());
                        if(!child)
                        {
                            MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , std::format("the node named -> {} is registered , but it is not a NodeChild" , node.name));
                        }

                        requiredOrder.push_back(child.get());
                        nodeChildren.insert({node.name , child});
                        continue;
                    }
                    else if(node.type == MDL::MDLNodeType::Compute || node.type == MDL::MDLNodeType::Typical)
                    {
                        // there is no need to check for similar Node Child in the list , since the compiler will automatically perform it for us 
                        pNodeChild child = std::make_shared<NodeChild>(context , node , ConditionFunction{condition});
                        requiredOrder.push_back(child.get());
                        nodeChildren.insert({node.name , child});
                        continue;
                    }
                    else
                    {
                        MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create NodeChild for NodeFamily named -> {} , since the Node has undefined format" , compiler->GetName()));
                    }
                }
            }
            catch(const std::exception& e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_FAILED_CREATION , std::format("failed to create the nodes of NodeFamily named -> {} : {}" , compiler->GetName() , e.what()));
            }

            return {};
        }


    };


    MOX_DECLARE_PTR_STRUCTURE(NodeFamily)
}
}