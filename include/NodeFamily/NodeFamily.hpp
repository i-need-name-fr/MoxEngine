#include "NodeChild.hpp"


namespace mox
{
namespace utils
{

    class NodeFamily 
    {
    public:

        SetTypicalOperators(NodeFamily)

        explicit NodeFamily(moxContext2* context , const std::filesystem::path& file)
        {
            this->context = context;
        }
        // takes moxContext and a condition Function

        inline static const VkExtent3D ThreadsFor(VkExtent2D extent) noexcept
        {
            return VkExtent3D{extent.width , extent.height , 1};
        }

        // add a dispatch size (name , VkExtent3D)
        // execute passes
        // get vector of passes

        std::vector<NodeChild*> requiredOrder{};

    private:

        
        MDL::pMDLNodeCompiler compiler{};
        std::unordered_map<std::string , pNodeChild> nodeChildren{};
        moxContext2* context;

        MOX_NO_DISCARD ErrorDataOutput<void> _implInit(const std::filesystem::path& path) noexcept
        {
            try
            {

                compiler = std::make_shared<MDL::MDLNodeCompiler>(path);

            }
            catch(std::exception &e)
            {
                MOX_RETURN_ERROR(MOX_ERROR_TYPE_CRITICAL , std::format("failed to create Nodefamily since  file compilation named -> {} is failed" , path.string()));
            }

            

            return {};
        }


    };

}
}