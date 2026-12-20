#pragma once

#include "../moxSourceCluster/SourceCluster.hpp"

namespace mox
{
namespace utils
{
    class SourceRegister
    {
    public:


        inline static std::shared_ptr<SourceCluster> createSource(moxContext2* context , const std::string &name)
        {
            const auto it = functions.find(name);
            if(it == functions.end()) return nullptr;
            return it->second(context);
        }

    protected:

        inline static std::unordered_map<std::string , SourceCluster::InitializeFunction> functions{};

    };

    template<typename T>
    concept Clustered = std::derived_from<T , SourceCluster> && requires 
    {
        {T::Name} -> std::convertible_to<const std::string&>;
    };

    template<Clustered T>
    class SourceAttachment final : public SourceRegister
    {

    public:

        explicit SourceAttachment() noexcept
        {
            // return std::make_shared<T>(context)
            if(functions.contains(T::Name)) return;

            const SourceCluster::InitializeFunction function = [](moxContext2* context) -> std::shared_ptr<SourceCluster>
            {
                return std::make_shared<T>(context);
            };

            std::pair<std::string , SourceCluster::InitializeFunction> data{T::Name , function};
            functions.insert(data);
        }


    };

#define MOX_REGISTRATE_SOURCE_CLUSTER(T) inline ::mox::utils::SourceAttachment<T> T##RegistrateType{};
}
}
