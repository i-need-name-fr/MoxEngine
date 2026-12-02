#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <format>
#include <string>
#include <unordered_map>
#include <vector>
#include "../logger/logger.hpp"

namespace mox
{
    class GpuTimers final
    {
    public:

        struct CreateInfo
        {
            VkDevice device{};
            VkPhysicalDevice physicalDevice{};
            std::uint32_t slots = 2;          // the frames in flight
            std::uint32_t maxPasses = 128;    // the passes of one frame that are measured
        };

        explicit GpuTimers(const CreateInfo& info) noexcept
        {
            device = info.device;
            slotCount = std::max(1u , info.slots);
            passLimit = std::max(1u , info.maxPasses);
            stride = 2u + 2u * passLimit;

            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(info.physicalDevice , &properties);
            periodNs = properties.limits.timestampPeriod;

            VkQueryPoolCreateInfo poolInfo{};
            poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            poolInfo.queryCount = slotCount * stride;
            if(vkCreateQueryPool(device , &poolInfo , nullptr , &pool) != VK_SUCCESS) pool = VK_NULL_HANDLE;

            slots.resize(slotCount);
            lastLog = std::chrono::steady_clock::now();
            lastFrame = lastLog;
        }

        ~GpuTimers() noexcept
        {
            if(pool && device) vkDestroyQueryPool(device , pool , nullptr);
        }

        GpuTimers(const GpuTimers&) = delete;
        GpuTimers& operator=(const GpuTimers&) = delete;

        // a text that is added to every line of the log ( the numbers of the scene : the visible meshlets ... ) . it is called when the line is made
        void setExtra(std::function<std::string()> function) noexcept
        {
            extra = std::move(function);
        }

        void beginFrame(VkCommandBuffer cmd , const std::uint32_t slot) noexcept
        {
            if(!pool || !cmd) return;
            current = slot % slotCount;

            const auto now = std::chrono::steady_clock::now();
            periodSumMs += std::chrono::duration<double , std::milli>(now - lastFrame).count();
            lastFrame = now;
            periodFrames++;

            harvest(current);

            Slot& s = slots[current];
            s.names.clear();
            s.closed = false;
            s.open = false;

            vkCmdResetQueryPool(cmd , pool , current * stride , stride);
            stamp(cmd , current * stride);
            recording = true;
        }

        void passBegin(VkCommandBuffer cmd , const std::string& name) noexcept
        {
            if(!recording || !cmd) return;
            Slot& s = slots[current];
            if(s.names.size() >= passLimit) return;
            s.names.push_back(name);
            stamp(cmd , current * stride + 2u + 2u * static_cast<std::uint32_t>(s.names.size() - 1));
            s.open = true;
        }

        void passEnd(VkCommandBuffer cmd) noexcept
        {
            if(!recording || !cmd) return;
            Slot& s = slots[current];
            if(!s.open) return;
            stamp(cmd , current * stride + 3u + 2u * static_cast<std::uint32_t>(s.names.size() - 1));
            s.open = false;
        }

        void endFrame(VkCommandBuffer cmd) noexcept
        {
            if(!recording || !cmd) return;
            stamp(cmd , current * stride + 1u);
            slots[current].closed = true;
            recording = false;
        }

    private:

        struct Slot
        {
            std::vector<std::string> names{};
            bool closed{false};
            bool open{false};
        };

        struct Total
        {
            double ms{0.0};
            std::uint32_t frames{0};
        };

        void stamp(VkCommandBuffer cmd , const std::uint32_t query) const noexcept
        {
            vkCmdWriteTimestamp2(cmd , VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT , pool , query);
        }

        void harvest(const std::uint32_t slot) noexcept
        {
            Slot& s = slots[slot];
            if(!s.closed) return;
            s.closed = false;

            // the frame writes [ 0 , 1 ] , the pass k writes [ 2 + 2k , 3 + 2k ] : the written queries are the first 2 + 2 * ( the passes ) , they are in a row . the others are NOT written and have to be left out :
            // a query that was not written is not available , and one of them makes vkGetQueryPoolResults return VK_NOT_READY for the whole call
            const std::uint32_t used = 2u + 2u * static_cast<std::uint32_t>(s.names.size());
            std::vector<std::uint64_t> all(used , 0ull);
            const VkResult result = vkGetQueryPoolResults(device , pool , slot * stride , used , all.size() * sizeof(std::uint64_t) , all.data() , sizeof(std::uint64_t) , VK_QUERY_RESULT_64_BIT);
            if(result != VK_SUCCESS) return;   // not ready ( a pass was not closed ) or lost : skip

            const double nsToMs = static_cast<double>(periodNs) * 1e-6;
            frameTotal.ms += static_cast<double>(all[1] - all[0]) * nsToMs;
            frameTotal.frames++;

            double passesMs = 0.0;
            for(std::size_t k = 0 ; k < s.names.size() ; k++)
            {
                const double ms = static_cast<double>(all[3 + 2 * k] - all[2 + 2 * k]) * nsToMs;
                Total& total = perPass[s.names[k]];
                total.ms += ms;
                total.frames++;
                passesMs += ms;
            }
            passesTotalMs += passesMs;

            maybeLog();
        }

        void maybeLog() noexcept
        {
            const auto now = std::chrono::steady_clock::now();
            if(std::chrono::duration<double>(now - lastLog).count() < LOG_EVERY_SECONDS || frameTotal.frames == 0) return;
            lastLog = now;

            const double frames = static_cast<double>(frameTotal.frames);
            const double frameMs = frameTotal.ms / frames;
            const double passesMs = passesTotalMs / frames;
            const double periodMs = periodFrames ? periodSumMs / static_cast<double>(periodFrames) : 0.0;

            std::vector<std::pair<std::string , double>> sorted;
            sorted.reserve(perPass.size());
            for(const auto& [name , total] : perPass) if(total.frames) sorted.emplace_back(name , total.ms / static_cast<double>(total.frames));
            std::sort(sorted.begin() , sorted.end() , [](const auto& a , const auto& b){return a.second > b.second;});

            std::string line = std::format("[ GPU ] frame {:.2f} ms ( the passes {:.2f} ms ) | the period {:.2f} ms ( {:.1f} FPS )" , frameMs , passesMs , periodMs , periodMs > 0.0 ? 1000.0 / periodMs : 0.0);
            if(extra)
            {
                const std::string text = extra();
                if(!text.empty()) line += " | " + text;
            }
            for(std::size_t i = 0 ; i < sorted.size() && i < TOP ; i++)
            {
                line += std::format(" | {} {:.2f}" , sorted[i].first , sorted[i].second);
            }
            engineLogger(line);

            frameTotal = {};
            passesTotalMs = 0.0;
            perPass.clear();
            periodSumMs = 0.0;
            periodFrames = 0;
        }

        static constexpr double LOG_EVERY_SECONDS = 3.0;
        static constexpr std::size_t TOP = 14;

        std::function<std::string()> extra{};

        VkDevice device{};
        VkQueryPool pool{};
        std::uint32_t slotCount{2};
        std::uint32_t passLimit{128};
        std::uint32_t stride{0};
        float periodNs{1.0f};

        std::vector<Slot> slots{};
        std::uint32_t current{0};
        bool recording{false};

        Total frameTotal{};
        double passesTotalMs{0.0};
        std::unordered_map<std::string , Total> perPass{};

        double periodSumMs{0.0};
        std::uint32_t periodFrames{0};
        std::chrono::steady_clock::time_point lastLog{};
        std::chrono::steady_clock::time_point lastFrame{};
    };
}
