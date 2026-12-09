#ifndef VAI_ENGINE_BUFFER_POOL_H
#define VAI_ENGINE_BUFFER_POOL_H

#include "eva-runtime.h"
#include <cstddef>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace vai {

struct BufferPoolConfig {
    eva::Device device;
    uint32_t logLevel = 0;  // 0: off, 1: basic, 2: verbose
};

// What a pool holds: the idle buffers waiting for reuse, and every byte it has
// allocated and not yet freed (idle + in use).
struct BufferPoolStats
{
    size_t pooledBuffers = 0;
    size_t pooledBytes = 0;
    size_t allocatedBytes = 0;
};


class BufferPool;

struct PooledBuffer
{
    eva::Buffer buffer;
    std::shared_ptr<BufferPool> owner;

    PooledBuffer() = default;
    PooledBuffer(eva::Buffer buf, std::shared_ptr<BufferPool> pool) : buffer(std::move(buf)), owner(std::move(pool)) {}

    // Unique ownership: eva::Buffer is a non-owning handle, so copying would let
    // two PooledBuffers return the same buffer to the pool twice. Move-only + a
    // releasing destructor make ownership unambiguous and reclaim automatic.
    PooledBuffer(const PooledBuffer&) = delete;
    PooledBuffer& operator=(const PooledBuffer&) = delete;

    PooledBuffer(PooledBuffer&& other) noexcept
    : buffer(other.buffer), owner(std::move(other.owner))
    {
        other.buffer = eva::Buffer{};
    }

    PooledBuffer& operator=(PooledBuffer&& other) noexcept
    {
        if (this != &other)
        {
            release();  // return our current buffer before taking over the other's
            buffer = other.buffer;
            owner = std::move(other.owner);
            other.buffer = eva::Buffer{};
        }
        return *this;
    }

    ~PooledBuffer() { release(); }

    operator bool() const { return (bool)buffer; }
    void release();
};


class BufferPool : public std::enable_shared_from_this<BufferPool>
{
    friend struct PooledBuffer;

    eva::Device device_;

    // Guards bufferPool_ and totalAllocated_: a buffer can come back (release)
    // on another thread than the one requesting.
    mutable std::mutex mutex_;

    std::unordered_map<
        eva::BUFFER_USAGE,
        std::multimap<size_t, std::pair<eva::Buffer, eva::MEMORY_PROPERTY>>> bufferPool_;

    size_t totalAllocated_ = 0;

    // Every queue of the device idle: a buffer can return to the pool while a
    // submitted command still reads it (reuse is ordered on the queue, freeing
    // is not). Vulkan requires no other thread to submit to these queues
    // meanwhile.
    void waitDeviceIdle()
    {
        for (auto type : { eva::queue_compute, eva::queue_transfer, eva::queue_graphics })
            for (uint32_t i = 0, n = device_.queueCount(type); i < n; ++i)
                device_.queue(type, i).waitIdle();
    }

public:
    uint32_t logLevel;

    BufferPool(BufferPoolConfig config)
    : device_(config.device), logLevel(config.logLevel) {}

    // eva::Buffer does not own its memory, so the pool frees what it still
    // holds. The pool dies only once no PooledBuffer refers to it (each holds a
    // shared_ptr), so every buffer here is idle; its net waited its GPU work in
    // ~NeuralNet. After the device itself was destroyed (it freed its
    // children), there is nothing left to free.
    ~BufferPool()
    {
        if (!device_)
            return;
        for (auto& [usage, subPool] : bufferPool_)
            for (auto& [size, entry] : subPool)
                entry.first.destroy();
    }

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    BufferPoolStats stats() const
    {
        std::lock_guard lock(mutex_);
        BufferPoolStats s;
        s.allocatedBytes = totalAllocated_;
        for (const auto& [usage, subPool] : bufferPool_)
            for (const auto& [size, entry] : subPool)
            {
                ++s.pooledBuffers;
                s.pooledBytes += size;
            }
        return s;
    }

    // Frees every idle buffer (none a PooledBuffer still holds) and returns the
    // bytes freed. Without a call the pool keeps them for reuse, as before. For a
    // pool that outlives its users (Tensor::pool(), a pool shared through
    // NeuralNetConfig::bufferPool); a net's own pool frees everything when it dies.
    // Waits the device's queues idle first when there is anything to free, so
    // call it where no other thread submits to the device (e.g. on the thread
    // that drives the nets, after unloading a model). A later request simply
    // allocates again.
    size_t trim()
    {
        decltype(bufferPool_) idle;
        {
            std::lock_guard lock(mutex_);
            idle.swap(bufferPool_);
        }
        if (idle.empty() || !device_)
            return 0;

        waitDeviceIdle();
        size_t freed = 0;
        for (auto& [usage, subPool] : idle)
            for (auto& [size, entry] : subPool)
            {
                freed += size;
                entry.first.destroy();
            }

        std::lock_guard lock(mutex_);
        totalAllocated_ -= freed;
        if (logLevel >= 1)
            std::printf("[BufferPool] trim: freed %zu bytes (total: %zu)\n", freed, totalAllocated_);
        return freed;
    }

    PooledBuffer requestBuffer(
        eva::BUFFER_USAGE usageFlags,
        eva::MEMORY_PROPERTY reqMemProps,
        size_t minSize,
        size_t maxSize = size_t(-1)
    )
    {
        minSize = (minSize + 3u) & ~size_t(3);
        if (maxSize < minSize)   // keep maxSize a valid upper bound (and != sentinel)
            maxSize = minSize;

        {
            std::lock_guard lock(mutex_);
            auto& subPool = bufferPool_[usageFlags];

            if (logLevel >= 1)
                std::printf("[BufferPool] ");
            if (logLevel >= 2)
            {
                if (subPool.empty())
                    std::printf("(empty)");
                else
                {
                    std::printf("{ ");
                    for (auto& [sz, _] : subPool)
                        std::printf("%zu, ", sz);
                    std::printf("}");
                }
                std::printf("\n");

                std::printf("request: min=%zu, max=%zu\n", minSize, maxSize);
            }

            for (auto it = subPool.lower_bound(minSize); it != subPool.end() && it->first <= maxSize; ++it)
            {
                const auto& [buffer, memProps] = it->second;
                if (eva::hasFlag(memProps, reqMemProps))
                {
                    eva::Buffer result = std::move(it->second.first);
                    subPool.erase(it);
                    if (logLevel >= 1)
                        std::printf("=> reuse %zu bytes\n", result.size());
                    return PooledBuffer{ std::move(result), shared_from_this() };
                }
            }

            // Create new buffer
            totalAllocated_ += minSize;
            if (logLevel >= 1)
                std::printf("=> alloc %zu bytes (total: %zu)\n", minSize, totalAllocated_);
        }
        return PooledBuffer{
            device_.createBuffer({
                .size = minSize,
                .usage = usageFlags,
                .reqMemProps = reqMemProps,
            }),
            shared_from_this(),
        };
    }
};


inline void PooledBuffer::release()
{
    if (buffer && owner)
    {
        auto memProps = buffer.memoryProperties();
        auto size = buffer.size();
        auto usage = buffer.usage();

        std::lock_guard lock(owner->mutex_);
        owner->bufferPool_[usage].emplace(
            size,
            std::make_pair(std::move(buffer), memProps)
        );
    }
    buffer = eva::Buffer{};
    owner.reset();
}

} // namespace vai

#endif   // VAI_ENGINE_BUFFER_POOL_H
