#include "streaming_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "bounded_queue.hpp"

typedef std::chrono::steady_clock Clock;

static double seconds(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

StreamingEngine::StreamingEngine(
    const RotationBuilder& _builder, const BeamSkyMultiplier& _multiplier)
: builder(_builder), multiplier(_multiplier) {}

StreamingEngine::Stats StreamingEngine::convolve(
    long nSamples,
    const float* ra, const float* dec, const float* psi,
    float* a, float* b, const Options& options) const
{
    if(options.builders < 0 || options.multipliers < 1
        || options.batchSamples < 1 || options.batches < 0)
    {
        throw std::invalid_argument("[ERROR] Invalid options for StreamingEngine.");
    }
    Stats stats = Stats();
    stats.multipliers = options.multipliers;
    stats.builders = options.builders;
    if(stats.builders == 0)
    {
        stats.builders = std::max(1u, std::thread::hardware_concurrency());
    }
    stats.batches = options.batches;
    if(stats.batches == 0)
    {
        stats.batches = 2 * (stats.builders + stats.multipliers);
    }
    // keep batches below 4M rows (about 180 MB), or one sample if larger
    const long maxRows = 1L << 22;
    stats.batchSamples = int(std::max(1L,
        std::min(long(options.batchSamples), maxRows / builder.rows_per_sample())));

    std::vector<RotationBatch> pool(stats.batches);
    BoundedQueue<RotationBatch*> empty(stats.batches);
    BoundedQueue<RotationBatch*> full(stats.batches);
    for(size_t i = 0; i < pool.size(); i++) { empty.push(&pool[i]); }

    std::atomic<long> next(0);
    std::atomic<int> buildersLeft(stats.builders);
    std::mutex mutex;   // protects stats and error
    std::exception_ptr error;

    // on error, closing both queues makes every other thread finish
    auto guarded = [&](std::function<void()> work) {
        try {
            work();
        }
        catch(...) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(!error) { error = std::current_exception(); }
            }
            empty.close();
            full.close();
        }
    };

    auto build = [&]() {
        double busy = 0.0;
        double bytes = 0.0;
        RotationBatch* batch;
        // get a batch first, so that no range of samples is ever taken in vain
        while(empty.pop(batch))
        {
            const long first = next.fetch_add(stats.batchSamples);
            if(first >= nSamples) { break; }
            const int n = int(std::min(long(stats.batchSamples), nSamples - first));
            Clock::time_point start = Clock::now();
            builder.build(first, n, ra + first, dec + first, psi + first, *batch);
            busy += seconds(start);
            bytes += double(batch->bytes());
            if(!full.push(batch)) { break; }
        }
        // the last builder tells multipliers that nothing else is coming, and
        // wakes up builders still waiting for an empty batch
        if(--buildersLeft == 0) { full.close(); }
        if(next >= nSamples) { empty.close(); }
        std::lock_guard<std::mutex> lock(mutex);
        stats.building += busy;
        stats.bytes += bytes;
    };

    auto multiply = [&]() {
        double busy = 0.0;
        BeamSkyMultiplier::Workspace work;
        RotationBatch* batch;
        while(full.pop(batch))
        {
            Clock::time_point start = Clock::now();
            multiplier.apply(*batch, work, a, b);
            busy += seconds(start);
            empty.push(batch);
        }
        std::lock_guard<std::mutex> lock(mutex);
        stats.multiplying += busy;
    };

    const Clock::time_point start = Clock::now();
    std::vector<std::thread> threads;
    for(int i = 0; i < stats.builders; i++) { threads.emplace_back(guarded, build); }
    for(int i = 0; i < stats.multipliers; i++) { threads.emplace_back(guarded, multiply); }
    for(size_t i = 0; i < threads.size(); i++) { threads[i].join(); }
    stats.wall = seconds(start);

    if(error) { std::rethrow_exception(error); }
    return stats;
}
