/* Host code only: kernels are in kernels.cu */
#include "cuda_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>

#include "Convolution/bounded_queue.hpp"
#include "kernels.hpp"
#include "recipe_builder.hpp"

namespace
{

void check(cudaError_t status, const char* what)
{
    if(status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string("[CUDA] ") + what + ": " + cudaGetErrorString(status));
    }
}

void check(cusparseStatus_t status, const char* what)
{
    if(status != CUSPARSE_STATUS_SUCCESS)
    {
        throw std::runtime_error(
            std::string("[cuSPARSE] ") + what + ": " + cusparseGetErrorString(status));
    }
}

#define CHECK(call) check((call), #call)

/* Memory that is freed when it goes out of scope */
template <typename T>
class DeviceArray
{
    public:
        DeviceArray() : data(NULL), n(0) {}
        ~DeviceArray() { cudaFree(data); }
        void allocate(size_t size)
        {
            cudaFree(data);
            data = NULL;
            n = 0;
            CHECK(cudaMalloc((void**)&data, std::max(size, size_t(1)) * sizeof(T)));
            n = size;
        }
        void upload(const std::vector<T>& host)
        {
            allocate(host.size());
            CHECK(cudaMemcpy(data, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        }
        T* get() const { return data; }
        size_t size() const { return n; }

    private:
        DeviceArray(const DeviceArray&);
        DeviceArray& operator=(const DeviceArray&);
        T* data;
        size_t n;
};

/* Pinned memory: the GPU can copy it while the CPU does something else */
template <typename T>
class PinnedArray
{
    public:
        PinnedArray() : data(NULL) {}
        ~PinnedArray() { if(data) { cudaFreeHost(data); } }
        void allocate(size_t size)
        {
            CHECK(cudaMallocHost((void**)&data, std::max(size, size_t(1)) * sizeof(T)));
        }
        T* get() const { return data; }

    private:
        PinnedArray(const PinnedArray&);
        PinnedArray& operator=(const PinnedArray&);
        T* data;
};

/* An array of the recipe, both in the CPU and in the GPU */
template <typename T>
struct Mirrored
{
    PinnedArray<T> host;
    DeviceArray<T> device;
    void allocate(size_t size)
    {
        host.allocate(size);
        device.allocate(size);
    }
    void send(size_t size, cudaStream_t stream)
    {
        CHECK(cudaMemcpyAsync(device.get(), host.get(), size * sizeof(T),
            cudaMemcpyHostToDevice, stream));
    }
};

enum Moment { STARTED, COPIED, BUILT, FINISHED, MOMENTS };

struct Slot
{
    long firstSample;
    cudaStream_t stream;
    cudaEvent_t events[MOMENTS];

    Recipe recipe;          // pointers to CPU memory
    Mirrored<rotation::Basis<float> > basis;
    Mirrored<int> sampleBegin, runBegin, runPixel, runSample;

    DeviceArray<int> col, skyPix;
    DeviceArray<float> val, c2chi, s2chi;
    DeviceArray<double> results;        // a of all samples, and then b
    PinnedArray<double> hostResults;

    // only for cuSPARSE
    cusparseHandle_t handle;
    cusparseSpMatDescr_t matrixR;
    cusparseDnMatDescr_t alignedMatrix;
    DeviceArray<float> aligned;
    DeviceArray<char> buffer;

    Slot() : firstSample(0), stream(NULL), recipe(),
             handle(NULL), matrixR(NULL), alignedMatrix(NULL)
    {
        std::fill(events, events + MOMENTS, cudaEvent_t(NULL));
    }
    ~Slot()
    {
        if(matrixR) { cusparseDestroySpMat(matrixR); }
        if(alignedMatrix) { cusparseDestroyDnMat(alignedMatrix); }
        if(handle) { cusparseDestroy(handle); }
        for(int i = 0; i < MOMENTS; i++) { if(events[i]) { cudaEventDestroy(events[i]); } }
        if(stream) { cudaStreamDestroy(stream); }
    }

    void allocate(int samples, long rows, long runs, bool cusparse)
    {
        CHECK(cudaStreamCreate(&stream));
        for(int i = 0; i < MOMENTS; i++) { CHECK(cudaEventCreate(&events[i])); }
        basis.allocate(samples);
        sampleBegin.allocate(samples + 1);
        runBegin.allocate(runs + 1);
        runPixel.allocate(runs);
        runSample.allocate(runs);
        recipe.basis = basis.host.get();
        recipe.sampleBegin = sampleBegin.host.get();
        recipe.runBegin = runBegin.host.get();
        recipe.runPixel = runPixel.host.get();
        recipe.runSample = runSample.host.get();
        col.allocate(4 * rows);
        val.allocate(4 * rows);
        skyPix.allocate(rows);
        c2chi.allocate(rows);
        s2chi.allocate(rows);
        results.allocate(2 * size_t(samples));
        hostResults.allocate(2 * size_t(samples));
        if(cusparse)
        {
            aligned.allocate(6 * rows);
            CHECK(cusparseCreate(&handle));
            CHECK(cusparseSetStream(handle, stream));
        }
    }

    /* same recipe, but in the memory of the GPU */
    Recipe device_recipe() const
    {
        Recipe r = recipe;
        r.basis = basis.device.get();
        r.sampleBegin = sampleBegin.device.get();
        r.runBegin = runBegin.device.get();
        r.runPixel = runPixel.device.get();
        r.runSample = runSample.device.get();
        return r;
    }

    Matrix matrix() const
    {
        Matrix m;
        m.col = col.get();
        m.val = val.get();
        m.skyPix = skyPix.get();
        m.c2chi = c2chi.get();
        m.s2chi = s2chi.get();
        return m;
    }
};

typedef std::chrono::steady_clock Clock;

double seconds(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<Vec4> three_columns(const float* x, const float* y, const float* z, int n)
{
    std::vector<Vec4> v(n);
    for(int i = 0; i < n; i++)
    {
        v[i].x = x[i];
        v[i].y = y[i];
        v[i].z = z[i];
        v[i].w = 0.0f;
    }
    return v;
}

} // namespace

struct CudaEngine::Impl
{
    Options options;
    RecipeBuilder builder;
    int batchSamples;

    DeviceArray<rotation::Ring<float> > rings;
    DeviceArray<Vec4> skyAngles, sky, beamA, beamB;
    Tables tables;

    // only for cuSPARSE
    int beamPixels;
    DeviceArray<float> beams;           // 6 columns, row-major
    DeviceArray<int> rowPtr;            // 4 * row, the same for all batches
    cusparseDnMatDescr_t beamMatrix;

    std::vector<std::unique_ptr<Slot> > slots;

    Impl(const Sky& s, const PolBeam& beam, const Options& o);
    ~Impl()
    {
        // the GPU could still be using the memory that is about to be freed
        cudaSetDevice(options.gpu);
        cudaDeviceSynchronize();
        if(beamMatrix) { cusparseDestroyDnMat(beamMatrix); }
    }

    void submit(Slot& slot);
    void multiply_with_cusparse(Slot& slot);
};

CudaEngine::Impl::Impl(const Sky& s, const PolBeam& beam, const Options& o)
: options(o), builder(s.get_nside(), beam.get_rho_max()), beamMatrix(NULL)
{
    if(o.slots < 1 || o.recipeThreads < 1 || o.maxRows < 1)
    {
        throw std::invalid_argument("[ERROR] Invalid options for CudaEngine.");
    }
    CHECK(cudaSetDevice(o.gpu));

    // at least one sample per batch, no matter how large the beam is
    const long rowsPerSample = builder.max_rows_per_sample();
    batchSamples = int(std::max(1L, o.maxRows / rowsPerSample));
    const long rows = batchSamples * rowsPerSample;
    if(4 * rows > (1L << 31) - 1)
    {
        throw std::invalid_argument("[ERROR] maxRows is too large for 32-bit indices.");
    }

    rings.upload(ring_table(beam.hpxBase));
    skyAngles.upload(sky_angles_table(s.hpxBase));
    sky.upload(three_columns(s.get_I(), s.get_Q(), s.get_U(), s.get_npixels()));
    beamPixels = beam_pixels_within(beam.hpxBase, beam.get_rho_max());
    const float* c[6] = {
        beam.get_I_beam('a'), beam.get_Q_beam('a'), beam.get_U_beam('a'),
        beam.get_I_beam('b'), beam.get_Q_beam('b'), beam.get_U_beam('b')};
    if(o.cusparse)
    {
        std::vector<float> hostBeams(6 * size_t(beamPixels));
        for(size_t i = 0; i < hostBeams.size(); i++) { hostBeams[i] = c[i % 6][i / 6]; }
        beams.upload(hostBeams);
        std::vector<int> hostRowPtr(rows + 1);
        for(long r = 0; r <= rows; r++) { hostRowPtr[r] = int(4 * r); }
        rowPtr.upload(hostRowPtr);
        CHECK(cusparseCreateDnMat(&beamMatrix, beamPixels, 6, 6, beams.get(),
            CUDA_R_32F, CUSPARSE_ORDER_ROW));
    }
    else
    {
        beamA.upload(three_columns(c[0], c[1], c[2], beamPixels));
        beamB.upload(three_columns(c[3], c[4], c[5], beamPixels));
    }
    tables.nsideBeam = beam.get_nside();
    tables.rings = rings.get();
    tables.skyAngles = skyAngles.get();
    tables.sky = sky.get();
    tables.beamA = beamA.get();
    tables.beamB = beamB.get();

    for(int i = 0; i < o.slots; i++)
    {
        slots.push_back(std::unique_ptr<Slot>(new Slot()));
        slots.back()->allocate(
            batchSamples, rows, batchSamples * builder.max_runs_per_sample(), o.cusparse);
    }
}

/* Puts all the work of a batch in the stream of its slot. Does not wait. */
void CudaEngine::Impl::submit(Slot& slot)
{
    const Recipe& r = slot.recipe;
    const Recipe onDevice = slot.device_recipe();
    const Matrix matrix = slot.matrix();
    double* const a = slot.results.get();
    double* const b = a + r.samples;
    const size_t resultBytes = 2 * size_t(r.samples) * sizeof(double);

    CHECK(cudaEventRecord(slot.events[STARTED], slot.stream));
    slot.basis.send(r.samples, slot.stream);
    slot.sampleBegin.send(r.samples + 1, slot.stream);
    slot.runBegin.send(r.runs + 1, slot.stream);
    slot.runPixel.send(r.runs, slot.stream);
    slot.runSample.send(r.runs, slot.stream);
    CHECK(cudaMemsetAsync(slot.results.get(), 0, resultBytes, slot.stream));
    CHECK(cudaEventRecord(slot.events[COPIED], slot.stream));

    const BuildRow build = {tables, onDevice, matrix};
    launch_build(build, slot.stream);
    check(cudaGetLastError(), "launch_build");
    CHECK(cudaEventRecord(slot.events[BUILT], slot.stream));

    if(options.cusparse)
    {
        multiply_with_cusparse(slot);
        const DotRow dot = {tables, matrix, slot.aligned.get()};
        launch_sum(dot, onDevice, a, b, slot.stream);
    }
    else
    {
        const MultiplyRow multiply = {tables, matrix};
        launch_sum(multiply, onDevice, a, b, slot.stream);
    }
    check(cudaGetLastError(), "launch_sum");
    CHECK(cudaMemcpyAsync(slot.hostResults.get(), slot.results.get(), resultBytes,
        cudaMemcpyDeviceToHost, slot.stream));
    CHECK(cudaEventRecord(slot.events[FINISHED], slot.stream));
}

void CudaEngine::Impl::multiply_with_cusparse(Slot& slot)
{
    // the slot is idle, so the descriptors of its previous batch can go
    if(slot.matrixR) { CHECK(cusparseDestroySpMat(slot.matrixR)); }
    slot.matrixR = NULL;
    if(slot.alignedMatrix) { CHECK(cusparseDestroyDnMat(slot.alignedMatrix)); }
    slot.alignedMatrix = NULL;
    const int rows = slot.recipe.rows;
    if(rows == 0) { return; }

    CHECK(cusparseCreateCsr(&slot.matrixR, rows, beamPixels, 4 * int64_t(rows),
        rowPtr.get(), slot.col.get(), slot.val.get(),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK(cusparseCreateDnMat(&slot.alignedMatrix, rows, 6, 6, slot.aligned.get(),
        CUDA_R_32F, CUSPARSE_ORDER_ROW));

    // ALG2 is the one for row-major matrices. It has no preprocessing stage,
    // which would be useless here because every R is used only once
    const float alpha = 1.0f;
    const float beta = 0.0f;
    size_t bytes = 0;
    CHECK(cusparseSpMM_bufferSize(slot.handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, slot.matrixR, beamMatrix, &beta, slot.alignedMatrix,
        CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, &bytes));
    if(bytes > slot.buffer.size()) { slot.buffer.allocate(bytes); }
    CHECK(cusparseSpMM(slot.handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, slot.matrixR, beamMatrix, &beta, slot.alignedMatrix,
        CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, slot.buffer.get()));
}

CudaEngine::CudaEngine(const Sky& sky, const PolBeam& beam, const Options& options)
: impl(new Impl(sky, beam, options)) {}

CudaEngine::~CudaEngine() {}

CudaEngine::Stats CudaEngine::convolve(
    long nSamples,
    const float* ra, const float* dec, const float* psi, float* a, float* b)
{
    Impl& me = *impl;
    Stats stats = Stats();
    stats.batchSamples = me.batchSamples;

    const size_t n = me.slots.size();
    BoundedQueue<Slot*> empty(n);       // free to be used
    BoundedQueue<Slot*> ready(n);       // recipe is ready
    BoundedQueue<Slot*> running(n);     // in the GPU, oldest first
    for(size_t i = 0; i < n; i++) { empty.push(me.slots[i].get()); }

    std::atomic<long> next(0);
    std::atomic<int> recipeThreadsLeft(me.options.recipeThreads);
    std::mutex mutex;   // protects stats and error
    std::exception_ptr error;

    // on error, closing all queues makes every other thread finish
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
            ready.close();
            running.close();
        }
    };

    auto prepare = [&]() {
        double busy = 0.0, bytes = 0.0, rows = 0.0;
        Slot* slot;
        while(empty.pop(slot))
        {
            const long first = next.fetch_add(me.batchSamples);
            if(first >= nSamples) { break; }
            const int samples = int(std::min(long(me.batchSamples), nSamples - first));
            const Clock::time_point start = Clock::now();
            slot->firstSample = first;
            me.builder.build(samples, ra + first, dec + first, psi + first, slot->recipe);
            busy += seconds(start);
            bytes += double(RecipeBuilder::bytes(slot->recipe));
            rows += slot->recipe.rows;
            if(!ready.push(slot)) { break; }
        }
        if(--recipeThreadsLeft == 0) { ready.close(); }
        if(next >= nSamples) { empty.close(); }
        std::lock_guard<std::mutex> lock(mutex);
        stats.recipes += busy;
        stats.bytes += bytes;
        stats.rows += rows;
    };

    auto submit = [&]() {
        CHECK(cudaSetDevice(me.options.gpu));
        Slot* slot;
        while(ready.pop(slot))
        {
            me.submit(*slot);
            if(!running.push(slot)) { break; }
        }
        running.close();
    };

    auto collect = [&]() {
        CHECK(cudaSetDevice(me.options.gpu));
        double times[3] = {0.0, 0.0, 0.0};
        Slot* slot;
        while(running.pop(slot))
        {
            CHECK(cudaEventSynchronize(slot->events[FINISHED]));
            const int samples = slot->recipe.samples;
            for(int s = 0; s < samples; s++)
            {
                a[slot->firstSample + s] = float(slot->hostResults.get()[s]);
                b[slot->firstSample + s] = float(slot->hostResults.get()[samples + s]);
            }
            for(int i = 0; i < 3; i++)
            {
                float ms = 0.0f;
                CHECK(cudaEventElapsedTime(&ms, slot->events[i], slot->events[i + 1]));
                times[i] += 1e-3 * ms;
            }
            empty.push(slot);
        }
        std::lock_guard<std::mutex> lock(mutex);
        stats.copy = times[0];
        stats.build = times[1];
        stats.multiply = times[2];
    };

    const Clock::time_point start = Clock::now();
    std::vector<std::thread> threads;
    for(int i = 0; i < me.options.recipeThreads; i++) { threads.emplace_back(guarded, prepare); }
    threads.emplace_back(guarded, submit);
    threads.emplace_back(guarded, collect);
    for(size_t i = 0; i < threads.size(); i++) { threads[i].join(); }
    stats.wall = seconds(start);

    if(error)
    {
        // batches still in the GPU must finish before their slots are used again
        cudaSetDevice(me.options.gpu);
        cudaDeviceSynchronize();
        std::rethrow_exception(error);
    }
    return stats;
}
