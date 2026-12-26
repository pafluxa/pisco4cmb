/* Speed of the GPU engine for random pointings.
 *
 * Usage: bench_cuda.x [nside_sky] [nside_beam] [radius_deg] [gpu]
 *        For example, bench_cuda.x 512 2048 20
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <vector>

#include <Convolution/convolution_engine_cpu.hpp>
#include <CudaConvolution/cuda_engine.hpp>

static void run(int nsideSky, int nsideBeam, double radius, int gpu)
{
    printf("NSIDE sky %d, NSIDE beam %d, beam radius %g deg, GPU %d\n",
        nsideSky, nsideBeam, radius, gpu);
    Sky sky(nsideSky);
    sky.allocate_buffers();
    sky.make_point_source_sky(0.0, 0.0, 1.0, 1.0, 0.0, 0.0);
    // something everywhere, and smooth. Sky has no other way to set its data
    float* const stokes[3] = {const_cast<float*>(sky.get_I()),
        const_cast<float*>(sky.get_Q()), const_cast<float*>(sky.get_U())};
    for(int i = 0; i < sky.get_npixels(); i++) {
        for(int k = 0; k < 3; k++) { stokes[k][i] = float(cos(1e-3 * (k + 1) * i)); }
    }
    PolBeam beam(nsideBeam, radius * M_PI / 180);
    beam.allocate_buffers();
    beam.make_unpol_gaussian_elliptical_beam('a', radius / 4, radius / 4, 0);
    beam.make_unpol_gaussian_elliptical_beam('b', radius / 4, radius / 4, 0);
    beam.normalize(nsideSky);

    std::mt19937 g(5);
    std::uniform_real_distribution<double> flat;
    std::vector<float> ra, dec, psi, a, b;
    auto grow = [&](size_t n) {
        while(ra.size() < n) {
            ra.push_back(2 * M_PI * flat(g));
            dec.push_back(asin(2 * flat(g) - 1));
            psi.push_back(2 * M_PI * flat(g));
        }
        a.resize(ra.size());
        b.resize(ra.size());
    };
    grow(16);
    std::vector<float> a0(16), b0(16);
    ConvolutionEngineCPU(sky, beam).convolve(
        16, ra.data(), dec.data(), psi.data(), a0.data(), b0.data());

    for(int cusparse = 0; cusparse < 2; cusparse++)
    {
        // one slot gives the time of each stage, three give the best speed
        for(int slots = 1; slots <= 3; slots += 2)
        {
            CudaEngine::Options o;
            o.gpu = gpu;
            o.slots = slots;
            o.recipeThreads = slots == 1 ? 1 : 2;
            o.cusparse = cusparse;
            CudaEngine engine(sky, beam, o);
            // a first run to warm up, that also tells how much to run
            const CudaEngine::Stats w = engine.convolve(0, NULL, NULL, NULL, NULL, NULL);
            size_t n = 4 * size_t(w.batchSamples);
            CudaEngine::Stats t = CudaEngine::Stats();
            for(int repeat = 0; repeat < 2; repeat++) {
                grow(n);
                t = engine.convolve(n, ra.data(), dec.data(), psi.data(), a.data(), b.data());
                if(repeat == 0) {
                    const double factor = std::max(1.0, std::min(1000.0, 3.0 / t.wall));
                    n = std::min(size_t(n * factor), size_t(20000000));
                }
            }
            double error = 0, size = 0;
            for(int s = 0; s < 16; s++) {
                const double e = std::max(std::abs(a[s] - a0[s]), std::abs(b[s] - b0[s]));
                if(!(e <= error)) { error = e; }
                size = std::max(size, double(std::abs(a0[s])));
            }
            const double batches = std::ceil(n / double(t.batchSamples));
            printf("\n%s, %d slot(s): %.0f samples/sec, %.2f billion rows/sec\n",
                cusparse ? "cuSPARSE" : "own kernel", slots, n / t.wall, t.rows / t.wall / 1e9);
            printf("  batches of %d samples, %.1f kB of recipe per sample\n",
                t.batchSamples, t.bytes / n / 1e3);
            printf("  ms per batch: recipe (CPU) %.2f, copy %.2f, build R %.2f, multiply %.2f%s\n",
                1e3 * t.recipes / batches, 1e3 * t.copy / batches, 1e3 * t.build / batches,
                1e3 * t.multiply / batches, slots > 1 ? "  (stages overlap)" : "");
            printf("  largest difference with the CPU: %.1e, signal is up to %.1e\n", error, size);
        }
    }
}

int main(int argc, char* argv[])
{
    try {
        run(argc > 1 ? atoi(argv[1]) : 128, argc > 2 ? atoi(argv[2]) : 512,
            argc > 3 ? atof(argv[3]) : 0.2 * 180 / M_PI, argc > 4 ? atoi(argv[4]) : 0);
    }
    catch(const std::exception& e) {
        fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
    return 0;
}
