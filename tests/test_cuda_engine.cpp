/* Compares the GPU engine with the matrix-free one. Needs a GPU. */
#include <cstdio>
#include <exception>
#include <vector>

#include <Convolution/convolution_engine_cpu.hpp>
#include <CudaConvolution/cuda_engine.hpp>

#include "random_case.hpp"

static int failures = 0;

static void compare(const char* name, const RandomCase& c,
    const std::vector<float>& a, const std::vector<float>& b, const CudaEngine::Options& o)
{
    const long n = a.size();
    CudaEngine engine(c.sky, c.beam, o);
    double worst = 0;
    CudaEngine::Stats t;
    for(int repeat = 0; repeat < 2; repeat++) {     // slots must be reusable
        std::vector<float> x(n, NAN), y(n, NAN);
        t = engine.convolve(n, c.ra.data(), c.dec.data(), c.psi.data(), x.data(), y.data());
        for(long s = 0; s < n; s++) {
            const double e = std::max(std::abs(x[s] - a[s]), std::abs(y[s] - b[s]));
            if(!(e <= worst)) { worst = e; }        // also catches NaN
        }
    }
    engine.convolve(0, NULL, NULL, NULL, NULL, NULL);
    const bool ok = worst <= 1e-2;
    printf("%s  %-34s batches of %4d, error %.2e (limit 1e-02, sky rms is 100)\n",
        ok ? "ok  " : "FAIL", name, t.batchSamples, worst);
    failures += !ok;
}

int main()
{
    const RandomCase c(64, 256, 0.3, 3000);
    std::vector<float> a(c.ra.size()), b(c.ra.size());
    ConvolutionEngineCPU(c.sky, c.beam).convolve(
        a.size(), c.ra.data(), c.dec.data(), c.psi.data(), a.data(), b.data());
    try {
        CudaEngine::Options o;
        o.maxRows = 200000;
        compare("own kernel", c, a, b, o);
        o.cusparse = true;
        compare("cuSPARSE", c, a, b, o);
        o.cusparse = false;
        o.slots = 1;
        compare("1 slot", c, a, b, o);
        o.slots = 5;
        o.recipeThreads = 3;
        compare("5 slots, 3 recipe threads", c, a, b, o);
        o.maxRows = 1;
        compare("1 sample per batch", c, a, b, o);
        o.maxRows = 1 << 22;
        o.slots = 2;
        compare("default batch size", c, a, b, o);
    }
    catch(const std::exception& e) {
        printf("FAIL  %s\n", e.what());
        return 1;
    }
    return failures != 0;
}
