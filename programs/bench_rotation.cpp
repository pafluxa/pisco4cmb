/* Samples per second that a single core gets when building R.
 * Usage: bench_rotation.x [nside_sky] [nside_beam] [rho_max_rad] */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <Convolution/rotation_batch.hpp>

int main(int argc, char* argv[])
{
    const int nsideSky = argc > 1 ? atoi(argv[1]) : 128;
    const int nsideBeam = argc > 2 ? atoi(argv[2]) : 512;
    const double rhoMax = argc > 3 ? atof(argv[3]) : 0.2;

    const int batchSamples = 256;
    std::mt19937 g(5);
    std::uniform_real_distribution<double> flat;
    std::vector<float> ra, dec, psi;
    for(int s = 0; s < 16 * batchSamples; s++) {
        ra.push_back(2 * M_PI * flat(g));
        dec.push_back(asin(2 * flat(g) - 1));
        psi.push_back(2 * M_PI * flat(g));
    }

    printf("NSIDE sky %d, NSIDE beam %d, beam extension %g rad\n", nsideSky, nsideBeam, rhoMax);
    const char* names[3] = {"reference", "fast", "fast_single"};
    double reference = 0;
    for(int m = 0; m < 3; m++)
    {
        const RotationBuilder builder(
            nsideSky, nsideBeam, rhoMax, RotationBuilder::Method(m));
        RotationBatch batch;
        double best = 0;
        double bytes = 0;
        for(int rep = 0; rep < 4; rep++)    // the first one also warms up
        {
            long samples = 0;
            bytes = 0;
            double t = 0;
            auto start = std::chrono::steady_clock::now();
            for(size_t s = 0; s < ra.size() && t < 3; s += batchSamples)
            {
                builder.build(s, batchSamples, &ra[s], &dec[s], &psi[s], batch);
                samples += batchSamples;
                bytes += batch.bytes();
                t = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start).count();
            }
            best = std::max(best, samples / t);
            bytes /= samples;
        }
        if(m == 0) { reference = best; }
        printf("%-12s %9.0f samples/sec  %5.1fx  %6.2f GB/s of R\n",
            names[m], best, best / reference, best * bytes / 1e9);
    }
    return 0;
}
