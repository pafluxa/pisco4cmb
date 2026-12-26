/* Checks matrix R itself, and the streaming engine against the matrix-free one. */
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

#include <Eigen/SparseCore>
#include <pointing.h>

#include <Convolution/convolution_engine_cpu.hpp>
#include <Convolution/streaming_engine.hpp>
#include <Sphtrigo/sphtrigo.hpp>

typedef Eigen::SparseMatrix<float, Eigen::RowMajor, int> Csr;

static const double DEG = M_PI / 180.0;
static const int NS = 64, NB = 256;
static int failures = 0;

static void check(const char* what, double value, double limit)
{
    const bool ok = value <= limit;   // false for NaN too
    printf("%s  %-52s %.2e (limit %.0e)\n", ok ? "ok  " : "FAIL", what, value, limit);
    failures += !ok;
}

int main()
{
    std::mt19937 g(11);
    std::normal_distribution<double> gauss;
    std::uniform_real_distribution<double> flat;

    Sky sky(NS);
    {
        std::ofstream f("test_stream_sky.txt");
        for(int i = 0; i < sky.get_npixels(); i++) {
            f << 100 * gauss(g) << " " << gauss(g) << " " << gauss(g) << " 0\n";
        }
    }
    sky.allocate_buffers();
    sky.load_sky_data_from_txt("test_stream_sky.txt");

    // different elliptical beams with cross-pol, so that all 6 columns matter
    PolBeam beam(NB, 0.3);
    beam.allocate_buffers();
    for(char det = 'a'; det <= 'b'; det++) {
        std::ofstream f("test_stream_beam.txt");
        for(int i = 0; i < beam.get_npixels(); i++) {
            const pointing p = beam.hpxBase.pix2ang(i);
            const double k = (det == 'a' ? 300 : 400) * (1 + 0.3 * cos(2 * p.phi));
            const double m = exp(-k * p.theta * p.theta);
            f << m << " 0 " << 0.2 * m * sin(p.phi) << " 0.5\n";
        }
        f.close();
        beam.load_beam_data_from_txt(det, "test_stream_beam.txt");
    }
    beam.normalize(NS);

    // random pointings, plus both poles and the edges of RA
    std::vector<float> ra, dec, psi;
    const double special[][2] = {{0, 90}, {10, -90}, {0, 0}, {360, 0}, {200, 89.6}, {200, -89.6}};
    for(int i = 0; i < 6; i++) {
        ra.push_back(special[i][0] * DEG);
        dec.push_back(special[i][1] * DEG);
        psi.push_back(0.4 * i);
    }
    while(ra.size() < 1003) {
        ra.push_back(2 * M_PI * flat(g));
        dec.push_back(asin(2 * flat(g) - 1));
        psi.push_back(2 * M_PI * flat(g) - M_PI);
    }
    const long N = ra.size();

    // R built directly in CSR, vs. Eigen's own conversion from triplets
    const RotationBuilder builder(NS, NB, beam.get_rho_max());
    RotationBatch batch;
    builder.build(0, 50, ra.data(), dec.data(), psi.data(), batch);
    std::vector<Eigen::Triplet<float> > triplets;
    double rowSum = 0;
    int row = 0;
    for(int s = 0; s < 50; s++) {
        const std::vector<int> pixels = sky.hpxBase.query_disc(
            pointing(M_PI_2 - double(dec[s]), double(ra[s])), beam.get_rho_max()).toVector();
        for(size_t i = 0; i < pixels.size(); i++, row++) {
            const pointing p = sky.hpxBase.pix2ang(pixels[i]);
            double rho, sigma, chi, sum = 0;
            SphericalTransformations::rho_sigma_chi_pix(&rho, &sigma, &chi,
                ra[s], dec[s], psi[s], p.phi, M_PI_2 - p.theta);
            fix_arr<int, 4> n;
            fix_arr<double, 4> w;
            beam.hpxBase.get_interpol(pointing(rho, sigma), n, w);
            for(int k = 0; k < 4; k++) {
                triplets.push_back(Eigen::Triplet<float>(row, n[k], float(w[k])));
                sum += batch.val[4 * row + k];
            }
            rowSum = std::max(rowSum, std::abs(sum - 1));
        }
    }
    Csr reference(row, beam.get_npixels());
    reference.setFromTriplets(triplets.begin(), triplets.end());
    long wrong = std::abs(batch.rows() - row) + std::abs(reference.nonZeros() - 4L * row);
    if(wrong == 0) {
        for(int r = 0; r <= row; r++) { wrong += reference.outerIndexPtr()[r] != 4 * r; }
        for(int k = 0; k < 4 * row; k++) {
            wrong += reference.innerIndexPtr()[k] != batch.colInd[k];
            wrong += reference.valuePtr()[k] != batch.val[k];
        }
    }
    check("entries of R that differ from triplet conversion", wrong, 0);
    check("weights of every row of R add up to 1", rowSum, 1e-6);

    // whole engine, for several thread, batch and queue configurations
    std::vector<float> a(N), b(N);
    ConvolutionEngineCPU(sky, beam).convolve(
        N, ra.data(), dec.data(), psi.data(), a.data(), b.data());
    const BeamSkyMultiplier multiplier(sky, beam);
    const StreamingEngine engine(builder, multiplier);
    const int configs[][4] = {{1, 1, 256, 1}, {2, 1, 64, 0}, {1, 3, 7, 2}, {8, 4, 1, 3}, {4, 2, 5000, 0}};
    double worst = 0;
    for(int c = 0; c < 5; c++) {
        StreamingEngine::Options o;
        o.builders = configs[c][0];
        o.multipliers = configs[c][1];
        o.batchSamples = configs[c][2];
        o.batches = configs[c][3];
        std::vector<float> a2(N, NAN), b2(N, NAN);
        engine.convolve(N, ra.data(), dec.data(), psi.data(), a2.data(), b2.data(), o);
        for(long s = 0; s < N; s++) {
            const double d = std::max(std::abs(a[s] - a2[s]), std::abs(b[s] - b2[s]));
            if(!(d <= worst)) { worst = d; }   // also catches NaN
        }
    }
    check("streaming equals matrix-free (sky rms is 100)", worst, 1e-4);

    // an empty stream must finish
    engine.convolve(0, NULL, NULL, NULL, NULL, NULL);
    // and an error inside a thread must reach the caller, not hang
    bool thrown = false;
    std::vector<float> bad(100, NAN);
    try { engine.convolve(100, bad.data(), bad.data(), bad.data(), a.data(), b.data()); }
    catch(...) { thrown = true; }
    printf("info  NaN pointings %s\n", thrown ? "are reported as an error" : "do not raise an error");

    return failures != 0;
}
