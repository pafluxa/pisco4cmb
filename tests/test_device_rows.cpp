/* Runs on the CPU the code that the GPU executes for each row, and compares it
 * with rho_sigma_chi_pix + HEALPix, and with the matrix-free engine. */
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

#include <Convolution/convolution_engine_cpu.hpp>
#include <Convolution/rotation_batch.hpp>
#include <CudaConvolution/recipe_builder.hpp>

#include "random_case.hpp"

static int failures = 0;

static void check(const char* what, double value, double limit)
{
    const bool ok = value <= limit;   // false for NaN too
    printf("%s  %-46s %.2e (limit %.0e)\n", ok ? "ok  " : "FAIL", what, value, limit);
    failures += !ok;
}

static void run(int nsideSky, int nsideBeam, double rhoMax, double limitChi)
{
    printf("NSIDE %d and %d, %.2f rad\n", nsideSky, nsideBeam, rhoMax);
    const RandomCase c(nsideSky, nsideBeam, rhoMax, 200);
    const int samples = int(c.ra.size());

    // recipe
    const RecipeBuilder builder(nsideSky, rhoMax);
    std::vector<rotation::Basis<float> > basis(samples);
    std::vector<int> sampleBegin(samples + 1);
    std::vector<int> runBegin(samples * builder.max_runs_per_sample() + 1);
    std::vector<int> runPixel(runBegin.size()), runSample(runBegin.size());
    Recipe recipe = {0, 0, 0, 0, basis.data(), sampleBegin.data(),
        runBegin.data(), runPixel.data(), runSample.data()};
    builder.build(samples, c.ra.data(), c.dec.data(), c.psi.data(), recipe);
    check("  largest sample / most rows allowed",
        recipe.maxRowsPerSample / double(builder.max_rows_per_sample()), 1);
    check("  runs / most runs allowed",
        recipe.runs / double(samples * builder.max_runs_per_sample()), 1);

    // tables. The beam only has the pixels that will be sent to the GPU, so
    // memory checkers can tell if that is not enough
    const std::vector<rotation::Ring<float> > rings = ring_table(c.beam.hpxBase);
    const std::vector<Vec4> skyAngles = sky_angles_table(c.sky.hpxBase);
    const int beamPixels = beam_pixels_within(c.beam.hpxBase, rhoMax);
    std::vector<Vec4> sky(c.sky.get_npixels()), beamA(beamPixels), beamB(beamPixels);
    for(size_t i = 0; i < sky.size(); i++) {
        const Vec4 v = {c.sky.get_I()[i], c.sky.get_Q()[i], c.sky.get_U()[i], 0};
        sky[i] = v;
    }
    for(int i = 0; i < beamPixels; i++) {
        const Vec4 p = {c.beam.get_I_beam('a')[i], c.beam.get_Q_beam('a')[i], c.beam.get_U_beam('a')[i], 0};
        const Vec4 q = {c.beam.get_I_beam('b')[i], c.beam.get_Q_beam('b')[i], c.beam.get_U_beam('b')[i], 0};
        beamA[i] = p;
        beamB[i] = q;
    }
    const Tables tables = {nsideBeam, rings.data(), skyAngles.data(), sky.data(),
        beamA.data(), beamB.data()};

    // build R
    const size_t rows = recipe.rows;
    std::vector<int> col(4 * rows), skyPix(rows);
    std::vector<float> val(4 * rows), c2(rows), s2(rows);
    const Matrix matrix = {col.data(), val.data(), skyPix.data(), c2.data(), s2.data()};
    const BuildRow build = {tables, recipe, matrix};
    for(int r = recipe.rows - 1; r >= 0; r--) { build(r); }

    RotationBatch reference;
    RotationBuilder(nsideSky, nsideBeam, rhoMax).build(
        0, samples, c.ra.data(), c.dec.data(), c.psi.data(), reference);
    double weights = 0, chi = 0, chiOpposite = 0;
    long wrongPixel = std::labs(long(rows) - reference.rows()), unsorted = 0, outside = 0;
    for(size_t r = 0; r < rows && wrongPixel == 0; r++)
    {
        wrongPixel += skyPix[r] != reference.skyPix[r];
        std::map<int, double> d;
        for(size_t k = 4 * r; k < 4 * r + 4; k++) {
            d[reference.colInd[k]] += reference.val[k];
            d[col[k]] -= val[k];
            unsorted += k > 4 * r && col[k] <= col[k - 1];
            outside += col[k] < 0 || col[k] >= beamPixels;
        }
        double sum = 0;
        for(std::map<int, double>::iterator i = d.begin(); i != d.end(); ++i) {
            sum += std::abs(i->second);
        }
        if(!(sum <= weights)) { weights = sum; }
        const double e = std::max(std::abs(c2[r] - reference.c2chi[r]),
                                  std::abs(s2[r] - reference.s2chi[r]));
        // the angle changes arbitrarily fast around the point opposite to the
        // beam center, so it cannot be compared there
        const double theta = c.beam.hpxBase.pix2ang(col[4 * r]).theta;
        double& worst = theta > 177 * M_PI / 180 ? chiOpposite : chi;
        if(!(e <= worst)) { worst = e; }
    }
    check("  wrong number of rows, or wrong sky pixels", wrongPixel, 0);
    check("  columns out of order", unsorted, 0);
    check("  columns out of the part of the beam sent", outside, 0);
    check("  weights, largest error of a row", weights, 5e-3);
    check("  cos and sin of 2 chi, largest error", chi, limitChi);
    if(chiOpposite > 0) {
        printf("info    same, opposite to the beam center              %.2e\n", chiOpposite);
    }
    if(outside) { return; }

    // multiply, with our own code and as it is done after cuSPARSE
    std::vector<float> aligned(6 * rows);
    for(size_t r = 0; r < rows; r++) {
        for(size_t k = 4 * r; k < 4 * r + 4; k++) {
            const Vec4 p = beamA[col[k]], q = beamB[col[k]];
            const float x[6] = {p.x, p.y, p.z, q.x, q.y, q.z};
            for(int i = 0; i < 6; i++) { aligned[6 * r + i] += val[k] * x[i]; }
        }
    }
    const MultiplyRow multiply = {tables, matrix};
    const DotRow dot = {tables, matrix, aligned.data()};
    std::vector<float> a(samples), b(samples);
    ConvolutionEngineCPU(c.sky, c.beam).convolve(
        samples, c.ra.data(), c.dec.data(), c.psi.data(), a.data(), b.data());
    double worst = 0;
    for(int s = 0; s < samples; s++)
    {
        double sums[4] = {0, 0, 0, 0};
        for(int r = sampleBegin[s]; r < sampleBegin[s + 1]; r++) {
            float x, y;
            multiply(r, x, y);
            sums[0] += x;
            sums[1] += y;
            dot(r, x, y);
            sums[2] += x;
            sums[3] += y;
        }
        for(int i = 0; i < 4; i++) {
            const double e = std::abs(sums[i] - (i % 2 ? b[s] : a[s]));
            if(!(e <= worst)) { worst = e; }
        }
    }
    check("  signal vs. matrix-free (sky rms is 100)", worst, 1e-2);
}

int main()
{
    run(64, 256, 0.2, 1e-5);
    run(128, 1024, 20 * M_PI / 180, 1e-5);
    run(32, 64, 4.0, 1e-3);     // whole sphere
    return failures != 0;
}
