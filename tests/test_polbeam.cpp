/* Checks which pixels PolBeam stores, and that it is normalized so that what
 * the convolution actually uses, the interpolated beam, integrates to 1. */
#include <algorithm>
#include <cmath>
#include <cstdio>

#include <pointing.h>

#include <Convolution/rotation_batch.hpp>
#include <Polbeam/polbeam.hpp>

static const double DEG = M_PI / 180.0;
static const int NSIDE_SKY = 128;
static int failures = 0;

static void check(const char* what, double value, double limit)
{
    const bool ok = value <= limit;   // false for NaN too
    printf("%s  %-52s %.2e (limit %.0e)\n", ok ? "ok  " : "FAIL", what, value, limit);
    failures += !ok;
}

/* brute force integral of the interpolated beam, in units of sky pixels */
static double integral(const PolBeam& beam, char det)
{
    const int nRho = 3000, nSigma = 360;
    const double rhoMax = std::min(beam.get_rho_max(), M_PI);
    const float* I = beam.get_I_beam(det);
    double sum = 0;
    for(int i = 0; i < nRho; i++) {
        const double rho = (i + 0.5) * rhoMax / nRho;
        for(int j = 0; j < nSigma; j++) {
            fix_arr<int, 4> n;
            fix_arr<double, 4> w;
            beam.hpxBase.get_interpol(pointing(rho, (j + 0.5) * 2 * M_PI / nSigma), n, w);
            for(int k = 0; k < 4; k++) { sum += sin(rho) * w[k] * I[n[k]]; }
        }
    }
    sum *= (rhoMax / nRho) * (2 * M_PI / nSigma);
    return sum * 12.0 * NSIDE_SKY * NSIDE_SKY / (4 * M_PI);
}

static void test(int nside, double rhoMax, double fwhmX, double fwhmY)
{
    printf("beam NSIDE %d, up to %.2f deg, FWHM %.2f x %.2f deg\n",
        nside, rhoMax / DEG, fwhmX, fwhmY);
    PolBeam beam(nside, rhoMax);
    beam.allocate_buffers();
    beam.make_unpol_gaussian_elliptical_beam('a', fwhmX, fwhmY, 30);
    beam.make_unpol_gaussian_elliptical_beam('b', fwhmY, fwhmX, 0);
    beam.normalize(NSIDE_SKY);
    check("  interpolated beam a integrates to 1", std::abs(integral(beam, 'a') - 1), 2e-6);
    check("  interpolated beam b integrates to 1", std::abs(integral(beam, 'b') - 1), 2e-6);

    // no method to build R may ask for a pixel that is not there
    const float ra[4] = {0.1f, 2.0f, 4.0f, 6.2f};
    const float dec[4] = {0.0f, 1.5f, -1.56f, 0.7f};
    const float psi[4] = {0.0f, 1.0f, -2.0f, 3.0f};
    int last = 0;
    for(int m = 0; m < 3; m++) {
        RotationBatch R;
        RotationBuilder(NSIDE_SKY, nside, rhoMax, RotationBuilder::Method(m)).build(0, 4, ra, dec, psi, R);
        if(R.rows() > 0) {
            last = std::max(last, *std::max_element(R.colInd.begin(), R.colInd.end()));
        }
    }
    check("  largest beam pixel used / pixels stored", (last + 1.0) / beam.get_npixels(), 1);
}

int main()
{
    PolBeam sphere(64), cap(64, 10 * DEG), fine(8192, 1.2 * DEG);
    check("whole sphere by default", std::abs(sphere.get_npixels() - 12 * 64 * 64), 0);
    cap.allocate_buffers();
    sphere.allocate_buffers();
    cap.make_unpol_gaussian_elliptical_beam('a', 5, 3, 20);
    sphere.make_unpol_gaussian_elliptical_beam('a', 5, 3, 20);
    double worst = 0;
    for(int i = 0; i < cap.get_npixels(); i++) {
        worst = std::max(worst, double(std::abs(cap.get_I_beam('a')[i] - sphere.get_I_beam('a')[i])));
    }
    check("stored pixels equal those of the whole sphere", worst, 0);
    const double area = 2 * M_PI * (1 - cos(1.2 * DEG)) / (4 * M_PI) * 12.0 * 8192 * 8192;
    check("NSIDE 8192 up to 1.2 deg: pixels / area of the disc", fine.get_npixels() / area, 1.05);

    test(2048, 1.0 * DEG, 0.5, 0.5);
    test(1024, 1.2 * DEG, 0.5, 0.33);
    test(512, 0.2, 2, 2);
    test(256, 20 * DEG, 4, 6);
    // cut in the middle of the beam, and at a radius smaller than a pixel
    test(256, 2 * DEG, 4, 6);
    test(16, 1 * DEG, 40, 40);
    // reaches the opposite pole
    test(16, M_PI, 150, 100);
    return failures != 0;
}
