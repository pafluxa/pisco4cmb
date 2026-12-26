/* Self-checks of the CPU engine against cases with known answers. */
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

#include <Convolution/convolution_engine_cpu.hpp>
#include <Mapper/mapper.hpp>
#include <geom_utils.h>
#include <pointing.h>

static const double DEG = M_PI / 180.0;
static const int NS = 64, NB = 256;
static int failures = 0;

static void check(const char* what, double value, double limit)
{
    const bool ok = value <= limit;   // false for NaN too
    printf("%s  %-52s %.2e (limit %.0e)\n", ok ? "ok  " : "FAIL", what, value, limit);
    failures += !ok;
}

static void write_sky(const char* path, bool uniform)
{
    std::mt19937 g(7);
    std::normal_distribution<double> d;
    std::ofstream f(path);
    for(int i = 0; i < 12 * NS * NS; i++) {
        if(uniform) f << "1 0 0 0\n";
        else f << 100 * d(g) << " " << d(g) << " " << d(g) << " 0\n";
    }
}

/* round 4 deg beam whose field is turned by `angle` from co- to cross-pol */
static void write_beam(const char* path, double angle)
{
    Healpix_Base h(NB, RING, SET_NSIDE);
    const double s = 4 * DEG / 2.35482;
    FILE* f = fopen(path, "w");
    for(int i = 0; i < h.Npix(); i++) {
        const double r = h.pix2ang(i).theta;
        const double m = exp(-r * r / (4 * s * s));
        fprintf(f, "%.12g 0 %.12g 0\n", m * cos(angle), m * sin(angle));
    }
    fclose(f);
}

/* the 4 deg Gaussian summed over sky pixel centers, over its exact integral.
 * this is not 1: near the poles the HEALPix grid alone is off by 1.6% here. */
static double grid_sum(const Healpix_Base& h, double ra, double dec)
{
    const double s = 4 * DEG / 2.35482;
    const vec3 c = pointing(M_PI_2 - dec, ra).to_vec3();
    double sum = 0, integral = 0;
    for(int i = 0; i < h.Npix(); i++) {
        const double r = v_angle(c, h.pix2vec(i));
        sum += exp(-r * r / (2 * s * s));
    }
    const double dr = 1e-5;
    for(double r = dr / 2; r < 12 * s; r += dr) {
        integral += 2 * M_PI * sin(r) * exp(-r * r / (2 * s * s)) * dr;
    }
    return sum * 4 * M_PI / h.Npix() / integral;
}

static void load(PolBeam& beam, const char* path)
{
    beam.allocate_buffers();
    beam.load_beam_data_from_txt('a', path);
    beam.load_beam_data_from_txt('b', path);
    beam.normalize(NS);
}

int main()
{
    write_sky("test_uniform.txt", true);
    write_sky("test_random.txt", false);
    write_beam("test_copol.txt", 0.0);
    write_beam("test_xpol.txt", 20 * DEG);

    Sky uniform(NS), random(NS);
    uniform.allocate_buffers();
    uniform.load_sky_data_from_txt("test_uniform.txt");
    random.allocate_buffers();
    random.load_sky_data_from_txt("test_random.txt");

    PolBeam copol(NB, 0.4), xpol(NB, 0.4), sphere(NB);
    load(copol, "test_copol.txt");
    load(xpol, "test_xpol.txt");
    load(sphere, "test_copol.txt");

    ConvolutionEngineCPU onUniform(uniform, copol);
    ConvolutionEngineCPU onRandom(random, copol);
    ConvolutionEngineCPU withXpol(random, xpol);
    ConvolutionEngineCPU fullSphere(random, sphere);

    // pointings all over the sky, including both poles
    std::vector<double> dec = {-90, -89.5, -88, -60, -30, 0, 41.8, 75, 88, 89.5, 90};
    double unit = 0, turn = 0, wide = 0, ortho = 0;
    for(size_t i = 0; i < dec.size(); i++)
    {
        const double ra = 0.7 * i, psi = 0.3 * i, t = 20 * DEG;
        float a, b, a2, b2, a3, b3;
        onUniform.convolve_sample(ra, dec[i] * DEG, psi, &a, &b);
        unit = std::max(unit, std::abs(a - grid_sum(uniform.hpxBase, ra, dec[i] * DEG)));
        // field turned by t == co-polar detector turned by t (round beam)
        withXpol.convolve_sample(ra, dec[i] * DEG, psi, &a, &b);
        onRandom.convolve_sample(ra, dec[i] * DEG, psi + t, &a2, &b2);
        turn = std::max(turn, double(std::max(std::abs(a - a2), std::abs(b - b2))));
        // a beam stored over the whole sphere gives the same as a disc
        fullSphere.convolve_sample(ra, dec[i] * DEG, psi + t, &a3, &b3);
        wide = std::max(wide, double(std::abs(a2 - a3)));
        // detector b is detector a turned by 90 degrees
        onRandom.convolve_sample(ra, dec[i] * DEG, psi + t + M_PI_2, &a3, &b3);
        ortho = std::max(ortho, double(std::abs(b2 - a3)));
    }
    // what is left is beam pixelization and interpolation
    check("uniform sky, vs. analytic beam on the same grid", unit, 5e-3);
    check("cross-pol beam equals rotated detector", turn, 1e-4);
    check("full-sphere beam equals truncated beam", wide, 1e-4);
    check("detector b equals detector a at +90 deg", ortho, 1e-4);

    // map-maker recovers I, Q, U exactly from ideal samples
    Mapper mapper(1);
    Healpix_Base h(1, RING, SET_NSIDE);
    double err = 0;
    std::vector<float> ra, de, pa, d;
    for(int p = 0; p < 12; p++) for(int k = 0; k < 3; k++) {
        const pointing q = h.pix2ang(p);
        const double x = 45 * k * DEG;
        ra.push_back(q.phi); de.push_back(M_PI_2 - q.theta); pa.push_back(x);
        d.push_back(p + 2 * cos(2 * x) - 3 * sin(2 * x));
    }
    mapper.accumulate_data(d.size(), ra.data(), de.data(), pa.data(), 0.0, d.data());
    mapper.solve_map();
    for(int p = 0; p < 12; p++) {
        err = std::max(err, double(std::abs(mapper.get_stokes_I()[p] - p)));
        err = std::max(err, double(std::abs(mapper.get_stokes_Q()[p] - 2)));
        err = std::max(err, double(std::abs(mapper.get_stokes_U()[p] + 3)));
    }
    check("map-maker recovers I, Q and U", err, 1e-5);

    return failures != 0;
}
