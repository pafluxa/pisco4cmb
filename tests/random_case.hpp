/* A random sky, beams with cross-pol and no symmetry, and pointings that
 * include the poles and the edges of RA. */
#ifndef PISCO_RANDOMCASEH
#define PISCO_RANDOMCASEH

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

#include <unistd.h>

#include <pointing.h>

#include <Polbeam/polbeam.hpp>
#include <Sky/sky.hpp>

struct RandomCase
{
    Sky sky;
    PolBeam beam;
    std::vector<float> ra, dec, psi;

    RandomCase(int nsideSky, int nsideBeam, double rhoMax, int samples)
    : sky(nsideSky), beam(nsideBeam, rhoMax)
    {
        std::ostringstream path;
        path << "pisco_random_case_" << getpid() << ".txt";
        std::mt19937 g(11);
        std::normal_distribution<double> gauss;
        std::uniform_real_distribution<double> flat;
        {
            std::ofstream f(path.str().c_str());
            for(int i = 0; i < sky.get_npixels(); i++) {
                f << 100 * gauss(g) << " " << gauss(g) << " " << gauss(g) << " 0\n";
            }
        }
        sky.allocate_buffers();
        sky.load_sky_data_from_txt(path.str());

        beam.allocate_buffers();
        const double width = std::min(rhoMax, M_PI) / 4;
        for(char det = 'a'; det <= 'b'; det++) {
            std::ofstream f(path.str().c_str());
            for(int i = 0; i < beam.get_npixels(); i++) {
                const pointing p = beam.hpxBase.pix2ang(i);
                const double x = p.theta / width * (det == 'a' ? 1.0 : 1.1);
                const double m = exp(-0.5 * x * x * (1 + 0.3 * cos(2 * p.phi + 0.5)));
                f << m << " 0 " << 0.2 * m * sin(p.phi) << " 0.5\n";
            }
            f.close();
            beam.load_beam_data_from_txt(det, path.str());
        }
        beam.normalize(nsideSky);
        std::remove(path.str().c_str());

        const double special[][2] = {
            {0, 90}, {10, -90}, {0, 0}, {360, 0}, {200, 89.6}, {200, -89.6}};
        for(int i = 0; i < 6; i++) {
            ra.push_back(special[i][0] * M_PI / 180);
            dec.push_back(special[i][1] * M_PI / 180);
            psi.push_back(0.4 * i);
        }
        while(int(ra.size()) < samples) {
            ra.push_back(2 * M_PI * flat(g));
            dec.push_back(asin(2 * flat(g) - 1));
            psi.push_back(2 * M_PI * flat(g) - M_PI);
        }
    }
};

#endif
