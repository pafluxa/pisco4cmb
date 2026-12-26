#include "convolution_engine_cpu.hpp"

#include <cmath>

#include <arr.h>
#include <pointing.h>
#include <rangeset.h>

#include "Sphtrigo/sphtrigo.hpp"

ConvolutionEngineCPU::ConvolutionEngineCPU(const Sky& _sky, const PolBeam& _beam)
: sky(_sky), beam(_beam),
  raPixSky(_sky.get_npixels()), decPixSky(_sky.get_npixels())
{
    for(int pix = 0; pix < sky.get_npixels(); pix++)
    {
        pointing p = sky.hpxBase.pix2ang(pix);
        raPixSky[pix] = p.phi;
        decPixSky[pix] = M_PI_2 - p.theta;
    }
}

void ConvolutionEngineCPU::convolve_sample(
    double ra, double dec, double psi, float* a, float* b) const
{
    const float *I = sky.get_I(), *Q = sky.get_Q(), *U = sky.get_U();
    const float *Ia = beam.get_I_beam('a'), *Ib = beam.get_I_beam('b');
    const float *Qa = beam.get_Q_beam('a'), *Qb = beam.get_Q_beam('b');
    const float *Ua = beam.get_U_beam('a'), *Ub = beam.get_U_beam('b');

    double sumA = 0.0;
    double sumB = 0.0;

    // sky pixels whose center is inside the beam, as a list of ranges
    rangeset<int> disc;
    sky.hpxBase.query_disc(pointing(M_PI_2 - dec, ra), beam.get_rho_max(), disc);

    for(tsize r = 0; r < disc.nranges(); r++)
    {
        for(int pix = disc.ivbegin(r); pix < disc.ivend(r); pix++)
        {
            double rho, sigma, chi;
            SphericalTransformations::rho_sigma_chi_pix(
                &rho, &sigma, &chi, ra, dec, psi, raPixSky[pix], decPixSky[pix]);

            // interpolate the beams at (rho, sigma): one row of matrix R
            fix_arr<int, 4> n;
            fix_arr<double, 4> w;
            beam.hpxBase.get_interpol(pointing(rho, sigma), n, w);
            double bIa = 0, bQa = 0, bUa = 0, bIb = 0, bQb = 0, bUb = 0;
            for(int k = 0; k < 4; k++)
            {
                bIa += w[k] * Ia[n[k]];
                bQa += w[k] * Qa[n[k]];
                bUa += w[k] * Ua[n[k]];
                bIb += w[k] * Ib[n[k]];
                bQb += w[k] * Qb[n[k]];
                bUb += w[k] * Ub[n[k]];
            }

            // rotate the sky to the co-polarization direction at this pixel.
            // detector b is orthogonal to a, hence the minus sign.
            const double c2 = cos(2.0 * chi);
            const double s2 = sin(2.0 * chi);
            const double Qr =  c2 * Q[pix] + s2 * U[pix];
            const double Ur = -s2 * Q[pix] + c2 * U[pix];
            sumA += I[pix] * bIa + Qr * bQa + Ur * bUa;
            sumB += I[pix] * bIb - Qr * bQb - Ur * bUb;
        }
    }
    *a = float(sumA);
    *b = float(sumB);
}

void ConvolutionEngineCPU::convolve(
    long nSamples,
    const float* ra, const float* dec, const float* psi,
    float* a, float* b) const
{
    // discs near the poles take different time, so balance dynamically
    #pragma omp parallel for schedule(dynamic, 256)
    for(long s = 0; s < nSamples; s++)
    {
        convolve_sample(ra[s], dec[s], psi[s], a + s, b + s);
    }
}
