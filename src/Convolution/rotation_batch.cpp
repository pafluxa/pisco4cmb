#include "rotation_batch.hpp"

#include <algorithm>
#include <cmath>

#include <arr.h>
#include <pointing.h>
#include <rangeset.h>

#include "Sphtrigo/sphtrigo.hpp"

RotationBuilder::RotationBuilder(int nsideSky, int nsideBeam, double _rhoMax)
: hpxSky(nsideSky, RING, SET_NSIDE), hpxBeam(nsideBeam, RING, SET_NSIDE),
  rhoMax(_rhoMax), raPixSky(hpxSky.Npix()), decPixSky(hpxSky.Npix())
{
    for(int pix = 0; pix < hpxSky.Npix(); pix++)
    {
        pointing p = hpxSky.pix2ang(pix);
        raPixSky[pix] = p.phi;
        decPixSky[pix] = M_PI_2 - p.theta;
    }
}

long RotationBuilder::rows_per_sample() const
{
    const double fraction = 0.5 * (1.0 - cos(std::min(rhoMax, M_PI)));
    return long(ceil(fraction * hpxSky.Npix())) + 1;
}

void RotationBuilder::build(
    long firstSample, int nSamples,
    const float* ra, const float* dec, const float* psi,
    RotationBatch& batch) const
{
    // first pass: finding the pixels inside the beam gives the size of R
    batch.firstSample = firstSample;
    batch.sampleBegin.assign(1, 0);
    batch.skyPix.clear();
    rangeset<int> disc;
    for(int s = 0; s < nSamples; s++)
    {
        hpxSky.query_disc(pointing(M_PI_2 - double(dec[s]), double(ra[s])), rhoMax, disc);
        for(tsize i = 0; i < disc.nranges(); i++)
        {
            for(int pix = disc.ivbegin(i); pix < disc.ivend(i); pix++)
            {
                batch.skyPix.push_back(pix);
            }
        }
        batch.sampleBegin.push_back(int(batch.skyPix.size()));
    }
    const size_t rows = batch.skyPix.size();
    batch.c2chi.resize(rows);
    batch.s2chi.resize(rows);
    batch.colInd.resize(4 * rows);
    batch.val.resize(4 * rows);

    // second pass: entries of row r go to 4r, 4r + 1, 4r + 2 and 4r + 3
    for(int s = 0; s < nSamples; s++)
    {
        for(int r = batch.sampleBegin[s]; r < batch.sampleBegin[s + 1]; r++)
        {
            const int pix = batch.skyPix[r];
            double rho, sigma, chi;
            SphericalTransformations::rho_sigma_chi_pix(
                &rho, &sigma, &chi,
                ra[s], dec[s], psi[s], raPixSky[pix], decPixSky[pix]);
            batch.c2chi[r] = float(cos(2.0 * chi));
            batch.s2chi[r] = float(sin(2.0 * chi));

            fix_arr<int, 4> n;
            fix_arr<double, 4> w;
            hpxBeam.get_interpol(pointing(rho, sigma), n, w);
            // CSR wants columns in ascending order: insertion sort, as there
            // are only 4 and HEALPix returns them almost sorted
            int* col = &batch.colInd[4 * size_t(r)];
            float* val = &batch.val[4 * size_t(r)];
            for(int k = 0; k < 4; k++)
            {
                int j = k;
                for(; j > 0 && col[j - 1] > n[k]; j--)
                {
                    col[j] = col[j - 1];
                    val[j] = val[j - 1];
                }
                col[j] = n[k];
                val[j] = float(w[k]);
            }
        }
    }
}
