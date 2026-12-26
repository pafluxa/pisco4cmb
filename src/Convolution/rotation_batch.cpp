#include "rotation_batch.hpp"

#include <algorithm>
#include <cmath>

#include <arr.h>
#include <pointing.h>
#include <rangeset.h>

#include "Sphtrigo/sphtrigo.hpp"

RotationBuilder::RotationBuilder(int nsideSky, int nsideBeam, double _rhoMax, Method _method)
: method(_method),
  hpxSky(nsideSky, RING, SET_NSIDE), hpxBeam(nsideBeam, RING, SET_NSIDE),
  rhoMax(_rhoMax), raPixSky(hpxSky.Npix()), decPixSky(hpxSky.Npix())
{
    for(int pix = 0; pix < hpxSky.Npix(); pix++)
    {
        pointing p = hpxSky.pix2ang(pix);
        raPixSky[pix] = p.phi;
        decPixSky[pix] = M_PI_2 - p.theta;
    }
    if(method == FAST_SINGLE) { fill_tables(single); }
    if(method == FAST_DOUBLE) { fill_tables(dbl); }
}

template <typename T>
void RotationBuilder::fill_tables(FastTables<T>& t) const
{
    const int nPix = hpxSky.Npix();
    t.sky.cosPhi.resize(nPix);
    t.sky.sinPhi.resize(nPix);
    t.sky.cosTheta.resize(nPix);
    t.sky.sinTheta.resize(nPix);
    for(int pix = 0; pix < nPix; pix++)
    {
        t.sky.cosPhi[pix] = T(cos(raPixSky[pix]));
        t.sky.sinPhi[pix] = T(sin(raPixSky[pix]));
        t.sky.cosTheta[pix] = T(sin(decPixSky[pix]));
        t.sky.sinTheta[pix] = T(cos(decPixSky[pix]));
    }

    RingTables<T>& r = t.rings;
    const int nRings = 4 * hpxBeam.Nside() + 1;
    std::vector<double> theta(nRings);
    r.nside = hpxBeam.Nside();
    r.start.assign(nRings, 0);
    r.length.assign(nRings, 4);
    r.pixPerRadian.assign(nRings, T(0));
    r.offset.assign(nRings, T(0));
    r.theta.assign(nRings, T(0));
    r.perTheta.assign(nRings, T(0));
    for(int ring = 1; ring < nRings - 1; ring++)
    {
        bool shifted;
        hpxBeam.get_ring_info2(ring, r.start[ring], r.length[ring], theta[ring], shifted);
        r.pixPerRadian[ring] = T(r.length[ring] / (2.0 * M_PI));
        r.offset[ring] = shifted ? T(0.5) : T(0);
        r.theta[ring] = T(theta[ring]);
    }
    for(int ring = 1; ring < nRings - 2; ring++)
    {
        r.perTheta[ring] = T(1.0 / (theta[ring + 1] - theta[ring]));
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
    switch(method)
    {
        case FAST_DOUBLE: fill_fast(dbl, nSamples, ra, dec, psi, batch); break;
        case FAST_SINGLE: fill_fast(single, nSamples, ra, dec, psi, batch); break;
        case REFERENCE:
            for(int s = 0; s < nSamples; s++)
            {
                for(int r = batch.sampleBegin[s]; r < batch.sampleBegin[s + 1]; r++)
                {
                    fill_reference(ra[s], dec[s], psi[s], r, batch);
                }
            }
            break;
    }
}

void RotationBuilder::fill_reference(
    double ra, double dec, double psi, int r, RotationBatch& batch) const
{
    const int pix = batch.skyPix[r];
    double rho, sigma, chi;
    SphericalTransformations::rho_sigma_chi_pix(
        &rho, &sigma, &chi, ra, dec, psi, raPixSky[pix], decPixSky[pix]);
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

template <typename T>
void RotationBuilder::fill_fast(
    const FastTables<T>& tables, int nSamples,
    const float* ra, const float* dec, const float* psi,
    RotationBatch& batch) const
{
    SkyPixels<T> in;
    std::vector<int> polar;
    for(int s = 0; s < nSamples; s++)
    {
        const int first = batch.sampleBegin[s];
        const int n = batch.sampleBegin[s + 1] - first;
        if(n == 0) { continue; }
        if(int(polar.size()) < n)
        {
            in.cosPhi.resize(n);
            in.sinPhi.resize(n);
            in.cosTheta.resize(n);
            in.sinTheta.resize(n);
            polar.resize(n);
        }
        // pixels come in runs, one per ring, so copy run by run
        for(int i = 0; i < n; )
        {
            const int pix = batch.skyPix[first + i];
            int run = 1;
            while(i + run < n && batch.skyPix[first + i + run] == pix + run) { run++; }
            std::copy_n(&tables.sky.cosPhi[pix], run, &in.cosPhi[i]);
            std::copy_n(&tables.sky.sinPhi[pix], run, &in.sinPhi[i]);
            std::copy_n(&tables.sky.cosTheta[pix], run, &in.cosTheta[i]);
            std::copy_n(&tables.sky.sinTheta[pix], run, &in.sinTheta[i]);
            i += run;
        }
        const int nPolar = rotation_kernel(
            tables.rings, n, ra[s], dec[s], psi[s], in,
            &batch.c2chi[first], &batch.s2chi[first],
            &batch.colInd[4 * size_t(first)], &batch.val[4 * size_t(first)],
            polar.data());
        // the few rows at the poles of the beam grid are left to HEALPix
        for(int i = 0, left = nPolar; left > 0; i++)
        {
            if(polar[i])
            {
                fill_reference(ra[s], dec[s], psi[s], first + i, batch);
                left--;
            }
        }
    }
}
