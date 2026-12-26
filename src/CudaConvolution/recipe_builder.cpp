#include "recipe_builder.hpp"

#include <algorithm>
#include <cmath>

#include <pointing.h>
#include <rangeset.h>

RecipeBuilder::RecipeBuilder(int nsideSky, double _rhoMax)
: hpxSky(nsideSky, RING, SET_NSIDE), rhoMax(std::min(_rhoMax, M_PI))
{
    // pixels with their center inside the beam are completely inside a disc
    // that is one pixel larger, and all pixels have the same area
    const double larger = std::min(rhoMax + hpxSky.max_pixrad(), M_PI);
    maxRows = std::min(long(hpxSky.Npix()),
        long(0.5 * (1.0 - cos(larger)) * hpxSky.Npix()) + 1);
    // rings are never closer than 2 / (3 nside), and a ring has two runs if it
    // crosses longitude zero
    maxRuns = 2 * std::min(4L * nsideSky, long(2.0 * larger * nsideSky * 1.5) + 2);
}

void RecipeBuilder::build(
    int nSamples, const float* ra, const float* dec, const float* psi, Recipe& recipe) const
{
    int rows = 0;
    int runs = 0;
    int largest = 0;
    rangeset<int> disc;
    for(int s = 0; s < nSamples; s++)
    {
        recipe.basis[s] = rotation::antenna_basis<float>(ra[s], dec[s], psi[s]);
        recipe.sampleBegin[s] = rows;
        hpxSky.query_disc(pointing(M_PI_2 - double(dec[s]), double(ra[s])), rhoMax, disc);
        for(tsize i = 0; i < disc.nranges(); i++)
        {
            recipe.runBegin[runs] = rows;
            recipe.runPixel[runs] = disc.ivbegin(i);
            recipe.runSample[runs] = s;
            rows += disc.ivend(i) - disc.ivbegin(i);
            runs++;
        }
        largest = std::max(largest, rows - recipe.sampleBegin[s]);
    }
    recipe.sampleBegin[nSamples] = rows;
    recipe.runBegin[runs] = rows;
    recipe.samples = nSamples;
    recipe.runs = runs;
    recipe.rows = rows;
    recipe.maxRowsPerSample = largest;
}

size_t RecipeBuilder::bytes(const Recipe& r)
{
    return r.samples * (sizeof(rotation::Basis<float>) + sizeof(int))
         + r.runs * 3 * sizeof(int) + 2 * sizeof(int);
}

std::vector<Vec4> sky_angles_table(const Healpix_Base& sky)
{
    std::vector<Vec4> table(sky.Npix());
    for(int pix = 0; pix < sky.Npix(); pix++)
    {
        const pointing p = sky.pix2ang(pix);
        table[pix].x = float(cos(p.phi));
        table[pix].y = float(sin(p.phi));
        table[pix].z = float(cos(p.theta));
        table[pix].w = float(sin(p.theta));
    }
    return table;
}

std::vector<rotation::Ring<float> > ring_table(const Healpix_Base& beam)
{
    const int last = 4 * beam.Nside() - 1;
    std::vector<rotation::Ring<float> > table(last + 1);
    std::vector<double> theta(last + 1);
    table[0] = rotation::Ring<float>();
    for(int ring = 1; ring <= last; ring++)
    {
        rotation::Ring<float>& r = table[ring];
        bool shifted;
        beam.get_ring_info2(ring, r.start, r.length, theta[ring], shifted);
        r.pixPerRadian = float(r.length / (2.0 * M_PI));
        r.offset = shifted ? 0.5f : 0.0f;
        r.theta = float(theta[ring]);
        r.perTheta = 0.0f;
    }
    for(int ring = 1; ring < last; ring++)
    {
        table[ring].perTheta = float(1.0 / (theta[ring + 1] - theta[ring]));
    }
    return table;
}

int beam_pixels_within(const Healpix_Base& beam, double rhoMax)
{
    // first ring beyond rhoMax, plus one more in case of rounding
    const int last = 4 * beam.Nside() - 1;
    int beyond = 0;
    for(int ring = 1; ring <= last && beyond < 2; ring++)
    {
        int start, length;
        double theta;
        bool shifted;
        beam.get_ring_info2(ring, start, length, theta, shifted);
        beyond += theta > rhoMax;
        if(beyond == 2) { return start + length; }
    }
    return beam.Npix();
}
