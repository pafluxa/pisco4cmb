#include "beam_sky_multiplier.hpp"

#include <Eigen/SparseCore>

BeamSkyMultiplier::BeamSkyMultiplier(const Sky& _sky, const PolBeam& beam)
: sky(_sky), beams(beam.get_npixels(), 6)
{
    const float* columns[6] = {
        beam.get_I_beam('a'), beam.get_Q_beam('a'), beam.get_U_beam('a'),
        beam.get_I_beam('b'), beam.get_Q_beam('b'), beam.get_U_beam('b')};
    for(int c = 0; c < 6; c++)
    {
        beams.col(c) = Eigen::Map<const Eigen::VectorXf>(columns[c], beam.get_npixels());
    }
}

void BeamSkyMultiplier::apply(
    const RotationBatch& R, Workspace& work, float* a, float* b) const
{
    typedef Eigen::SparseMatrix<float, Eigen::RowMajor, int> Csr;

    // rowPtr[r] = 4 * r for any batch, so it only changes if it has to grow
    for(int r = int(work.rowPtr.size()); r <= R.rows(); r++)
    {
        work.rowPtr.push_back(4 * r);
    }
    // use the arrays of the batch in place, nothing is copied nor converted
    const Eigen::Map<const Csr> matrix(
        R.rows(), beams.rows(), 4 * Eigen::Index(R.rows()),
        work.rowPtr.data(), R.colInd.data(), R.val.data());
    work.aligned.noalias() = matrix * beams;

    const float *I = sky.get_I(), *Q = sky.get_Q(), *U = sky.get_U();
    for(int s = 0; s < R.samples(); s++)
    {
        double sumA = 0.0;
        double sumB = 0.0;
        for(int r = R.sampleBegin[s]; r < R.sampleBegin[s + 1]; r++)
        {
            const int pix = R.skyPix[r];
            const float* x = work.aligned.data() + 6 * size_t(r);
            // sky rotated to the co-polarization direction at this pixel.
            // detector b is orthogonal to a, hence the minus sign.
            const float Qr =  R.c2chi[r] * Q[pix] + R.s2chi[r] * U[pix];
            const float Ur = -R.s2chi[r] * Q[pix] + R.c2chi[r] * U[pix];
            sumA += I[pix] * x[0] + Qr * x[1] + Ur * x[2];
            sumB += I[pix] * x[3] - Qr * x[4] - Ur * x[5];
        }
        a[R.firstSample + s] = float(sumA);
        b[R.firstSample + s] = float(sumB);
    }
}
