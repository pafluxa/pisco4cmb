#include "kernels.hpp"

namespace
{

const int THREADS = 256;        // per block
const int ROWS_PER_BLOCK = 1024;

__global__ void build_rows(BuildRow build)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if(row < build.recipe.rows) { build(row); }
}

/* Each block adds a piece of a sample, of at most ROWS_PER_BLOCK rows */
template <typename Row>
__global__ void sum_rows(
    Row row, const int* sampleBegin, int pieces, double* a, double* b)
{
    __shared__ double sumA[THREADS];
    __shared__ double sumB[THREADS];

    const int sample = blockIdx.x / pieces;
    const int first = sampleBegin[sample] + (blockIdx.x % pieces) * ROWS_PER_BLOCK;
    const int last = min(first + ROWS_PER_BLOCK, sampleBegin[sample + 1]);
    if(first >= last) { return; }

    // rows are computed in single precision, but added in double
    const int t = threadIdx.x;
    double threadA = 0.0;
    double threadB = 0.0;
    for(int r = first + t; r < last; r += THREADS)
    {
        float rowA, rowB;
        row(r, rowA, rowB);
        threadA += rowA;
        threadB += rowB;
    }
    sumA[t] = threadA;
    sumB[t] = threadB;
    for(int n = THREADS / 2; n > 0; n /= 2)
    {
        __syncthreads();
        if(t < n)
        {
            sumA[t] += sumA[t + n];
            sumB[t] += sumB[t + n];
        }
    }
    if(t == 0)
    {
        atomicAdd(a + sample, sumA[0]);
        atomicAdd(b + sample, sumB[0]);
    }
}

template <typename Row>
void launch(const Row& row, const Recipe& recipe, double* a, double* b, cudaStream_t stream)
{
    const int pieces = (recipe.maxRowsPerSample + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    if(pieces == 0) { return; }
    sum_rows<<<recipe.samples * pieces, THREADS, 0, stream>>>(
        row, recipe.sampleBegin, pieces, a, b);
}

} // namespace

void launch_build(const BuildRow& build, cudaStream_t stream)
{
    if(build.recipe.rows == 0) { return; }
    build_rows<<<(build.recipe.rows + THREADS - 1) / THREADS, THREADS, 0, stream>>>(build);
}

void launch_sum(const MultiplyRow& row, const Recipe& recipe, double* a, double* b,
    cudaStream_t stream)
{
    launch(row, recipe, a, b, stream);
}

void launch_sum(const DotRow& row, const Recipe& recipe, double* a, double* b,
    cudaStream_t stream)
{
    launch(row, recipe, a, b, stream);
}
