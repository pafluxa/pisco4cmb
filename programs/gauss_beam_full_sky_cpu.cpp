/*
 * CPU-only version of gauss_beam_simple_full_sky: convolves a sky with
 * elliptical Gaussian beams without cross-pol, and makes a map with the
 * data of detector a. Takes the same JSON configuration file, plus
 *
 *   "rho_max_deg" (optional): beam extension, in degrees. Default: 0.2 rad.
 *   "engine" (optional): "matrix_free" (default) or "streaming". The latter
 *       streams matrix R from builder to multiplier threads, and also takes
 *       "builders", "multipliers", "batch_samples" and "batches" (see
 *       StreamingEngine::Options).
 *   "r_method" (optional, streaming only): how to build R. "reference"
 *       (default), "fast" or "fast_single".
 *
 * If compiled with PISCO_CUDA, "engine" can also be "cuda", which builds R on
 * the GPU. It takes "gpu", "slots", "recipe_threads", "max_rows" and
 * "cusparse" (see CudaEngine::Options).
 */
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Sky/sky.hpp>
#include <Polbeam/polbeam.hpp>
#include <Scanning/scanning.hpp>
#include <Mapper/mapper.hpp>
#include <Convolution/convolution_engine_cpu.hpp>
#include <Convolution/streaming_engine.hpp>
#ifdef PISCO_CUDA
#include <CudaConvolution/cuda_engine.hpp>
#endif

#include "json.hpp"
using json = nlohmann::json;

static const double DEG2RAD = M_PI / 180.0;

static double seconds_since(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

static void run_matrix_free(
    const Sky& sky, const PolBeam& beam, Scanning& scan, float* a, float* b)
{
    ConvolutionEngineCPU engine(sky, beam);
    // convolve in chunks, only to be able to report progress
    const long chunk = 65536;
    auto start = std::chrono::steady_clock::now();
    for(long s = 0; s < scan.size(); s += chunk)
    {
        const long n = std::min(chunk, scan.size() - s);
        engine.convolve(n,
            scan.get_ra_ptr() + s, scan.get_dec_ptr() + s, scan.get_pa_ptr() + s,
            a + s, b + s);
        const double rate = (s + n) / seconds_since(start);
        std::cerr << s + n << " / " << scan.size() << " samples, "
                  << rate << " samples/sec, "
                  << (scan.size() - s - n) / rate << " seconds left" << std::endl;
    }
}

static void run_streaming(
    const json& config,
    const Sky& sky, const PolBeam& beam, Scanning& scan, float* a, float* b)
{
    StreamingEngine::Options options;
    options.builders = config.value("builders", options.builders);
    options.multipliers = config.value("multipliers", options.multipliers);
    options.batchSamples = config.value("batch_samples", options.batchSamples);
    options.batches = config.value("batches", options.batches);

    const std::string name = config.value("r_method", std::string("reference"));
    RotationBuilder::Method method;
    if(name == "reference") { method = RotationBuilder::REFERENCE; }
    else if(name == "fast") { method = RotationBuilder::FAST_DOUBLE; }
    else if(name == "fast_single") { method = RotationBuilder::FAST_SINGLE; }
    else { throw std::runtime_error("Unknown r_method: " + name); }

    const RotationBuilder builder(
        sky.get_nside(), beam.get_nside(), beam.get_rho_max(), method);
    const BeamSkyMultiplier multiplier(sky, beam);
    const StreamingEngine::Stats t = StreamingEngine(builder, multiplier).convolve(
        scan.size(), scan.get_ra_ptr(), scan.get_dec_ptr(), scan.get_pa_ptr(),
        a, b, options);

    std::cerr << scan.size() << " samples in " << t.wall << " s, "
              << scan.size() / t.wall << " samples/sec" << std::endl
              << "builders:    " << t.builders << ", busy "
              << 100 * t.building / (t.wall * t.builders) << "%, "
              << scan.size() / t.building << " samples/sec each" << std::endl
              << "multipliers: " << t.multipliers << ", busy "
              << 100 * t.multiplying / (t.wall * t.multipliers) << "%, "
              << scan.size() / t.multiplying << " samples/sec each" << std::endl
              << "stream of R: " << t.bytes / 1e9 << " GB, "
              << t.bytes / scan.size() / 1e3 << " kB per sample, "
              << t.bytes / t.wall / 1e9 << " GB/s, in batches of "
              << t.batchSamples << " samples" << std::endl;
}

#ifdef PISCO_CUDA
static void run_cuda(
    const json& config,
    const Sky& sky, const PolBeam& beam, Scanning& scan, float* a, float* b)
{
    CudaEngine::Options options;
    options.gpu = config.value("gpu", options.gpu);
    options.slots = config.value("slots", options.slots);
    options.recipeThreads = config.value("recipe_threads", options.recipeThreads);
    options.maxRows = config.value("max_rows", options.maxRows);
    options.cusparse = config.value("cusparse", options.cusparse);

    CudaEngine engine(sky, beam, options);
    const CudaEngine::Stats t = engine.convolve(
        scan.size(), scan.get_ra_ptr(), scan.get_dec_ptr(), scan.get_pa_ptr(), a, b);
    std::cerr << scan.size() << " samples in " << t.wall << " s, "
              << scan.size() / t.wall << " samples/sec, in batches of "
              << t.batchSamples << std::endl
              << "seconds of each stage (they overlap): recipe " << t.recipes
              << ", copy " << t.copy << ", build R " << t.build
              << ", multiply " << t.multiply << std::endl
              << "sent to the GPU: " << t.bytes / 1e9 << " GB, instead of "
              << 44 * t.rows / 1e9 << " GB of R" << std::endl;
}
#endif

static void run(const char* configPath)
{
    std::ifstream configFile(configPath);
    if(!configFile) {
        throw std::runtime_error(std::string("Could not open ") + configPath);
    }
    const json config = json::parse(configFile);

    const int nsideSky = config.at("nside_sky");
    const int nsideBeam = config.at("nside_beam");
    const int nsideMap = config.at("nside_output_map");
    const std::string outputPath = config.at("output_map_path");
    const double rhoMax = config.value("rho_max_deg", 0.2 / DEG2RAD) * DEG2RAD;

    const std::string engine = config.value("engine", std::string("matrix_free"));
    bool known = engine == "matrix_free" || engine == "streaming";
#ifdef PISCO_CUDA
    known = known || engine == "cuda";
#endif
    if(!known) {
        throw std::runtime_error("Unknown engine: " + engine);
    }

    // open the output now: better to fail here than after the convolution
    std::ofstream output(outputPath);
    if(!output) {
        throw std::runtime_error("Could not write to " + outputPath);
    }

    Sky sky(nsideSky);
    sky.allocate_buffers();
    sky.load_sky_data_from_txt(config.at("input_sky_path").get<std::string>());

    PolBeam beam(nsideBeam, rhoMax);
    beam.allocate_buffers();
    beam.make_unpol_gaussian_elliptical_beam(
        'a', config.at("fwhm_x_a"), config.at("fwhm_y_a"), config.at("phi_0_a"));
    beam.make_unpol_gaussian_elliptical_beam(
        'b', config.at("fwhm_x_b"), config.at("fwhm_y_b"), config.at("phi_0_b"));
    beam.normalize(nsideSky);

    Scanning scan;
    scan.make_simple_full_sky_scan(
        nsideSky, config.at("npoints_pa"),
        config.at("pa0").get<double>() * DEG2RAD,
        config.at("dpa").get<double>() * DEG2RAD);

    std::vector<float> a(scan.size()), b(scan.size());
    if(engine == "streaming") {
        run_streaming(config, sky, beam, scan, a.data(), b.data());
    }
#ifdef PISCO_CUDA
    else if(engine == "cuda") {
        run_cuda(config, sky, beam, scan, a.data(), b.data());
    }
#endif
    else {
        run_matrix_free(sky, beam, scan, a.data(), b.data());
    }

    Mapper mapper(nsideMap);
    mapper.accumulate_data(scan.size(),
        scan.get_ra_ptr(), scan.get_dec_ptr(), scan.get_pa_ptr(), 0.0, a.data());
    mapper.solve_map();

    // samples are in units of the sky, and so is the map, whatever its NSIDE
    for(int p = 0; p < mapper.size(); p++)
    {
        output << mapper.get_stokes_I()[p] << " " << mapper.get_stokes_Q()[p] << " "
               << mapper.get_stokes_U()[p] << " " << mapper.get_hitmap()[p] << "\n";
    }
    output.close();
    if(!output) {
        throw std::runtime_error("Error while writing " + outputPath);
    }
    scan.free_buffers();
    std::cerr << "Map written to " << outputPath << std::endl;
}

int main(int argc, char* argv[])
{
    if(argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <JSON configuration file>" << std::endl;
        return 1;
    }
    try {
        run(argv[1]);
    }
    catch(const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
