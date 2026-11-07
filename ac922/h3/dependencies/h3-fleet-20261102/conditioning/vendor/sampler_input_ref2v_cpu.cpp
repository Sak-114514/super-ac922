#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/rng_philox.hpp"
#include "runtime/denoiser.hpp"

namespace fs = std::filesystem;

static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static std::map<std::string, std::string> parse_args(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        const size_t split = arg.find('=');
        require(arg.rfind("--", 0) == 0 && split != std::string::npos,
                "arguments must use --key=value");
        require(args.emplace(arg.substr(2, split - 2), arg.substr(split + 1)).second,
                "duplicate argument: " + arg);
    }
    return args;
}

template <typename T>
static std::vector<T> read_raw(const fs::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require(bool(input), "cannot open input: " + path.string());
    const std::streamoff bytes = input.tellg();
    require(bytes >= 0 && bytes % static_cast<std::streamoff>(sizeof(T)) == 0,
            "invalid input byte count: " + path.string());
    std::vector<T> values(static_cast<size_t>(bytes) / sizeof(T));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes));
    require(bool(input), "input read failed: " + path.string());
    return values;
}

template <typename T>
static void write_raw(const fs::path& path, const T* data, size_t count) {
    std::ofstream output(path, std::ios::binary);
    require(bool(output), "cannot create output: " + path.string());
    output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    output.close();
    require(bool(output), "output write failed: " + path.string());
}

template <typename T>
static void write_tensor(const fs::path& dir,
                         const std::string& name,
                         const std::vector<int64_t>& shape,
                         const std::vector<T>& values,
                         const char* dtype) {
    write_raw(dir / (name + ".bin"), values.data(), values.size());
    std::ofstream meta(dir / (name + ".json"));
    require(bool(meta), "cannot create metadata: " + name);
    meta << "{\"dtype\":\"" << dtype << "\",\"bytes\":" << values.size() * sizeof(T) << ",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) meta << (i ? "," : "") << shape[i];
    meta << "]}\n";
    require(bool(meta), "metadata write failed: " + name);
}

static int run(int argc, char** argv) {
    const auto args = parse_args(argc, argv);
    auto arg = [&](const char* key) -> const std::string& { return args.at(key); };
    const int width = std::stoi(arg("width"));
    const int height = std::stoi(arg("height"));
    const int frames = std::stoi(arg("frames"));
    const int fps = std::stoi(arg("fps"));
    const int steps = std::stoi(arg("steps"));
    const int64_t seed = std::stoll(arg("seed"));
    const float flow_shift = std::stof(arg("flow-shift"));
    const float audio_shift = std::stof(arg("audio-shift"));
    const fs::path condition_path = arg("condition");
    const fs::path tags_path = arg("tags");
    const fs::path output_dir = arg("output-dir");
    const fs::path prompt_path = arg("prompt");
    const int vae_scale = args.count("vae-scale") ? std::stoi(arg("vae-scale")) : 16;
    const int video_channels = args.count("video-channels") ? std::stoi(arg("video-channels")) : 24;
    const int audio_channels = args.count("audio-channels") ? std::stoi(arg("audio-channels")) : 32;

    require(width > 0 && height > 0 && frames > 5 && fps > 0 && steps >= 2 && steps <= 32,
            "expected positive dimensions, aligned H3 frames, fps and NFE in [2,32]");
    require(width % vae_scale == 0 && height % vae_scale == 0,
            "width/height must divide the H3 VAE scale factor");
    require((flow_shift == 6.f || flow_shift == 12.f) && audio_shift == 3.f,
            "capture contract requires a supported Ref2V 6/3 or 12/3 shift profile");
    require(seed >= 0 && video_channels == 24 && audio_channels == 32,
            "unexpected seed or H3 latent channel count");
    require(!fs::exists(output_dir), "output directory already exists: " + output_dir.string());
    fs::create_directories(output_dir);

    constexpr int64_t context_width = 5120;
    auto context = read_raw<float>(condition_path);
    require(context.size() % context_width == 0, "context file is not a whole number of 5120-wide tokens");
    const int64_t text_tokens = static_cast<int64_t>(context.size() / context_width);
    require(text_tokens > 0, "precomputed context is empty");
    auto tags = read_raw<int32_t>(tags_path);
    require(tags.size() == static_cast<size_t>(text_tokens), "text tag count differs from context token count");
    require(std::all_of(context.begin(), context.end(), [](float value) { return std::isfinite(value); }),
            "context contains nonfinite values");
    require(std::all_of(tags.begin(), tags.end(), [](int32_t value) { return value >= 0 && value <= 2; }),
            "tag outside H3 tag range [0,2]");

    // Exact H3 layout formulas from encoder-v3: scale=16, 24 video channels,
    // latent_t=((frames-5)/17)*5+2, audio_length=round(frames*40/fps).
    const int latent_w = width / vae_scale;
    const int latent_h = height / vae_scale;
    const int latent_t = ((frames - 5) / 17) * 5 + 2;
    const int audio_length = std::max(1, static_cast<int>(std::lround(
        static_cast<double>(frames) * 40.0 / fps)));
    const int64_t spatial = static_cast<int64_t>(latent_w) * latent_h * latent_t;
    const int64_t video_values = spatial * video_channels;
    const int64_t audio_values = static_cast<int64_t>(audio_length) * 2 * audio_channels;
    const int extra_audio_channels = static_cast<int>((audio_values + spatial - 1) / spatial);
    const int64_t audio_channel_capacity = static_cast<int64_t>(extra_audio_channels) * spatial;
    const int64_t padded_values = spatial * (video_channels + extra_audio_channels);
    const std::vector<int64_t> packed_shape = {
        latent_w, latent_h, latent_t, video_channels + extra_audio_channels, 1};

    // Text-to-video has zero init latents and no VAE encode. Production packs
    // those zeros, then draws one full Philox tensor using CUDA_RNG default.
    std::vector<float> init_latent(static_cast<size_t>(padded_values), 0.f);
    auto rng = std::make_shared<PhiloxRNG>();
    rng->manual_seed(static_cast<uint64_t>(seed));
    auto noise = rng->randn(static_cast<uint32_t>(padded_values));
    require(noise.size() == static_cast<size_t>(padded_values), "Philox returned wrong element count");

    H3AVFlowDenoiser denoiser(flow_shift, audio_shift, video_channels);
    const int image_sequence_length = latent_w * latent_h * latent_t;
    const auto sigmas = denoiser.get_sigmas(static_cast<uint32_t>(steps),
                                            image_sequence_length,
                                            DISCRETE_SCHEDULER,
                                            VERSION_MINIMAX_H3,
                                            nullptr);
    require(sigmas.size() == static_cast<size_t>(steps + 1), "source DiscreteScheduler length mismatch");
    const float sigma0 = sigmas.front();
    require(sigma0 == 1.f, "H3 discrete schedule no longer starts at sigma=1");
    auto processed_init = denoiser.process_latent_in(sd::Tensor<float>(packed_shape, init_latent));
    const auto sampling_init = processed_init.empty()
                                   ? sd::Tensor<float>(packed_shape, init_latent)
                                   : processed_init;
    auto sampler_state = denoiser.noise_scaling(sigma0,
                                                sd::Tensor<float>(packed_shape, noise),
                                                sampling_init);
    bool captured = false;
    int capture_step = 0;
    float capture_sigma = 0.f;
    float timestep = 0.f;
    float c_in = 0.f;
    std::vector<float> captured_x_t;
    std::vector<float> model_input;
    denoise_cb_t stop_at_first_model_call = [&](const sd::Tensor<float>& x, float sigma, int step) {
        require(!captured, "sample_euler called the capture callback more than once");
        captured = true;
        capture_step = step;
        capture_sigma = sigma;
        timestep = denoiser.sigma_to_t(sigma);  // prepare_sample_timesteps, shifted_timestep=0.
        captured_x_t.assign(x.data(), x.data() + x.numel());
        model_input.resize(captured_x_t.size());
        c_in = denoiser.get_scalings(sigma)[2];
        for (size_t i = 0; i < captured_x_t.size(); ++i) model_input[i] = captured_x_t[i] * c_in;
        return sd::guidance::GuiderOutput{};  // Empty prediction stops the real sampler before model compute.
    };
    auto stopped = sample_euler(stop_at_first_model_call, std::move(sampler_state), sigmas);
    require(captured && capture_step == 1, "sample_euler did not reach its first model-input callback");
    require(stopped.empty(), "sample_euler did not stop on the expected empty prediction");

    // Match the first sample_euler callback (step 1) and then stop before any model call.
    write_tensor(output_dir, "packed_input", packed_shape, captured_x_t, "float32");
    write_tensor(output_dir, "model_input", packed_shape, model_input, "float32");
    write_tensor(output_dir, "timestep", std::vector<int64_t>{1}, std::vector<float>{timestep}, "float32");
    write_tensor(output_dir, "context", {context_width, text_tokens}, context, "float32");
    write_tensor(output_dir, "text_tags", {text_tokens}, tags, "int32");
    fs::copy_file(prompt_path, output_dir / "effective-prompt.txt");
    if (args.count("token-ids")) fs::copy_file(arg("token-ids"), output_dir / "encoder_token_ids.i32");
    if (args.count("qwen-positions")) fs::copy_file(arg("qwen-positions"), output_dir / "encoder_qwen_positions.i32");

    std::ofstream conf(output_dir / "replay.conf");
    conf << "schema h3-first-denoiser-v1\n"
         << "has_tags 1\nhas_keyframes 0\nvideo_count 0\naudio_count 0\nreference_count 0\n"
         << "audio_length " << audio_length << "\nvideo_shift " << flow_shift << "\naudio_shift " << audio_shift << "\n"
         << "capture_width " << width << "\ncapture_height " << height << "\ncapture_frames " << frames
         << "\ncapture_fps " << fps << "\ncapture_seed " << seed << "\ncapture_steps " << steps << "\n";
    conf.close();
    require(bool(conf), "replay.conf write failed");

    std::ofstream manifest(output_dir / "sampler-manifest.json");
    manifest << std::setprecision(9)
             << "{\n"
             << "  \"schema\": \"H3_FIRST_STEP_INPUT_CAPTURE_CPU_V3\",\n"
             << "  \"execution\": \"encoder-v3 H3AVFlowDenoiser::noise_scaling + source DiscreteScheduler + PhiloxRNG + source sample_euler first callback; callback returns empty before model compute\",\n"
             << "  \"seed\": " << seed << ", \"rng\": \"encoder-v3 PhiloxRNG/CUDA_RNG\",\n"
             << "  \"sample_method\": \"EULER_SAMPLE_METHOD\", \"scheduler\": \"DISCRETE_SCHEDULER\", \"steps\": " << steps << ",\n"
             << "  \"width\": " << width << ", \"height\": " << height << ", \"frames\": " << frames << ", \"fps\": " << fps << ",\n"
             << "  \"flow_shift\": " << flow_shift << ", \"audio_shift\": " << audio_shift << ",\n"
             << "  \"vae_scale_factor\": " << vae_scale << ", \"latent_w\": " << latent_w
             << ", \"latent_h\": " << latent_h << ", \"latent_t\": " << latent_t << ",\n"
             << "  \"video_channels\": " << video_channels << ", \"audio_length\": " << audio_length
             << ", \"audio_channels\": " << audio_channels << ",\n"
             << "  \"packed_shape\": [" << packed_shape[0] << "," << packed_shape[1] << "," << packed_shape[2]
             << "," << packed_shape[3] << "," << packed_shape[4] << "],\n"
             << "  \"packed_values\": " << padded_values << ", \"video_values\": " << video_values
             << ", \"audio_values\": " << audio_values << ", \"audio_padding_values\": "
             << audio_channel_capacity - audio_values << ",\n"
             << "  \"sigma_schedule\": [";
    for (size_t i = 0; i < sigmas.size(); ++i) manifest << (i ? "," : "") << sigmas[i];
    manifest << "],\n"
             << "  \"captured_sample_euler_step\": " << capture_step << ", \"sigma0\": " << sigma0
             << ", \"timestep\": " << timestep << ", \"c_in\": " << c_in << ",\n"
             << "  \"condition_source\": " << std::quoted(condition_path.string()) << ",\n"
             << "  \"tags_source\": " << std::quoted(tags_path.string()) << ",\n"
             << "  \"model_forward\": false, \"vae_forward\": false\n}\n";
    manifest.close();
    require(bool(manifest), "sampler manifest write failed");

    std::cout << "H3_CPU_SAMPLE_INPUT status=PASS output=" << output_dir
              << " shape=" << packed_shape[0] << "," << packed_shape[1] << "," << packed_shape[2]
              << "," << packed_shape[3] << "," << packed_shape[4]
              << " seed=" << seed << " step=" << capture_step << " sigma=" << capture_sigma
              << " sigma0=" << sigma0 << " timestep=" << timestep
              << " bytes=" << captured_x_t.size() * sizeof(float) << std::endl;
    if (args.count("compare-packed")) {
        auto reference = read_raw<float>(arg("compare-packed"));
        if (reference.size() != captured_x_t.size() ||
            std::memcmp(reference.data(), captured_x_t.data(), reference.size() * sizeof(float)) != 0) {
            std::cerr << "H3_CPU_SAMPLE_INPUT compare=DIFFERENT reference=" << arg("compare-packed") << std::endl;
            return 3;
        }
        std::cout << "H3_CPU_SAMPLE_INPUT compare=BITWISE_IDENTICAL reference=" << arg("compare-packed") << std::endl;
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "H3_CPU_SAMPLE_INPUT failure: " << error.what() << std::endl;
        return 2;
    }
}
