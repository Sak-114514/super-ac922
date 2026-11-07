// H3 dual-channel encoder SERVER v3 (resident fork of h3_vision_dual_probe_v3, 2026-11-02).
// Setup (backend/model/loader/encoder registration) runs ONCE; the per-prompt
// dump-tap path is the probe's verbatim compute block served over a unix sock,
// one JSON line per connection:
//   {"v":1,"op":"ping"}                     -> {"op":"ping_result","ok":true,...}
//   {"v":1,"op":"stats"}                    -> {"op":"stats_result",...}
//   {"v":1,"op":"encode","prompt_file":..,"out_prefix":..,"images":[0..4 paths]}
//                                           -> {"op":"encode_result","ok":true,"tokens":N,...}
//   {"v":1,"op":"shutdown"}                 -> drain (finish in-flight), teardown, exit 0
// Ordered prompt/image/sidecar input hashes key determinism checks so A-B-A
// requests compare only identical content. Each request owns its image state.
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <poll.h>
#include <spawn.h>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <utility>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <csignal>
#include <sys/time.h>

#include "conditioning/conditioner.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef H3_CLIPPROJ_PROBE_CUDA
#include "ggml-cuda.h"
#endif
#include "model_manager.h"
#include "request_json.hpp"

extern char** environ;

using h3_encoder::Json;

static volatile sig_atomic_t g_shutdown = 0;
static void on_signal(int) { g_shutdown = 1; }

static void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static std::string read_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(static_cast<bool>(file), "cannot open prompt file: " + path);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

struct RawImage {
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<float> data;
};

static void read_image_meta(const std::string& json_path, int& width, int& height, int& channels) {
    std::ifstream file(json_path, std::ios::binary);
    require(static_cast<bool>(file), "cannot open image sidecar: " + json_path);
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const Json metadata = Json::parse(content);
    require(metadata.is_object(), "image sidecar must be a JSON object: " + json_path);
    auto grab = [&](const char* key) {
        require(metadata.contains(key) && metadata[key].is_number_integer(),
                "sidecar missing integer " + std::string(key));
        const int64_t value = metadata[key].get<int64_t>();
        require(value > 0 && value <= std::numeric_limits<int>::max(),
                "sidecar value invalid for " + std::string(key));
        return static_cast<int>(value);
    };
    width = grab("width");
    height = grab("height");
    channels = grab("channels");
    require(channels == 3, "expected 3-channel reference image");
}

static RawImage load_raw_image(const std::string& f32_path) {
    require(f32_path.size() >= 4 && f32_path.compare(f32_path.size() - 4, 4, ".f32") == 0,
            "reference image path must end in .f32");
    std::string json_path = f32_path.substr(0, f32_path.size() - 4) + ".json";
    RawImage image;
    read_image_meta(json_path, image.width, image.height, image.channels);
    const uint64_t width64 = static_cast<uint64_t>(image.width);
    const uint64_t height64 = static_cast<uint64_t>(image.height);
    const uint64_t channels64 = static_cast<uint64_t>(image.channels);
    require(width64 <= std::numeric_limits<uint64_t>::max() / height64,
            "reference image dimensions overflow");
    const uint64_t area64 = width64 * height64;
    require(area64 <= std::numeric_limits<uint64_t>::max() / channels64,
            "reference image dimensions overflow");
    const uint64_t count64 = area64 * channels64;
    require(count64 <= std::numeric_limits<size_t>::max() / sizeof(float),
            "reference image tensor is too large");
    const size_t count = static_cast<size_t>(count64);
    std::ifstream file(f32_path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(file), "cannot open image tensor: " + f32_path);
    const std::streampos end = file.tellg();
    require(end >= 0 && static_cast<uint64_t>(end) == count64 * sizeof(float),
            "reference image tensor has unexpected byte length: " + f32_path);
    file.seekg(0, std::ios::beg);
    image.data.resize(count);
    file.read(reinterpret_cast<char*>(image.data.data()),
              static_cast<std::streamsize>(count * sizeof(float)));
    require(static_cast<bool>(file), "short read on image tensor: " + f32_path);
    return image;
}

struct OwnedPath {
    std::string path;
    dev_t device = 0;
    ino_t inode = 0;
};

static void unlink_if_owned(const OwnedPath& owned) {
    struct stat current{};
    if (::lstat(owned.path.c_str(), &current) == 0 && current.st_dev == owned.device &&
        current.st_ino == owned.inode) {
        ::unlink(owned.path.c_str());
    }
}

class ExclusiveOutputs {
public:
    ~ExclusiveOutputs() {
        if (!committed_) {
            for (auto it = created_.rbegin(); it != created_.rend(); ++it) unlink_if_owned(*it);
        }
    }

    void write(const std::string& path, const void* data, size_t bytes) {
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        require(fd >= 0, "output already exists or cannot be created: " + path);
        struct stat owned_stat{};
        if (::fstat(fd, &owned_stat) != 0) {
            const int saved_errno = errno;
            ::close(fd);
            throw std::runtime_error("cannot stat new output " + path + ": " + std::strerror(saved_errno));
        }
        created_.push_back({path, owned_stat.st_dev, owned_stat.st_ino});
        const char* cursor = static_cast<const char*>(data);
        size_t remaining = bytes;
        while (remaining > 0) {
            const ssize_t wrote = ::write(fd, cursor, remaining);
            if (wrote < 0 && errno == EINTR) continue;
            if (wrote <= 0) {
                const int saved_errno = errno;
                ::close(fd);
                throw std::runtime_error("cannot write output " + path + ": " + std::strerror(saved_errno));
            }
            cursor += wrote;
            remaining -= static_cast<size_t>(wrote);
        }
        if (::close(fd) != 0) {
            throw std::runtime_error("cannot finish output " + path + ": " + std::strerror(errno));
        }
    }

    void commit() { committed_ = true; }

private:
    std::vector<OwnedPath> created_;
    bool committed_ = false;
};

template <typename T>
static void write_tensor(ExclusiveOutputs& outputs, const std::string& path, const sd::Tensor<T>& tensor) {
    outputs.write(path, tensor.data(), static_cast<size_t>(tensor.numel()) * sizeof(T));
}

template <typename T>
static void write_vector(ExclusiveOutputs& outputs, const std::string& path, const std::vector<T>& values) {
    outputs.write(path, values.data(), values.size() * sizeof(T));
}

// ---- verbatim from encoder-v3 conditioner.hpp (resize_image_dims, AREA paths kept whole) ----
static void resize_image_dims_copy(int height, int width, int& h_bar, int& w_bar, int factor,
                                   int min_size, int max_size, RefImageResizeMode mode) {
    if (min_size > 0 && min_size == max_size) {
        if (mode == RefImageResizeMode::AREA) {
            double beta = std::sqrt(static_cast<double>(min_size) / (static_cast<double>(height) * width));
            h_bar       = std::max(static_cast<int>(factor),
                                   static_cast<int>(std::round(height * beta / factor)) * static_cast<int>(factor));
            w_bar       = std::max(static_cast<int>(factor),
                                   static_cast<int>(std::round(width * beta / factor)) * static_cast<int>(factor));
        } else if (mode == RefImageResizeMode::LONGEST_SIDE) {
            int current_max_side = std::max(height, width);
            double beta          = static_cast<double>(min_size) / current_max_side;
            h_bar                = std::max(static_cast<int>(factor),
                                            static_cast<int>(std::round(height * beta / factor)) * static_cast<int>(factor));
            w_bar                = std::max(static_cast<int>(factor),
                                            static_cast<int>(std::round(width * beta / factor)) * static_cast<int>(factor));
        }
        return;
    }

    if (mode == RefImageResizeMode::AREA) {
        double current_area = static_cast<double>(h_bar) * w_bar;
        if (max_size > 0 && current_area > max_size) {
            double beta = std::sqrt((static_cast<double>(height) * width) / static_cast<double>(max_size));
            h_bar       = std::max(static_cast<int>(factor),
                                   static_cast<int>(std::floor(height / beta / factor)) * static_cast<int>(factor));
            w_bar       = std::max(static_cast<int>(factor),
                                   static_cast<int>(std::floor(width / beta / factor)) * static_cast<int>(factor));
        } else if (min_size > 0 && current_area < min_size) {
            double beta = static_cast<double>(min_size) / (static_cast<double>(height) * width);
            h_bar       = static_cast<int>(std::ceil(height * beta / factor)) * static_cast<int>(factor);
            w_bar       = static_cast<int>(std::ceil(width * beta / factor)) * static_cast<int>(factor);
        }
    } else if (mode == RefImageResizeMode::LONGEST_SIDE) {
        int current_max_side = std::max(height, width);
        if (max_size > 0 && current_max_side > max_size) {
            double beta = static_cast<double>(max_size) / current_max_side;
            h_bar       = std::max(static_cast<int>(factor),
                                   static_cast<int>(std::floor(height * beta / factor)) * static_cast<int>(factor));
            w_bar       = std::max(static_cast<int>(factor),
                                   static_cast<int>(std::floor(width * beta / factor)) * static_cast<int>(factor));
        } else if (min_size > 0 && current_max_side < min_size) {
            double beta = static_cast<double>(min_size) / current_max_side;
            h_bar       = static_cast<int>(std::ceil(height * beta / factor)) * static_cast<int>(factor);
            w_bar       = static_cast<int>(std::ceil(width * beta / factor)) * static_cast<int>(factor);
        }
    }
}

static std::string file_sha256(const std::string& path) {
    int pipe_fds[2];
    if (::pipe(pipe_fds) != 0) throw std::runtime_error("sha256 pipe failed: " + std::string(std::strerror(errno)));
    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        throw std::runtime_error("sha256 spawn actions initialization failed");
    }
    ::posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
    ::posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
    ::posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);
    char* argv[] = {const_cast<char*>("sha256sum"), const_cast<char*>("--"),
                    const_cast<char*>(path.c_str()), nullptr};
    pid_t child = -1;
    const int spawn_rc = ::posix_spawnp(&child, argv[0], &actions, nullptr, argv, environ);
    ::posix_spawn_file_actions_destroy(&actions);
    ::close(pipe_fds[1]);
    if (spawn_rc != 0) {
        ::close(pipe_fds[0]);
        throw std::runtime_error("cannot run sha256sum: " + std::string(std::strerror(spawn_rc)));
    }
    char digest[64]{};
    size_t used = 0;
    char discard[512];
    while (true) {
        char* destination = used < sizeof(digest) ? digest + used : discard;
        const size_t capacity = used < sizeof(digest) ? sizeof(digest) - used : sizeof(discard);
        const ssize_t got = ::read(pipe_fds[0], destination, capacity);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        if (used < sizeof(digest)) used += std::min(static_cast<size_t>(got), sizeof(digest) - used);
    }
    ::close(pipe_fds[0]);
    int status = 0;
    pid_t waited;
    do { waited = ::waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    require(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0 && used == sizeof(digest),
            "sha256sum failed for input: " + path);
    for (char digit : digest) {
        require(std::isxdigit(static_cast<unsigned char>(digit)), "sha256sum returned malformed digest");
    }
    return std::string(digest, sizeof(digest));
}

static bool same_file_sha(const std::string& path, const std::string& expected) {
    return file_sha256(path) == expected;
}

static void require_outputs_absent(const std::string& prefix) {
    for (const char* suffix : {"-tap.f32", "-tags.i32", "-token-ids.i32", "-qwen-positions.i32"}) {
        const std::string path = prefix + suffix;
        struct stat st{};
        if (::lstat(path.c_str(), &st) == 0) throw std::runtime_error("output already exists: " + path);
        require(errno == ENOENT, "cannot inspect output path: " + path);
    }
}

struct RunnerEndGuard {
    LLMEmbedder* encoder;
    ~RunnerEndGuard() {
        if (encoder != nullptr) {
            try { encoder->runner_end(); } catch (...) {}
        }
    }
};

static std::string sidecar_path(const std::string& image_path) {
    require(image_path.size() >= 4 && image_path.compare(image_path.size() - 4, 4, ".f32") == 0,
            "image path must end in .f32");
    return image_path.substr(0, image_path.size() - 4) + ".json";
}

static void send_reply(int conn, const Json& reply) {
    const std::string payload = reply.dump() + "\n";
    size_t sent = 0;
    while (sent < payload.size()) {
        const ssize_t n = ::send(conn, payload.data() + sent, payload.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

static std::string recv_line(int conn) {
    std::string body;
    char buf[4096];
    constexpr size_t max_request_bytes = 1 << 20;
    while (body.size() < max_request_bytes && body.find('\n') == std::string::npos) {
        const ssize_t n = ::recv(conn, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    const size_t newline = body.find('\n');
    require(newline != std::string::npos && newline < max_request_bytes,
            "request is incomplete or exceeds 1 MiB");
    return body.substr(0, newline);
}

static void unlink_owned_socket(const std::string& path, const OwnedPath& owned, bool has_identity) {
    if (!has_identity) return;
    struct stat current{};
    if (::lstat(path.c_str(), &current) == 0 && S_ISSOCK(current.st_mode) &&
        current.st_dev == owned.device && current.st_ino == owned.inode) {
        ::unlink(path.c_str());
    }
}

// -------------------------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string llm_path;
    std::string vision_path;
    std::string sock_path;
    std::string backend_name = "cuda0";
    std::string residency_name = "disk";
    int threads = 4;
    int max_vram_gib = 12;
    int tap_layer = 24;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (i + 1 >= argc) {
            std::cerr << "missing value for " << argument << std::endl;
            return 2;
        }
        const std::string value = argv[++i];
        if (argument == "--llm") llm_path = value;
        else if (argument == "--vision") vision_path = value;
        else if (argument == "--sock") sock_path = value;
        else if (argument == "--backend") backend_name = value;
        else if (argument == "--residency") residency_name = value;
        else if (argument == "--threads") threads = std::stoi(value);
        else if (argument == "--max-vram-gib") max_vram_gib = std::stoi(value);
        else if (argument == "--tap-layer") tap_layer = std::stoi(value);
        else { std::cerr << "unknown option " << argument << std::endl; return 2; }
    }
    require(!llm_path.empty() && !sock_path.empty(), "require --llm and --sock");
    require(residency_name == "disk" || residency_name == "resident",
            "residency must be disk or resident");

    ggml_backend_t backend = nullptr;
    std::shared_ptr<ModelManager> manager;
    std::shared_ptr<LLMEmbedder> encoder;
    size_t vision_tensor_count = 0;
    const int64_t started_us = ggml_time_us();
    long jobs_done = 0, jobs_failed = 0;
    std::string busy_task;
    size_t request_image_count = 0;
    size_t parameter_tensor_count = 0;
    bool weights_loaded = false;
    std::map<std::string, std::string> determinism;  // request fingerprint -> joined output shas
    int listen_fd = -1;
    OwnedPath socket_identity{};
    bool has_socket_identity = false;

    try {
        if (backend_name == "cuda0") {
#ifdef H3_CLIPPROJ_PROBE_CUDA
            backend = ggml_backend_cuda_init(0);
#else
            throw std::runtime_error("server was not compiled with CUDA");
#endif
        } else if (backend_name == "cpu") {
            backend = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(backend, threads);
        } else {
            throw std::runtime_error("backend must be cpu or cuda0");
        }
        require(backend != nullptr, "backend initialization failed");

        manager = std::make_shared<ModelManager>();
        manager->set_n_threads(threads);
        manager->set_enable_mmap(true);
        manager->set_writable_mmap(false);
        manager->set_prefetch_disabled(true);
        manager->set_segmented_compute_disabled(false);
        ModelLoader& loader = manager->loader();
        require(loader.init_from_file_and_convert_name(llm_path,
                                                       "text_encoders.llm.",
                                                       VERSION_MINIMAX_H3),
                "text encoder metadata load failed");
        if (!vision_path.empty()) {
            require(loader.init_from_file_and_convert_name(vision_path,
                                                           "text_encoders.llm.visual.",
                                                           VERSION_MINIMAX_H3),
                    "vision tower metadata load failed");
        }

        loader.process_model_files(true, false);

        encoder = std::make_shared<LLMEmbedder>(backend,
                                                loader.get_tensor_storage_map(),
                                                VERSION_MINIMAX_H3,
                                                "",
                                                true,  // enable_vision
                                                manager);
        require(encoder->llm->config.num_layers > tap_layer, "tap layer beyond encoder depth");
        encoder->set_flash_attention_enabled(true);
        encoder->set_max_graph_vram_bytes(static_cast<size_t>(max_vram_gib) * 1024ULL * 1024ULL * 1024ULL);
        std::map<std::string, ggml_tensor*> params;
        std::map<ggml_tensor*, enum ggml_op> ops;
        encoder->get_param_tensors(params);
        encoder->get_param_tensor_ops(ops);
        parameter_tensor_count = params.size();
        for (const auto& item : params) {
            if (item.first.find(".visual.") != std::string::npos) {
                vision_tensor_count++;
            }
        }
        require(vision_tensor_count > 0, "vision tower did not register any tensors");
        auto residency = residency_name == "disk" ? ModelManager::ResidencyMode::Disk
                                                  : ModelManager::ResidencyMode::ParamBackend;
        require(manager->register_param_tensors("H3 vision dual probe server", std::move(params), residency,
                                                backend, backend, nullptr, false, false, &ops),
                "encoder parameter registration failed");
        require(manager->validate_registered_tensors(), "encoder tensor validation failed");
        if (residency_name == "resident") {
            require(manager->load_all_params_eagerly(), "encoder parameter eager load failed");
            ggml_backend_synchronize(backend);
            weights_loaded = true;
        }

        listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        require(listen_fd >= 0, "socket() failed");
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        require(sock_path.size() < sizeof(addr.sun_path) - 1, "sock path too long");
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        require(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
                "bind failed on " + sock_path);
        struct stat bound_socket{};
        require(::lstat(sock_path.c_str(), &bound_socket) == 0 && S_ISSOCK(bound_socket.st_mode),
                "cannot identify bound socket path");
        socket_identity = {sock_path, bound_socket.st_dev, bound_socket.st_ino};
        has_socket_identity = true;
        require(::listen(listen_fd, 4) == 0, "listen failed");
        std::signal(SIGTERM, on_signal);
        std::signal(SIGINT, on_signal);

        std::cout << "H3_ENCODER_SERVER_READY "
                  << Json{{"backend", backend_name}, {"sock", sock_path},
                          {"model_paths", Json{{"llm", llm_path}, {"vision", vision_path}}},
                          {"residency", residency_name}, {"parameter_tensor_count", parameter_tensor_count},
                          {"vision_tensor_count", vision_tensor_count}, {"weights_loaded", weights_loaded},
                          {"tap_layer", tap_layer}, {"load_ms", (ggml_time_us() - started_us) / 1000.0}}.dump()
                  << std::endl;

        while (!g_shutdown) {
            pollfd listener{listen_fd, POLLIN, 0};
            const int poll_rc = ::poll(&listener, 1, 1000);
            if (poll_rc == 0 || (poll_rc < 0 && errno == EINTR)) continue;
            if (poll_rc < 0) throw std::runtime_error("listener poll failed");
            const int conn = ::accept(listen_fd, nullptr, nullptr);
            if (conn < 0) {
                if (g_shutdown) break;
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                continue;
            }
            struct timeval receive_timeout{60, 0};
            ::setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &receive_timeout, sizeof(receive_timeout));
            Json reply;
            bool encode_job = false;
            const int64_t job_start = ggml_time_us();
            try {
                const Json request = h3_encoder::parse_request(recv_line(conn));
                const std::string op = request["op"].get<std::string>();
                auto with_status = [&](Json status) {
                    status["stage"] = "ready";
                    status["tap_layer"] = tap_layer;
                    status["jobs_done"] = jobs_done;
                    status["jobs_failed"] = jobs_failed;
                    status["request_image_count"] = request_image_count;
                    status["weights_loaded"] = weights_loaded;
                    status["loaded_params"] = weights_loaded ? parameter_tensor_count : 0;
                    status["parameter_tensor_count"] = parameter_tensor_count;
                    status["residency"] = residency_name;
                    status["model_paths"] = Json{{"llm", llm_path}, {"vision", vision_path}};
                    return status;
                };
                if (op == "ping") {
                    reply = with_status(Json{{"v", 1}, {"op", "ping_result"}, {"ok", true}});
                } else if (op == "stats") {
                    reply = with_status(Json{{"v", 1}, {"op", "stats_result"},
                                             {"ok", true}, {"busy", busy_task}});
                } else if (op == "shutdown") {
                    g_shutdown = 1;
                    reply = Json{{"v", 1}, {"op", "shutdown_ack"}, {"ok", true}};
                } else if (op == "encode") {
                    encode_job = true;
                    const h3_encoder::EncodeRequest job = h3_encoder::parse_encode_request(request);
                    request_image_count = job.images.size();
                    busy_task = job.out_prefix;
                    const std::string prompt_digest = file_sha256(job.prompt_file);
                    const std::string prompt_text = read_text(job.prompt_file);
                    require(!prompt_text.empty(), "empty prompt");
                    require(same_file_sha(job.prompt_file, prompt_digest), "prompt changed while being read");

                    std::vector<sd::Tensor<float>> images;
                    images.reserve(job.images.size());
                    std::string request_fingerprint = "prompt=" + prompt_digest + "|count=" +
                                                      std::to_string(job.images.size());
                    for (size_t i = 0; i < job.images.size(); ++i) {
                        const std::string& image_path = job.images[i];
                        const std::string metadata_path = sidecar_path(image_path);
                        const std::string image_digest = file_sha256(image_path);
                        const std::string metadata_digest = file_sha256(metadata_path);
                        RawImage raw = load_raw_image(image_path);
                        require(same_file_sha(image_path, image_digest) &&
                                same_file_sha(metadata_path, metadata_digest),
                                "reference image changed while being read: " + image_path);
                        request_fingerprint += "|image[" + std::to_string(i) + "]=" + image_digest +
                                                "|sidecar[" + std::to_string(i) + "]=" + metadata_digest;
                        std::vector<int64_t> shape = {raw.width, raw.height, raw.channels, 1};
                        images.emplace_back(shape, std::move(raw.data));
                    }
                    require_outputs_absent(job.out_prefix);

                    RunnerEndGuard runner_end_guard{encoder.get()};
                    // ---- verbatim per-prompt dump-tap path from h3_vision_dual_probe_v3 ----
                    std::string prompt;
                    LLM::ImageEmbeds image_embeds;
                    LLM::DeepStackImageEmbeds deepstack_image_embeds;
                    std::vector<LLM::ImageGrid> image_grids;
                    const std::string placeholder = "<|image_pad|>";
                    const int patch_size = encoder->llm->config.vision.patch_size;
                    const int factor = patch_size * encoder->llm->config.vision.spatial_merge_size;

                    auto resize_for_vision = [&](const sd::Tensor<float>& image) {
                        int height = static_cast<int>(image.shape()[1]);
                        int width  = static_cast<int>(image.shape()[0]);
                        int h_bar  = std::max(factor, static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor);
                        int w_bar  = std::max(factor, static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor);
                        resize_image_dims_copy(height, width, h_bar, w_bar, factor, 3136, 12845056,
                                               RefImageResizeMode::AREA);
                        auto resized = sd::ops::interpolate(
                            image, std::vector<int64_t>{w_bar, h_bar, image.shape()[2], image.shape()[3]});
                        for (int64_t i = 0; i < resized.numel(); ++i) {
                            resized[i] = std::clamp(resized[i], 0.f, 1.f) * 2.f - 1.f;
                        }
                        return resized;
                    };

                    auto add_vision_outputs = [&](std::vector<sd::Tensor<float>> image_outputs,
                                                  int grid_h, int grid_w) {
                        require(image_outputs.size() == 4, "vision tower returned != 4 outputs");
                        auto image_embed = std::move(image_outputs[0]);
                        prompt += "<|vision_start|>";
                        int image_embed_idx = static_cast<int>(encoder->tokenizer->encode(prompt, nullptr).size());
                        image_embeds.emplace_back(image_embed_idx, image_embed);
                        if (deepstack_image_embeds.empty()) {
                            deepstack_image_embeds.resize(image_outputs.size() - 1);
                        }
                        for (size_t layer = 0; layer < deepstack_image_embeds.size(); ++layer) {
                            deepstack_image_embeds[layer].emplace_back(image_embed_idx, std::move(image_outputs[layer + 1]));
                        }
                        image_grids.push_back({image_embed_idx,
                                               static_cast<int>(image_embed.shape()[1]),
                                               grid_h, grid_w});
                        for (int64_t i = 0; i < image_embed.shape()[1]; ++i) prompt += placeholder;
                        prompt += "<|vision_end|>";
                    };

                    for (size_t i = 0; i < images.size(); ++i) {
                        auto resized = resize_for_vision(images[i]);
                        prompt += "<Picture " + std::to_string(i + 1) + ">: ";
                        add_vision_outputs(encoder->llm->encode_image_outputs(threads, resized, false),
                                           static_cast<int>(resized.shape()[1]) / patch_size,
                                           static_cast<int>(resized.shape()[0]) / patch_size);
                    }
                    prompt += prompt_text;

                    auto ids = encoder->tokenizer->encode(prompt, nullptr);
                    require(!ids.empty(), "tokenizer returned no ids");
                    std::vector<int32_t> tags(ids.size(), 1);
                    for (const auto& item : image_embeds) {
                        int64_t begin = std::max<int64_t>(0, item.first - 1);
                        int64_t end = std::min<int64_t>(static_cast<int64_t>(tags.size()),
                                                        item.first + item.second.shape()[1] + 1);
                        std::fill(tags.begin() + begin, tags.begin() + end, 0);
                    }
                    auto tap = encoder->llm->compute(threads,
                                                     sd::Tensor<int32_t>::from_vector(ids),
                                                     sd::Tensor<float>(),
                                                     image_embeds,
                                                     {tap_layer},
                                                     false,
                                                     false,
                                                     deepstack_image_embeds,
                                                     image_grids);
                    require(!tap.empty() && tap.shape()[0] == encoder->llm->config.hidden_size,
                            "tap output empty or wrong width");
                    require(tap.shape()[1] == static_cast<int64_t>(ids.size()), "tap token count mismatch");
                    for (float value : tap.values()) require(std::isfinite(value), "non-finite tap value");

                    ExclusiveOutputs outputs;
                    write_tensor(outputs, job.out_prefix + "-tap.f32", tap);
                    write_vector(outputs, job.out_prefix + "-tags.i32", tags);
                    write_vector(outputs, job.out_prefix + "-token-ids.i32", ids);
                    write_vector(outputs, job.out_prefix + "-qwen-positions.i32", encoder->llm->input_pos_vec);
                    size_t v0 = 0, t1 = 0;
                    for (int32_t tag : tags) { if (tag == 0) v0++; else t1++; }

                    const std::string joined = file_sha256(job.out_prefix + "-tap.f32") + "|" +
                                               file_sha256(job.out_prefix + "-tags.i32") + "|" +
                                               file_sha256(job.out_prefix + "-token-ids.i32") + "|" +
                                               file_sha256(job.out_prefix + "-qwen-positions.i32");
                    auto prior = determinism.find(request_fingerprint);
                    require(prior == determinism.end() || prior->second == joined,
                            "resident_state_pollution for identical request fingerprint");
                    determinism[request_fingerprint] = joined;
                    outputs.commit();
                    ++jobs_done;
                    busy_task.clear();
                    reply = Json{{"v", 1}, {"op", "encode_result"}, {"ok", true},
                                 {"tokens", ids.size()}, {"vision_tag0", v0}, {"text_tag1", t1},
                                 {"elapsed_ms", (ggml_time_us() - job_start) / 1000},
                                 {"prompt_sha", prompt_digest}, {"request_fingerprint", request_fingerprint},
                                 {"image_count", images.size()}};
                    std::cout << "H3_ENCODER_SERVER_JOB " << reply.dump() << std::endl;
                } else {
                    reply = Json{{"v", 1}, {"op", "error"}, {"ok", false}, {"error", "bad_request"}};
                }
            } catch (const std::exception& e) {
                if (encode_job) ++jobs_failed;
                busy_task.clear();
                reply = Json{{"v", 1}, {"op", encode_job ? "jobfail" : "error"},
                             {"ok", false}, {"error", e.what()}};
                std::cerr << "H3_ENCODER_SERVER_JOB_FAIL: " << e.what() << std::endl;
            }
            send_reply(conn, reply);
            ::close(conn);
        }
        encoder->runner_end();
        if (listen_fd >= 0) {
            ::close(listen_fd);
            listen_fd = -1;
        }
        encoder.reset();
        manager.reset();
        ggml_backend_free(backend);
        unlink_owned_socket(sock_path, socket_identity, has_socket_identity);
        std::cout << "H3_ENCODER_SERVER_STOPPED {\"jobs_done\":" << jobs_done
                  << ",\"jobs_failed\":" << jobs_failed << "}" << std::endl;
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "H3_ENCODER_SERVER_FAIL: " << exception.what() << std::endl;
        if (encoder) { try { encoder->runner_end(); } catch (...) {} }
        encoder.reset();
        manager.reset();
        if (backend != nullptr) ggml_backend_free(backend);
        if (listen_fd >= 0) ::close(listen_fd);
        unlink_owned_socket(sock_path, socket_identity, has_socket_identity);
        return 1;
    }
}
