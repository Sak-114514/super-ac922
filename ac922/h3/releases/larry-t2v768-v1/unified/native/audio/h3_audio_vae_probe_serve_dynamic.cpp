// h3_audio_vae_probe_serve.cpp -- resident-services-20261102 module B part 2.
// Copy of h3-clipproj-interop-20261028/audio-vae-probe/h3_audio_vae_probe.cpp
// with a unix-sock SERVE mode added; the serve block is modeled on the
// encoder server (encoder-service-20261102/src/
// h3_vision_dual_probe_server_v3.cpp): setup-once (backend + eager weight
// load + synchronize happen ONCE at boot), then accept() one JSON line per
// connection (ping / stats / shutdown / decode). Per decode job: read_input
// -> runner->decode -> write_output with the decode timer scope kept exactly
// as the one-shot form (Clock::now AFTER the eager load, around decode only).
// Every ::send carries MSG_NOSIGNAL (SIGPIPE hardening, same fix as the
// encoder server). One-shot mode (no --sock) is byte-identical in behavior.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

#include "json.hpp"
#include "core/ggml_extend_backend.h"
#include "core/tensor_ggml.hpp"
#include "model_loader.h"
#include "model_manager.h"
#include "stable-diffusion.h"
#include "model/vae/minimax_h3_audio_vae.hpp"

namespace {
using Clock=std::chrono::steady_clock;
using Json=nlohmann::json;
struct Args {std::string model,prefix,out,sock; int threads=4; bool validate_only=false;};
volatile std::sig_atomic_t g_shutdown=0;
void on_signal(int){g_shutdown=1;}
[[noreturn]] void fail(const std::string& m){throw std::invalid_argument(m+"\nUsage: h3-audio-vae-probe --audio-vae FILE --latent-prefix PREFIX --output-prefix PATH [--threads N] [--validate-only] [--sock PATH]");}
Args parse(int argc,char**argv){Args a;auto val=[&](int&i){if(i+1>=argc)fail("missing option value");return std::string(argv[++i]);};for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--audio-vae")a.model=val(i);else if(x=="--latent-prefix")a.prefix=val(i);else if(x=="--output-prefix")a.out=val(i);else if(x=="--sock")a.sock=val(i);else if(x=="--threads")a.threads=std::stoi(val(i));else if(x=="--validate-only")a.validate_only=true;else if(x=="--help"||x=="-h"){std::cout<<"Usage: h3-audio-vae-probe --audio-vae FILE --latent-prefix PREFIX --output-prefix PATH [--threads N] [--validate-only] [--sock PATH]\n";std::exit(0);}else fail("unknown argument: "+x);}if((!a.validate_only&&a.model.empty())||a.prefix.empty()||(!a.validate_only&&!a.sock.empty()&&a.model.empty())||(!a.validate_only&&a.sock.empty()&&a.out.empty())||a.threads<1)fail("audio-VAE, latent prefix, output and positive thread count are required");return a;}
std::vector<int64_t> shape_from_meta(const Json&j){if(!j.contains("shape")||!j["shape"].is_array())throw std::runtime_error("latent sidecar missing shape");std::vector<int64_t>s;for(auto&v:j["shape"])s.push_back(v.get<int64_t>());if(s.size()!=4||s[0]<207||s[0]>405||s[1]!=2||s[2]!=32||s[3]!=1)throw std::runtime_error("expected H3 audio latent [207..405,2,32,1]");return s;}
sd::Tensor<float> read_input(const std::string&prefix,Json& meta){std::ifstream mf(prefix+".json");if(!mf)throw std::runtime_error("cannot read audio latent sidecar");mf>>meta;if(meta.value("dtype",std::string())!="float32")throw std::runtime_error("audio latent must be float32");auto s=shape_from_meta(meta);sd::Tensor<float>x(s);auto bytes=x.numel()*sizeof(float);if(meta.value("bytes",uint64_t(0))!=bytes)throw std::runtime_error("audio latent byte count mismatch");std::ifstream f(prefix+".bin",std::ios::binary);if(!f)throw std::runtime_error("cannot read audio latent payload");f.read(reinterpret_cast<char*>(x.data()),bytes);if(!f||f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("audio latent payload length mismatch");for(int64_t i=0;i<x.numel();++i)if(!std::isfinite(x.data()[i]))throw std::runtime_error("non-finite input audio latent");return x;}
void write_output(const std::string&prefix,const sd::Tensor<float>&x,Json meta){auto p=std::filesystem::path(prefix);if(p.has_parent_path())std::filesystem::create_directories(p.parent_path());auto bin=prefix+".f32",j=prefix+".json";if(std::filesystem::exists(bin)||std::filesystem::exists(j))throw std::runtime_error("refusing to overwrite audio output");const uint64_t bytes=x.numel()*sizeof(float);uint64_t finite=0;float mn=INFINITY,mx=-INFINITY;double sum=0;std::ofstream f(bin,std::ios::binary);if(!f)throw std::runtime_error("cannot create waveform output");f.write(reinterpret_cast<const char*>(x.data()),bytes);if(!f)throw std::runtime_error("waveform write failed");for(int64_t i=0;i<x.numel();++i)if(std::isfinite(x.data()[i])){++finite;mn=std::min(mn,x.data()[i]);mx=std::max(mx,x.data()[i]);sum+=x.data()[i];}else throw std::runtime_error("non-finite waveform output");meta["status"]="audio_decode_complete";meta["output"]={{"file",bin},{"dtype","float32"},{"layout","sd::Tensor native X-fastest"},{"shape",x.shape()},{"bytes",bytes},{"finite_values",finite},{"minimum",mn},{"maximum",mx},{"mean",sum/std::max<uint64_t>(1,finite)}};meta["sample_rate_hz"]=32000;std::ofstream out(j);if(!out)throw std::runtime_error("cannot create waveform sidecar");out<<meta.dump(2)<<'\n';}

std::string recv_line(const int conn){
    std::string body; char buf[4096];
    while(body.find('\n')==std::string::npos && body.size()<(1<<16)){
        const ssize_t n=::recv(conn,buf,sizeof(buf),0);
        if(n<=0)break;
        body.append(buf,static_cast<size_t>(n));
    }
    return body.substr(0,body.find('\n'));
}
bool json_get_string(const std::string& body,const std::string& key,std::string& out){
    const auto pos=body.find("\""+key+"\"");
    if(pos==std::string::npos)return false;
    auto p=body.find(':',pos+key.size()+2);
    if(p==std::string::npos)return false;
    ++p; while(p<body.size() && (body[p]==' '||body[p]=='\t'))++p;
    if(p>=body.size()||body[p]!='"')return false;
    ++p; std::string value;
    while(p<body.size() && body[p]!='"'){ if(body[p]=='\\'&&p+1<body.size()){value+=body[p+1];p+=2;continue;} value+=body[p];++p; }
    out=value; return true;
}
void send_line(const int conn,const std::string& line){
    const std::string payload=line+"\n";
    ::send(conn,payload.c_str(),payload.size(),MSG_NOSIGNAL);
}
}
int main(int argc,char** argv) {
    std::string sock_path;
    try {
        Args args_raw = parse(argc, argv);
        sock_path = args_raw.sock;
        if (!sock_path.empty()) {
            // ---------------- resident serve mode ----------------
            Json input_metadata_unused;
            if (!std::filesystem::is_regular_file(args_raw.model)) {
                throw std::runtime_error("audio-VAE file missing");
            }
            const auto boot_start = Clock::now();
            ggml_backend_load_all();
            SDBackendManager backends;
            std::string error;
            if (!backends.init("vae=cuda0", "vae=cuda0", nullptr, &error)) {
                throw std::runtime_error("cannot init audio VAE CUDA backend: " + error);
            }
            auto backend = backends.runtime_backend(SDBackendModule::VAE);
            if (!backend) throw std::runtime_error("audio VAE backend is null");
            auto manager = std::make_shared<ModelManager>();
            manager->set_n_threads(args_raw.threads);
            manager->set_enable_mmap(true);
            manager->set_prefetch_disabled(true);
            manager->set_segmented_compute_disabled(false);
            if (!manager->loader().init_from_file(args_raw.model)) {
                throw std::runtime_error("cannot inspect original H3 AudioVAE weights");
            }
            auto runner = std::make_shared<MiniMaxH3::AudioVAERunner>(
                backend, manager->loader().get_tensor_storage_map(), "", manager);
            size_t parameter_bytes = 0;
            if (!manager->register_runner_params("H3 Audio VAE", *runner,
                    ModelManager::ResidencyMode::ParamBackend, backend, backend, &parameter_bytes)) {
                throw std::runtime_error("AudioVAE parameter registration failed");
            }
            if (!manager->validate_registered_tensors() || !manager->load_all_params_eagerly()) {
                throw std::runtime_error("AudioVAE weights failed eager load");
            }
            ggml_backend_synchronize(backend);
            const double load_seconds = std::chrono::duration<double>(Clock::now()-boot_start).count();

            ::unlink(sock_path.c_str());
            const int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if (listen_fd < 0) throw std::runtime_error("socket() failed");
            sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            if (sock_path.size() >= sizeof(addr.sun_path) - 1) throw std::runtime_error("sock path too long");
            std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
            if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
                throw std::runtime_error("bind failed on " + sock_path);
            if (::listen(listen_fd, 4) != 0) throw std::runtime_error("listen failed");
            // accept() timeout so the SIGTERM handler can take effect promptly
            // (a bare blocking accept would swallow TERM until the next client)
            struct timeval accept_tv{2, 0};
            ::setsockopt(listen_fd, SOL_SOCKET, SO_RCVTIMEO, &accept_tv, sizeof(accept_tv));
            std::signal(SIGTERM, on_signal);
            std::signal(SIGINT, on_signal);

            std::cout << "H3_AUDIO_VAE_SERVER_READY {\"sock\":\"" << sock_path
                      << "\",\"load_seconds\":" << load_seconds
                      << ",\"parameter_bytes\":" << parameter_bytes << "}" << std::endl;

            long jobs_done = 0, jobs_failed = 0;
            std::string busy;
            while (!g_shutdown) {
                const int conn = ::accept(listen_fd, nullptr, nullptr);
                if (conn < 0) { if (g_shutdown) break; continue; }
                const std::string body = recv_line(conn);
                std::string reply;
                const auto job_start = Clock::now();
                try {
                    if (body.find("\"op\":\"ping\"") != std::string::npos ||
                        body.find("\"op\": \"ping\"") != std::string::npos) {
                        reply = "{\"v\":1,\"op\":\"ping_result\",\"ok\":true,\"stage\":\"ready\"}";
                    } else if (body.find("\"op\":\"stats\"") != std::string::npos ||
                               body.find("\"op\": \"stats\"") != std::string::npos) {
                        reply = std::string("{\"v\":1,\"op\":\"stats_result\",\"ok\":true,\"stage\":\"")
                                + (g_shutdown ? "draining" : "ready")
                                + "\",\"jobs_done\":" + std::to_string(jobs_done)
                                + ",\"jobs_failed\":" + std::to_string(jobs_failed)
                                + ",\"busy\":\"" + busy + "\"}";
                    } else if (body.find("\"op\":\"shutdown\"") != std::string::npos ||
                               body.find("\"op\": \"shutdown\"") != std::string::npos) {
                        g_shutdown = 1;
                        reply = "{\"v\":1,\"op\":\"shutdown_ack\",\"ok\":true}";
                    } else if (body.find("\"op\":\"decode\"") != std::string::npos ||
                               body.find("\"op\": \"decode\"") != std::string::npos) {
                        std::string latent_prefix, output_prefix;
                        if (!json_get_string(body, "latent_prefix", latent_prefix))
                            throw std::runtime_error("decode needs latent_prefix");
                        if (!json_get_string(body, "output_prefix", output_prefix))
                            throw std::runtime_error("decode needs output_prefix");
                        busy = output_prefix;
                        Json input_metadata;
                        auto latent = read_input(latent_prefix, input_metadata);
                        // decode timer scope kept from the one-shot form:
                        // starts AFTER the (boot-time) eager load, wraps decode only.
                        const auto start = Clock::now();
                        auto waveform = runner->decode(args_raw.threads, latent);
                        ggml_backend_synchronize(backend);
                        const double decode_seconds = std::chrono::duration<double>(Clock::now() - start).count();
                        if (waveform.empty()) throw std::runtime_error("AudioVAE returned empty waveform");
                        Json output_metadata = {
                            {"scope", "AudioVAE-only diagnostic; no DiT/video VAE/mux"},
                            {"model", args_raw.model},
                            {"latent_input", {{"prefix", latent_prefix}, {"sidecar", input_metadata},
                                {"interpretation", "diffusion-space after H3 process_latent_out; AudioVAE applies its own latents_std/mean once"}}},
                            {"sample_rate_hz", runner->output_sample_rate()},
                            {"parameter_bytes", parameter_bytes},
                            {"decode_seconds", decode_seconds},
                        };
                        write_output(output_prefix, waveform, std::move(output_metadata));
                        ++jobs_done;
                        busy.clear();
                        reply = "{\"v\":1,\"op\":\"decode_result\",\"ok\":true,\"decode_seconds\":"
                                + std::to_string(decode_seconds) + ",\"job_seconds\":"
                                + std::to_string(std::chrono::duration<double>(Clock::now() - job_start).count())
                                + ",\"output\":\"" + output_prefix + ".f32\"}";
                        std::cout << "H3_AUDIO_VAE_SERVER_JOB {\"decode_seconds\":" << decode_seconds
                                  << ",\"output\":\"" << output_prefix << ".f32\"}" << std::endl;
                    } else {
                        reply = "{\"v\":1,\"op\":\"error\",\"ok\":false,\"error\":\"bad_request\"}";
                    }
                } catch (const std::exception& e) {
                    ++jobs_failed;
                    busy.clear();
                    reply = std::string("{\"v\":1,\"op\":\"decode_result\",\"ok\":false,\"error\":\"")
                            + e.what() + "\"}";
                    std::cerr << "H3_AUDIO_VAE_SERVER_JOB_FAIL: " << e.what() << std::endl;
                }
                send_line(conn, reply);
                ::close(conn);
            }
            runner->runner_end();
            if (!manager->unregister_param_tensors("H3 Audio VAE", &parameter_bytes)) {
                throw std::runtime_error("AudioVAE unregister failed");
            }
            runner.reset();
            manager.reset();
            backends.reset();
            ::unlink(sock_path.c_str());
            std::cout << "H3_AUDIO_VAE_SERVER_STOPPED {\"jobs_done\":" << jobs_done
                      << ",\"jobs_failed\":" << jobs_failed << "}" << std::endl;
            return 0;
        }

        // ---------------- one-shot mode (unchanged) ----------------
        const auto args = args_raw;
        Json input_metadata;
        auto latent = read_input(args.prefix, input_metadata);
        if (args.validate_only) {
            const int64_t samples_per_stream = latent.shape()[0] * 800;
            Json result = {
                {"status", "CPU_INPUT_PASS"},
                {"path_prefix", args.prefix},
                {"shape", latent.shape()},
                {"finite_values", latent.numel()},
                {"input_bytes", latent.numel() * sizeof(float)},
                {"input_interpretation", "diffusion-space after H3 process_latent_out; AudioVAE applies latents_std/mean exactly once internally"},
                {"sample_rate_hz", 32000},
                {"expected_samples_per_stream", samples_per_stream},
                {"expected_streams", 2},
                {"expected_duration_seconds", double(samples_per_stream) / 32000.0},
            };
            std::cout << result.dump(2) << std::endl;
            return 0;
        }
        if (!std::filesystem::is_regular_file(args.model)) {
            throw std::runtime_error("audio-VAE file missing");
        }

        ggml_backend_load_all();
        SDBackendManager backends;
        std::string error;
        if (!backends.init("vae=cuda0", "vae=cuda0", nullptr, &error)) {
            throw std::runtime_error("cannot init audio VAE CUDA backend: " + error);
        }
        auto backend = backends.runtime_backend(SDBackendModule::VAE);
        if (!backend) throw std::runtime_error("audio VAE backend is null");

        auto manager = std::make_shared<ModelManager>();
        manager->set_n_threads(args.threads);
        manager->set_enable_mmap(true);
        manager->set_prefetch_disabled(true);
        manager->set_segmented_compute_disabled(false);
        if (!manager->loader().init_from_file(args.model)) {
            throw std::runtime_error("cannot inspect original H3 AudioVAE weights");
        }
        auto runner = std::make_shared<MiniMaxH3::AudioVAERunner>(
            backend, manager->loader().get_tensor_storage_map(), "", manager);
        size_t parameter_bytes = 0;
        if (!manager->register_runner_params("H3 Audio VAE", *runner,
                ModelManager::ResidencyMode::ParamBackend, backend, backend, &parameter_bytes)) {
            throw std::runtime_error("AudioVAE parameter registration failed");
        }
        if (!manager->validate_registered_tensors() || !manager->load_all_params_eagerly()) {
            throw std::runtime_error("AudioVAE weights failed eager load");
        }
        ggml_backend_synchronize(backend);
        const auto start = Clock::now();
        auto waveform = runner->decode(args.threads, latent);
        ggml_backend_synchronize(backend);
        const double decode_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (waveform.empty()) throw std::runtime_error("AudioVAE returned empty waveform");

        Json output_metadata = {
            {"scope", "AudioVAE-only diagnostic; no DiT/video VAE/mux"},
            {"model", args.model},
            {"latent_input", {{"prefix", args.prefix}, {"sidecar", input_metadata},
                {"interpretation", "diffusion-space after H3 process_latent_out; AudioVAE applies its own latents_std/mean once"}}},
            {"sample_rate_hz", runner->output_sample_rate()},
            {"parameter_bytes", parameter_bytes},
            {"decode_seconds", decode_seconds},
        };
        write_output(args.out, waveform, std::move(output_metadata));
        runner->runner_end();
        if (!manager->unregister_param_tensors("H3 Audio VAE", &parameter_bytes)) {
            throw std::runtime_error("AudioVAE unregister failed");
        }
        runner.reset();
        manager.reset();
        backends.reset();
        std::cout << "H3_AUDIO_VAE_PROBE_PASS sample_rate=32000 decode_seconds="
                  << decode_seconds << " output=" << args.out << ".f32" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "H3_AUDIO_VAE_PROBE_FAIL " << error.what() << std::endl;
        if (!sock_path.empty()) ::unlink(sock_path.c_str());
        return 1;
    }
}
