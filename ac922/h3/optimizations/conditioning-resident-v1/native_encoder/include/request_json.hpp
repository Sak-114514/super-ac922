#pragma once

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

namespace h3_encoder {

using Json = nlohmann::json;

struct EncodeRequest {
    std::string prompt_file;
    std::string out_prefix;
    std::vector<std::string> images;
};

inline Json parse_request(const std::string& body) {
    Json request = Json::parse(body);
    if (!request.is_object()) throw std::runtime_error("request must be a JSON object");
    if (!request.contains("v") || !request["v"].is_number_integer() || request["v"] != 1) {
        throw std::runtime_error("request version must be 1");
    }
    if (!request.contains("op") || !request["op"].is_string()) {
        throw std::runtime_error("request needs string op");
    }
    return request;
}

inline std::string required_path(const Json& request, const char* key) {
    if (!request.contains(key) || !request[key].is_string()) {
        throw std::runtime_error(std::string("encode needs string ") + key);
    }
    std::string path = request[key].get<std::string>();
    if (path.empty() || path.find('\0') != std::string::npos) {
        throw std::runtime_error(std::string("encode has invalid ") + key);
    }
    return path;
}

inline EncodeRequest parse_encode_request(const Json& request) {
    EncodeRequest result;
    result.prompt_file = required_path(request, "prompt_file");
    result.out_prefix = required_path(request, "out_prefix");
    if (!request.contains("images") || !request["images"].is_array()) {
        throw std::runtime_error("encode needs images array");
    }
    const Json& images = request["images"];
    if (images.size() > 4) throw std::runtime_error("encode supports at most 4 images");
    result.images.reserve(images.size());
    for (const auto& image : images) {
        if (!image.is_string()) throw std::runtime_error("image paths must be strings");
        std::string path = image.get<std::string>();
        if (path.empty() || path.find('\0') != std::string::npos) {
            throw std::runtime_error("image path is empty or contains NUL");
        }
        if (path.front() != '/') throw std::runtime_error("image paths must be absolute");
        result.images.push_back(std::move(path));
    }
    return result;
}

}  // namespace h3_encoder
