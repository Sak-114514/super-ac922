#include <cassert>
#include <stdexcept>
#include <string>

#include "request_json.hpp"

int main() {
    const auto parsed = h3_encoder::parse_request(
        R"({"v":1,"op":"encode","prompt_file":"/tmp/参考 图/提示词.txt","out_prefix":"/tmp/输出 前缀","images":["/tmp/参考 图/一.f32","/tmp/a b/二.f32"]})");
    const auto request = h3_encoder::parse_encode_request(parsed);
    assert(request.prompt_file == "/tmp/参考 图/提示词.txt");
    assert(request.out_prefix == "/tmp/输出 前缀");
    assert(request.images.size() == 2);
    assert(request.images[0] == "/tmp/参考 图/一.f32");
    assert(request.images[1] == "/tmp/a b/二.f32");

    const auto four = h3_encoder::parse_encode_request(h3_encoder::parse_request(
        R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":["/tmp/1.f32","/tmp/2.f32","/tmp/3.f32","/tmp/4.f32"]})"));
    assert(four.images.size() == 4);
    const auto none = h3_encoder::parse_encode_request(h3_encoder::parse_request(
        R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":[]})"));
    assert(none.images.empty());

    auto rejects = [](const std::string& body) {
        try {
            h3_encoder::parse_encode_request(h3_encoder::parse_request(body));
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    assert(rejects(R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":"x.f32"})"));
    assert(rejects(R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":["1","2","3","4","5"]})"));
    assert(rejects(R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":[""]})"));
    assert(rejects(R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":["relative.f32"]})"));
    assert(rejects(R"({"v":1,"op":"encode","prompt_file":"p","out_prefix":"o","images":["a\u0000b"]})"));
    assert(rejects(R"({"v":2,"op":"encode","prompt_file":"p","out_prefix":"o","images":[]})"));
    return 0;
}
