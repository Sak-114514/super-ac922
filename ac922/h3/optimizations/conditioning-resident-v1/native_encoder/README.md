# Dynamic resident H3 encoder fork

This isolated fork keeps the 2026-11-02 encoder loading and tap-24 math, while moving reference images from process startup into each `encode` request. Text and vision GGUFs, encoder registration, and (for `--residency resident`) the eager parameter load happen once before the server reports ready.

## Request protocol

Send one UTF-8 JSON object per Unix socket connection, terminated by `\n`:

```json
{"v":1,"op":"encode","prompt_file":"/path/prompt.txt","out_prefix":"/path/result","images":["/path/ref 1.f32","/path/ref 2.f32"]}
```

`images` is required, ordered, and may contain 0–4 absolute `.f32` paths. Each image must have an adjacent `.json` sidecar with positive integer `width`, `height`, and `channels: 3`. Empty arrays are valid for text-only encoding. The server returns `jobfail` on encode errors and never replaces existing output files. Successful requests write `-tap.f32`, `-tags.i32`, `-token-ids.i32`, and `-qwen-positions.i32`.

The request fingerprint combines the prompt SHA-256 with each ordered image tensor and sidecar SHA-256. Repeated A-B-A requests therefore compare A only with the same prompt and ordered reference content. Each request gets local image/embed state; the runner workspace is ended at the end of the request while registered resident parameters remain in the manager.

`ping` and `stats` report the configured text/vision model paths, residency, parameter counts, loaded status, tap layer, and completed/failed job counts. The socket path is never unlinked unless its device and inode still identify this process's bound socket.

## Build and CPU parser check

On the AC922 build host, from this directory, run `bash build.sh`. This reuses the old build's exact compiler/link inputs and writes only to this tree's `bin/`; it does not execute the resulting binary. A JSON contract test can be built and run without model/CUDA libraries:

```sh
c++ -std=c++17 -Wall -Wextra -Iinclude tests/request_json_test.cpp -o bin/request_json_test
bin/request_json_test
```

The parser test covers UTF-8 and whitespace paths, ordered zero/two/four-image arrays, and invalid array shapes, relative paths, and NUL paths.
