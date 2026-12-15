// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// a2e_run runs recorded samples through the engine.
//
//   a2e_run --checkpoint <dir> --sample <packed.safetensors> [--out <dir>] [--repeat <n>] [--steps <n>]
//   a2e_run --checkpoint <dir> --set <dir> --out <dir> [--steps <n>]
//
// A sample is a `packed.safetensors` file written by the inference script of the alpamayo2-edge package
// (`python -m alpamayo2_edge.inference`, github.com/NVlabs/alpamayo2-edge). The tool reads the prompt token IDs
// (`tokenized_data.input_ids`) and the patches of all frames in prompt order (`tokenized_data.pixel_values`). It prints
// the reasoning tokens and the stage times of a request. With `--out`, it also writes the tokens, actions, and image
// embeddings as .npy files.
//
// The first request encodes all 22 frames. In a drive, each request has one new frame per camera, so the stage times
// are measured on `--repeat` additional requests in which the newest frame of each camera is encoded again.
//
// `--set` runs every sample in a directory (`<dir>/<name>/packed.safetensors`) through one engine and writes the tokens
// and actions of each sample to `<out>/<name>/`. Use it to check the engine on an evaluation set. A sample directory
// can contain the starting noise of the sample as `noise.npy` (float32 or float64, 6 x 64 x 2 values).
//
// `--steps` sets the number of Euler steps of the action head. The default is 6. The model's own setting is 10.

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "alpamayo2edge.h"
#include "files.h"

namespace {

[[noreturn]] void usage() {
    fprintf(stderr, "usage: a2e_run --checkpoint <dir> --sample <packed.safetensors> [--out <dir>] [--repeat <n>] [--steps <n>]\n"
                    "       a2e_run --checkpoint <dir> --set <dir> --out <dir> [--steps <n>]\n");
    exit(2);
}

// A count given on the command line: a whole number from 0 up, or the usage message.
int count(const char* text) {
    char* end = nullptr;
    errno = 0;
    const long value = strtol(text, &end, 10);
    if (end == text || *end || errno || value < 0 || value > INT_MAX) usage();
    return int(value);
}

void must(int status) {
    if (status) {
        fprintf(stderr, "a2e_run: %s\n", a2e_last_error());
        exit(1);
    }
}

// Writes a little-endian array as a NumPy .npy file (version 1.0).
void write_npy(const std::string& path, const char* dtype, const std::vector<size_t>& shape, const void* data, size_t bytes) {
    std::string header = std::string("{'descr': '") + dtype + "', 'fortran_order': False, 'shape': (";
    for (size_t s : shape) header += std::to_string(s) + ",";
    header += "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    FILE* file = fopen(path.c_str(), "wb");
    if (!file) {
        fprintf(stderr, "a2e_run: cannot write %s\n", path.c_str());
        exit(1);
    }
    const uint16_t length = uint16_t(header.size());
    bool written = fwrite("\x93NUMPY\x01\x00", 1, 8, file) == 8 && fwrite(&length, 2, 1, file) == 1;
    written = written && fwrite(header.data(), 1, header.size(), file) == header.size();
    written = written && fwrite(data, 1, bytes, file) == bytes;
    written = (fclose(file) == 0) && written;
    if (!written) {                                                 // a full disk: no truncated file is left behind
        remove(path.c_str());
        fprintf(stderr, "a2e_run: cannot write %s\n", path.c_str());
        exit(1);
    }
}

// Reads a .npy file of little-endian float32 or float64 values and returns them as float32.
std::vector<float> read_npy(const std::string& path, size_t count) {
    FILE* file = fopen(path.c_str(), "rb");
    std::vector<char> bytes;
    char chunk[4096];
    for (size_t n; file && (n = fread(chunk, 1, sizeof chunk, file)) > 0;) bytes.insert(bytes.end(), chunk, chunk + n);
    if (file) fclose(file);
    uint16_t header = 0;
    if (bytes.size() < 10 || memcmp(bytes.data(), "\x93NUMPY\x01", 7)) {
        fprintf(stderr, "a2e_run: %s is not a version 1 .npy file\n", path.c_str());
        exit(1);
    }
    memcpy(&header, &bytes[8], 2);
    const std::string description(bytes.data() + 10, bytes.data() + std::min(bytes.size(), size_t(10) + header));
    const bool f4 = description.find("'<f4'") != std::string::npos, f8 = description.find("'<f8'") != std::string::npos;
    const size_t data = size_t(10) + header, width = f4 ? 4 : 8;
    if (!(f4 || f8) || description.find("False") == std::string::npos || bytes.size() != data + count * width) {
        fprintf(stderr, "a2e_run: %s must hold %zu float32 or float64 values in C order\n", path.c_str(), count);
        exit(1);
    }
    std::vector<float> values(count);
    for (size_t i = 0; i < count; i++) {
        if (f4) {
            memcpy(&values[i], &bytes[data + 4 * i], 4);
        } else {
            double value;
            memcpy(&value, &bytes[data + 8 * i], 8);
            values[i] = float(value);
        }
    }
    return values;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// A recorded sample: the prompt and the frames in prompt order (camera by camera, oldest frame first).
struct Sample {
    explicit Sample(const std::string& path) : packed(path), ids(packed.get("tokenized_data.input_ids", "I64")) {
        static const int frames_of[A2E_CAMERAS] = {3, 5, 3, 3, 3, 5};
        const a2e::Tensor& values = packed.get("tokenized_data.pixel_values", "F32");
        // The tensor holds the patches of the 22 frames: checked before a frame's pointer is formed.
        for (int camera = 0; camera < A2E_CAMERAS; camera++) patches += frames_of[camera] * a2e_camera_patches(camera);
        if (values.shape.size() != 2 || values.rows() != patches || values.cols() != A2E_PATCH_VALUES) {
            fprintf(stderr, "a2e_run: %s holds %lld patches; the prompt's 22 frames have %lld\n", path.c_str(), (long long)values.rows(), (long long)patches);
            exit(1);
        }
        const float* at = reinterpret_cast<const float*>(values.data);
        for (int camera = 0; camera < A2E_CAMERAS; camera++)
            for (int f = 0; f < frames_of[camera]; f++) {
                if (f == frames_of[camera] - 1) newest.push_back(int(camera_of.size()));
                camera_of.push_back(camera);
                patches_of.push_back(at);
                at += size_t(a2e_camera_patches(camera)) * A2E_PATCH_VALUES;
            }
    }

    // Adds the frames to the engine under keys 0, 1, ...
    void put(a2e_engine* engine) {
        keys.clear();
        for (size_t f = 0; f < camera_of.size(); f++) {
            keys.push_back(f);
            must(a2e_put_frame(engine, keys[f], camera_of[f], patches_of[f], 0));
        }
    }

    a2e_request request(int steps) const {
        a2e_request q{};
        q.input_ids = reinterpret_cast<const int64_t*>(ids.data);
        q.rows = int(ids.count());
        q.frames = keys.data();
        q.action_steps = steps;
        return q;
    }

    a2e::SafeTensors packed;
    const a2e::Tensor& ids;
    std::vector<uint64_t> keys;
    std::vector<int> camera_of, newest;                         // newest: index of the newest frame of each camera.
    std::vector<const float*> patches_of;
    int64_t patches = 0;
};

// Runs every sample of a directory through one engine and writes the tokens and actions to <out>/<name>/.
void run_set(a2e_engine* engine, const std::string& set, const std::string& out, int steps) {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(set))
        if (std::filesystem::exists(entry.path() / "packed.safetensors")) names.push_back(entry.path().filename().string());
    std::sort(names.begin(), names.end());
    if (names.empty()) {
        fprintf(stderr, "a2e_run: no samples found in %s (expected <name>/packed.safetensors)\n", set.c_str());
        exit(1);
    }
    double time = 0;
    int rounds = 0;
    for (size_t n = 0; n < names.size(); n++) {
        Sample sample(set + "/" + names[n] + "/packed.safetensors");
        sample.put(engine);
        a2e_request request = sample.request(steps);
        std::vector<float> noise;
        if (std::filesystem::exists(set + "/" + names[n] + "/noise.npy")) {
            noise = read_npy(set + "/" + names[n] + "/noise.npy", sizeof(a2e_result::actions) / sizeof(float));
            request.noise = noise.data();
        }
        a2e_result result{};
        must(a2e_infer(engine, &request, &result));
        for (uint64_t key : sample.keys) must(a2e_drop_frame(engine, key));
        std::filesystem::create_directories(out + "/" + names[n]);
        write_npy(out + "/" + names[n] + "/tokens.npy", "<i4", {size_t(result.token_count)}, result.tokens, size_t(result.token_count) * 4);
        write_npy(out + "/" + names[n] + "/actions.npy", "<f4", {A2E_TRAJECTORIES, A2E_WAYPOINTS, 2}, result.actions, sizeof result.actions);
        time += result.prefill_ms + result.text_ms + result.action_ms;
        rounds += result.rounds;
        if ((n + 1) % 50 == 0 || n + 1 == names.size()) {
            printf("%zu of %zu samples\n", n + 1, names.size());
            fflush(stdout);
        }
    }
    if (!names.empty())
        printf("%zu samples: %.2f rounds of text a sample; prefill, text and action take %.1f ms a sample in the mean\n", names.size(),
               double(rounds) / double(names.size()), time / double(names.size()));
}

void run_sample(a2e_engine* engine, const std::string& path, const std::string& out, int repeat, int steps) {
    Sample sample(path);
    sample.put(engine);
    const int rows = int(sample.ids.count());
    std::vector<uint16_t> embeddings(size_t(sample.patches / 4) * A2E_EMBEDDING_WIDTH);
    a2e_request request = sample.request(steps);
    request.image_embeddings = embeddings.data();
    a2e_result result{};
    must(a2e_infer(engine, &request, &result));

    printf("prompt: %d rows; %d vision passes\ntokens:", rows, result.vision_passes);
    for (int i = 0; i < result.token_count; i++) printf(" %d", result.tokens[i]);
    printf("\ntext: %d tokens in %d rounds, proposals kept per round:", result.token_count, result.rounds);
    for (int i = 0; i < result.rounds; i++) printf(" %d", result.kept[i]);
    float largest = 0;
    for (float a : result.actions) largest = std::max(largest, a < 0 ? -a : a);
    printf("\nclosest token choice: a logit margin of %.3f\nactions: largest magnitude %.4f\n", result.closest_margin, largest);
    if (!out.empty()) {
        std::filesystem::create_directories(out);
        write_npy(out + "/tokens.npy", "<i4", {size_t(result.token_count)}, result.tokens, size_t(result.token_count) * 4);
        write_npy(out + "/actions.npy", "<f4", {A2E_TRAJECTORIES, A2E_WAYPOINTS, 2}, result.actions, sizeof result.actions);
        write_npy(out + "/image_embeddings.npy", "<f2", {size_t(sample.patches / 4), A2E_EMBEDDING_WIDTH}, embeddings.data(), embeddings.size() * 2);
    }
    if (repeat <= 0) return;

    // Repeat the request as in a drive: the newest frame of each camera is new and the engine holds the others.
    std::vector<double> vision, prefill, text, action, total;
    request.image_embeddings = nullptr;
    bool same = true;
    for (int r = 0; r < repeat; r++) {
        for (int f : sample.newest) {
            must(a2e_drop_frame(engine, sample.keys[f]));
            must(a2e_put_frame(engine, sample.keys[f], sample.camera_of[f], sample.patches_of[f], 0));
        }
        a2e_result again{};
        must(a2e_infer(engine, &request, &again));
        same = same && again.token_count == result.token_count && !memcmp(again.tokens, result.tokens, size_t(result.token_count) * 4) &&
               !memcmp(again.actions, result.actions, sizeof result.actions);
        vision.push_back(again.vision_ms);
        prefill.push_back(again.prefill_ms);
        text.push_back(again.text_ms);
        action.push_back(again.action_ms);
        total.push_back(again.total_ms);
    }
    printf("\n| stage (median of %d requests, one new frame per camera) | ms |\n|---|---|\n", repeat);
    printf("| vision (6 new frames, 1 pass) | %.2f |\n| prefill (%d rows) | %.2f |\n", median(vision), rows, median(prefill));
    printf("| reasoning text (%d tokens, %d rounds) | %.2f |\n| action (%d Euler steps) | %.2f |\n", result.token_count, result.rounds, median(text),
           result.action_steps, median(action));
    printf("| request | %.2f |\n", median(total));
    printf("repeats %s the first request's tokens and actions\n", same ? "equal" : "DIFFER FROM");
}

}   // namespace

int main(int argc, char** argv) {
    std::string checkpoint, sample, set, out;
    int repeat = 5, steps = 0;
    for (int i = 1; i < argc; i++) {
        const std::string name = argv[i];
        if (i + 1 >= argc) usage();
        const char* value = argv[++i];
        if (name == "--checkpoint") checkpoint = value;
        else if (name == "--sample") sample = value;
        else if (name == "--set") set = value;
        else if (name == "--out") out = value;
        else if (name == "--repeat") repeat = count(value);
        else if (name == "--steps") steps = count(value);
        else usage();
    }
    if (checkpoint.empty() || sample.empty() == set.empty() || (!set.empty() && out.empty())) usage();

    try {
        a2e_engine* engine = nullptr;
        const a2e_options options{checkpoint.c_str(), 0};
        must(a2e_create(&options, &engine));
        printf("engine ready: %.2f GiB of GPU memory\n", double(a2e_device_bytes(engine)) / double(1 << 30));
        if (set.empty()) run_sample(engine, sample, out, repeat, steps);
        else run_set(engine, set, out, steps);
        a2e_destroy(engine);
    } catch (const std::exception& error) {
        fprintf(stderr, "a2e_run: %s\n", error.what());
        return 1;
    }
    return 0;
}
