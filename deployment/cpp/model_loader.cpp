#include "deployment/cpp/model_loader.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <vector>

namespace avid {
namespace deployment {

namespace {

std::string sha256_file_hex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return "";
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint64_t bit_len = static_cast<uint64_t>(buf.size()) * 8ULL;
    buf.push_back(0x80u);
    while ((buf.size() % 64u) != 56u) {
        buf.push_back(0x00u);
    }
    for (int i = 7; i >= 0; --i) {
        buf.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
    }
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    for (size_t off = 0; off < buf.size(); off += 64u) {
        uint32_t w[64];
        for (int t = 0; t < 16; ++t) {
            w[t] = (static_cast<uint32_t>(buf[off + t * 4]) << 24) |
                   (static_cast<uint32_t>(buf[off + t * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buf[off + t * 4 + 2]) << 8) |
                   static_cast<uint32_t>(buf[off + t * 4 + 3]);
        }
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 64; ++t) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t tmp1 = hh + S1 + ch + kK[t] + w[t];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t tmp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + tmp1;
            d = c; c = b; b = a; a = tmp1 + tmp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char hex[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + i * 8, 9, "%08x", h[i]);
    }
    hex[64] = '\0';
    return std::string(hex);
}

bool check_all_finite(const double* data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

void append_exe_relative_candidates(
    std::vector<std::string>& out_paths, const std::string& rel_suffix) {
    char exe_buf[4096];
    const ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len <= 0) {
        return;
    }
    exe_buf[len] = '\0';
    std::string dir(exe_buf);
    for (int depth = 0; depth < 6; ++depth) {
        const size_t slash = dir.find_last_of('/');
        if (slash == std::string::npos || slash == 0) {
            break;
        }
        dir.resize(slash);
        out_paths.push_back(dir + "/" + rel_suffix);
    }
}

}  // namespace

bool load_r2d2_binary_checkpoint(
    const std::string& path,
    R2D2ModelWeights& out_weights,
    std::string* err_msg) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err_msg) *err_msg = "Failed to open V2 checkpoint file: " + path;
        return false;
    }

    const std::streamsize file_size = ifs.tellg();
    if (file_size < static_cast<std::streamsize>(sizeof(R2D2BinaryHeader))) {
        if (err_msg) *err_msg = "Checkpoint file smaller than 32-byte header: " + path;
        return false;
    }

    ifs.seekg(0, std::ios::beg);
    R2D2BinaryHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(R2D2BinaryHeader))) {
        if (err_msg) *err_msg = "Failed to read header from " + path;
        return false;
    }

    if (std::memcmp(hdr.magic, "AVIDR2D2", 8) != 0) {
        if (err_msg) *err_msg = "Invalid checkpoint magic in " + path;
        return false;
    }
    if (hdr.version != R2D2_SCHEMA_VERSION_V2) {
        if (err_msg) {
            *err_msg = "Incompatible checkpoint schema version in " + path +
                       ": V2 runtime requires version 2, got version " +
                       std::to_string(hdr.version);
        }
        return false;
    }
    if (hdr.input_dim != R2D2_INPUT_DIM ||
        hdr.hidden_dim != R2D2_HIDDEN_DIM ||
        hdr.num_actions != R2D2_NUM_ACTIONS ||
        hdr.num_qubits != R2D2_NUM_QUBITS) {
        if (err_msg) {
            *err_msg = "V2 architecture dimension mismatch in " + path +
                       " (expected input_dim=82, hidden_dim=64, actions=6, qubits=9)";
        }
        return false;
    }

    constexpr size_t kExpectedFloats =
        R2D2_INPUT_DIM +
        R2D2_INPUT_DIM +
        (4 * R2D2_HIDDEN_DIM * R2D2_INPUT_DIM) +
        (4 * R2D2_HIDDEN_DIM * R2D2_HIDDEN_DIM) +
        (4 * R2D2_HIDDEN_DIM) +
        R2D2_HIDDEN_DIM +
        1 +
        (R2D2_NUM_ACTIONS * R2D2_HIDDEN_DIM) +
        R2D2_NUM_ACTIONS +
        (R2D2_NUM_QUBITS * R2D2_HIDDEN_DIM) +
        R2D2_NUM_QUBITS;
    constexpr std::streamsize kExpectedBytes =
        static_cast<std::streamsize>(sizeof(R2D2BinaryHeader) + kExpectedFloats * sizeof(double));

    if (file_size != kExpectedBytes) {
        if (err_msg) {
            *err_msg = "V2 checkpoint size mismatch in " + path + ": expected " +
                       std::to_string(kExpectedBytes) + " bytes, got " +
                       std::to_string(file_size);
        }
        return false;
    }

    auto read_floats = [&](double* dst, size_t count) -> bool {
        if (!ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(double)))) {
            return false;
        }
        return check_all_finite(dst, count);
    };

    if (!read_floats(out_weights.feature_scale, R2D2_INPUT_DIM) ||
        !read_floats(out_weights.feature_offset, R2D2_INPUT_DIM) ||
        !read_floats(&out_weights.W_ih[0][0], 4 * R2D2_HIDDEN_DIM * R2D2_INPUT_DIM) ||
        !read_floats(&out_weights.W_hh[0][0], 4 * R2D2_HIDDEN_DIM * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.b_ih, 4 * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.W_val, R2D2_HIDDEN_DIM) ||
        !read_floats(&out_weights.b_val, 1) ||
        !read_floats(&out_weights.W_adv[0][0], R2D2_NUM_ACTIONS * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.b_adv, R2D2_NUM_ACTIONS) ||
        !read_floats(&out_weights.W_gain[0][0], R2D2_NUM_QUBITS * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.b_gain, R2D2_NUM_QUBITS)) {
        if (err_msg) *err_msg = "Corrupted or non-finite weight tensor in " + path;
        return false;
    }

    out_weights.schema_version = hdr.version;
    out_weights.loaded_from_checkpoint = true;
    out_weights.checkpoint_path = path;
    out_weights.checkpoint_sha256 = sha256_file_hex(path);
    return true;
}

bool load_r2d2_v1_binary_checkpoint(
    const std::string& path,
    R2D2ModelWeightsV1& out_weights,
    std::string* err_msg) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err_msg) *err_msg = "Failed to open V1 checkpoint file: " + path;
        return false;
    }

    const std::streamsize file_size = ifs.tellg();
    if (file_size < static_cast<std::streamsize>(sizeof(R2D2BinaryHeader))) {
        if (err_msg) *err_msg = "Checkpoint file smaller than 32-byte header: " + path;
        return false;
    }

    ifs.seekg(0, std::ios::beg);
    R2D2BinaryHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(R2D2BinaryHeader))) {
        if (err_msg) *err_msg = "Failed to read header from " + path;
        return false;
    }

    if (std::memcmp(hdr.magic, "AVIDR2D2", 8) != 0) {
        if (err_msg) *err_msg = "Invalid checkpoint magic in " + path;
        return false;
    }
    if (hdr.version != R2D2_SCHEMA_VERSION_V1) {
        if (err_msg) {
            *err_msg = "Incompatible checkpoint schema version in " + path +
                       ": V1 loader requires version 1, got version " +
                       std::to_string(hdr.version);
        }
        return false;
    }
    if (hdr.input_dim != R2D2_V1_INPUT_DIM ||
        hdr.hidden_dim != R2D2_HIDDEN_DIM ||
        hdr.num_actions != R2D2_NUM_ACTIONS ||
        hdr.num_qubits != R2D2_NUM_QUBITS) {
        if (err_msg) *err_msg = "V1 architecture dimension mismatch in " + path;
        return false;
    }

    constexpr size_t kExpectedFloatsV1 =
        R2D2_V1_INPUT_DIM +
        R2D2_V1_INPUT_DIM +
        (4 * R2D2_HIDDEN_DIM * R2D2_V1_INPUT_DIM) +
        (4 * R2D2_HIDDEN_DIM * R2D2_HIDDEN_DIM) +
        (4 * R2D2_HIDDEN_DIM) +
        R2D2_HIDDEN_DIM +
        1 +
        (R2D2_NUM_ACTIONS * R2D2_HIDDEN_DIM) +
        R2D2_NUM_ACTIONS +
        (R2D2_NUM_QUBITS * R2D2_HIDDEN_DIM) +
        R2D2_NUM_QUBITS;
    constexpr std::streamsize kExpectedBytesV1 =
        static_cast<std::streamsize>(sizeof(R2D2BinaryHeader) + kExpectedFloatsV1 * sizeof(double));

    if (file_size != kExpectedBytesV1) {
        if (err_msg) *err_msg = "V1 checkpoint size mismatch in " + path;
        return false;
    }

    auto read_floats = [&](double* dst, size_t count) -> bool {
        if (!ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(double)))) {
            return false;
        }
        return check_all_finite(dst, count);
    };

    if (!read_floats(out_weights.feature_scale, R2D2_V1_INPUT_DIM) ||
        !read_floats(out_weights.feature_offset, R2D2_V1_INPUT_DIM) ||
        !read_floats(&out_weights.W_ih[0][0], 4 * R2D2_HIDDEN_DIM * R2D2_V1_INPUT_DIM) ||
        !read_floats(&out_weights.W_hh[0][0], 4 * R2D2_HIDDEN_DIM * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.b_ih, 4 * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.W_val, R2D2_HIDDEN_DIM) ||
        !read_floats(&out_weights.b_val, 1) ||
        !read_floats(&out_weights.W_adv[0][0], R2D2_NUM_ACTIONS * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.b_adv, R2D2_NUM_ACTIONS) ||
        !read_floats(&out_weights.W_gain[0][0], R2D2_NUM_QUBITS * R2D2_HIDDEN_DIM) ||
        !read_floats(out_weights.b_gain, R2D2_NUM_QUBITS)) {
        if (err_msg) *err_msg = "Corrupted or non-finite weight tensor in " + path;
        return false;
    }

    out_weights.schema_version = hdr.version;
    out_weights.loaded_from_checkpoint = true;
    out_weights.checkpoint_path = path;
    out_weights.checkpoint_sha256 = sha256_file_hex(path);
    return true;
}

bool load_default_r2d2_checkpoint(
    R2D2ModelWeights& out_weights,
    std::string* err_msg) {
    std::vector<std::string> candidate_paths;
    if (const char* env_path = std::getenv("AVID_CHECKPOINT_PATH")) {
        if (env_path[0] != '\0') {
            candidate_paths.emplace_back(env_path);
        }
    }
    candidate_paths.emplace_back("checkpoints/v2/r2d2_v2_trained.bin");
    candidate_paths.emplace_back("../checkpoints/v2/r2d2_v2_trained.bin");
    candidate_paths.emplace_back("../../checkpoints/v2/r2d2_v2_trained.bin");
    append_exe_relative_candidates(candidate_paths, "checkpoints/v2/r2d2_v2_trained.bin");

    std::string last_err;
    for (const auto& candidate : candidate_paths) {
        std::ifstream probe(candidate, std::ios::binary);
        if (probe.good()) {
            probe.close();
            if (load_r2d2_binary_checkpoint(candidate, out_weights, &last_err)) {
                return true;
            }
        }
    }
    if (err_msg) {
        *err_msg = last_err.empty()
                       ? "Could not locate checkpoints/v2/r2d2_v2_trained.bin"
                       : last_err;
    }
    return false;
}

bool load_default_r2d2_v1_checkpoint(
    R2D2ModelWeightsV1& out_weights,
    std::string* err_msg) {
    std::vector<std::string> candidate_paths;
    if (const char* env_path = std::getenv("AVID_V1_CHECKPOINT_PATH")) {
        if (env_path[0] != '\0') {
            candidate_paths.emplace_back(env_path);
        }
    }
    const char* rel_candidates[] = {
        "checkpoints/r2d2_v1_trained.bin",
        "checkpoints/v1/r2d2_v1_trained.bin",
        "../checkpoints/r2d2_v1_trained.bin",
        "../checkpoints/v1/r2d2_v1_trained.bin",
        "../../checkpoints/r2d2_v1_trained.bin",
        "../../checkpoints/v1/r2d2_v1_trained.bin",
    };
    for (const char* rel : rel_candidates) {
        candidate_paths.emplace_back(rel);
    }
    append_exe_relative_candidates(candidate_paths, "checkpoints/r2d2_v1_trained.bin");
    append_exe_relative_candidates(candidate_paths, "checkpoints/v1/r2d2_v1_trained.bin");

    std::string last_err;
    for (const auto& candidate : candidate_paths) {
        std::ifstream probe(candidate, std::ios::binary);
        if (probe.good()) {
            probe.close();
            if (load_r2d2_v1_binary_checkpoint(candidate, out_weights, &last_err)) {
                return true;
            }
        }
    }
    if (err_msg) {
        *err_msg = last_err.empty()
                       ? "Could not locate checkpoints/r2d2_v1_trained.bin"
                       : last_err;
    }
    return false;
}

}  // namespace deployment
}  // namespace avid
