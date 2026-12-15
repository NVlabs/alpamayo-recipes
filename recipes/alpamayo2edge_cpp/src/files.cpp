// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "files.h"

#include <fcntl.h>
#include <locale.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include "util.h"

namespace a2e {

// ---------------------------------------------------------------------------------------------------------- JSON

namespace {

// A cached "C" locale for locale-independent JSON number parsing via strtod_l, without touching the process locale.
struct CLocale {
    locale_t handle = nullptr;
    CLocale() : handle(newlocale(LC_NUMERIC_MASK, "C", nullptr)) {}
    ~CLocale() {
        if (handle) freelocale(handle);
    }
};

locale_t c_locale() {
    static const CLocale loc;
    if (!loc.handle) fail("JSON: failed to initialize C locale");
    return loc.handle;
}

constexpr int kMaxJsonDepth = 64;

bool is_digit(char c) { return c >= '0' && c <= '9'; }

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Validate RFC 8259 number syntax: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
bool valid_json_number(const std::string& s, bool& plain_uint) {
    plain_uint = false;
    size_t i = 0, n = s.size();
    if (i >= n) return false;
    const bool neg = (s[i] == '-');
    if (neg) i++;
    if (i >= n) return false;
    if (s[i] == '0') {
        i++;
        if (i < n && is_digit(s[i])) return false;                      // no leading zeros like 01
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < n && is_digit(s[i])) i++;
    } else {
        return false;
    }
    if (i == n) {
        plain_uint = !neg;
        return true;
    }
    if (s[i] == '.') {
        i++;
        if (i >= n || !is_digit(s[i])) return false;                    // fractional part needs >= 1 digit
        while (i < n && is_digit(s[i])) i++;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < n && (s[i] == '+' || s[i] == '-')) i++;
        if (i >= n || !is_digit(s[i])) return false;                    // exponent needs >= 1 digit
        while (i < n && is_digit(s[i])) i++;
    }
    return i == n;
}

struct Parser {
    const char* p;
    const char* end;

    void space() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) p++;
    }
    char peek() {
        space();
        if (p >= end) fail("JSON: unexpected end");
        return *p;
    }
    void expect(char c) {
        if (peek() != c) fail("JSON: expected '%c', found '%c'", c, *p);
        p++;
    }
    std::string string() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            const unsigned char ch = static_cast<unsigned char>(*p);
            if (ch < 0x20u) fail("JSON: unescaped control character in string");
            if (*p != '\\') { out += *p++; continue; }
            if (++p >= end) fail("JSON: unterminated escape in string");
            switch (*p++) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {                                            // \uXXXX as UTF-8 (no surrogate pairs: not used here)
                    if (end - p < 4) fail("JSON: bad \\u escape");
                    unsigned code = 0;
                    for (int k = 0; k < 4; k++) {
                        const int d = hex_digit(p[k]);
                        if (d < 0) fail("JSON: bad \\u escape");
                        code = (code << 4) | unsigned(d);
                    }
                    p += 4;
                    if (code < 0x80) out += char(code);
                    else if (code < 0x800) { out += char(0xc0 | code >> 6); out += char(0x80 | (code & 0x3f)); }
                    else { out += char(0xe0 | code >> 12); out += char(0x80 | ((code >> 6) & 0x3f)); out += char(0x80 | (code & 0x3f)); }
                    break;
                }
                default: fail("JSON: invalid escape '\\%c'", p[-1]);
            }
        }
        if (p >= end) fail("JSON: unterminated string");
        p++;
        return out;
    }
    Json value(int depth = 0) {
        if (depth > kMaxJsonDepth) fail("JSON: nesting depth exceeds %d", kMaxJsonDepth);
        Json v;
        const char c = peek();
        if (c == '{') {
            v.kind = Json::Object;
            p++;
            if (peek() == '}') { p++; return v; }
            while (true) {
                std::string key = string();
                expect(':');
                v.members.emplace_back(std::move(key), value(depth + 1));
                if (peek() == ',') { p++; continue; }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            v.kind = Json::Array;
            p++;
            if (peek() == ']') { p++; return v; }
            while (true) {
                v.items.push_back(value(depth + 1));
                if (peek() == ',') { p++; continue; }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.kind = Json::String;
            v.text = string();
            return v;
        }
        if (end - p >= 4 && !strncmp(p, "true", 4)) { p += 4; v.kind = Json::Bool; v.number = 1; return v; }
        if (end - p >= 5 && !strncmp(p, "false", 5)) { p += 5; v.kind = Json::Bool; return v; }
        if (end - p >= 4 && !strncmp(p, "null", 4)) { p += 4; return v; }
        if (c != '-' && !is_digit(c)) fail("JSON: unexpected character '%c'", c);
        const char* last = p;
        while (last < end && !strchr(",]} \n\t\r", *last)) last++;
        const std::string number(p, last);
        bool plain_uint = false;
        if (!valid_json_number(number, plain_uint)) fail("JSON: invalid number \"%s\"", number.c_str());
        char* stop = nullptr;
        v.kind = Json::Number;
        v.number = strtod_l(number.c_str(), &stop, c_locale());        // locale-independent, correctly rounded
        if (stop != number.c_str() + number.size() || !std::isfinite(v.number))
            fail("JSON: invalid number \"%s\"", number.c_str());
        if (plain_uint) {
            errno = 0;
            char* ustop = nullptr;
            const unsigned long long parsed = strtoull(number.c_str(), &ustop, 10);
            if (errno == 0 && ustop == number.c_str() + number.size()) {
                v.is_uint = true;
                v.uint_value = static_cast<uint64_t>(parsed);
            }
        }
        p = last;
        return v;
    }
};

}   // namespace

Json Json::parse(const char* begin, const char* end) {
    Parser parser{begin, end};
    Json value = parser.value();
    parser.space();                                                    // white space may follow the value, nothing else
    if (parser.p != end) fail("JSON: unexpected character '%c' after the value", *parser.p);
    return value;
}

Json Json::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) fail("cannot open %s", path.c_str());
    std::stringstream text;
    text << file.rdbuf();
    const std::string s = text.str();
    return parse(s.data(), s.data() + s.size());
}

const Json* Json::find(const std::string& key) const {
    if (kind != Object) return nullptr;
    for (const auto& member : members)
        if (member.first == key) return &member.second;
    return nullptr;
}

const Json& Json::at(const std::string& key) const {
    const Json* found = find(key);
    if (!found) fail("JSON: no member \"%s\"", key.c_str());
    return *found;
}

const Json& Json::at(size_t index) const {
    if (kind != Array || index >= items.size()) fail("JSON: no item %zu", index);
    return items[index];
}

// ---------------------------------------------------------------------------------------------------- safetensors

namespace {

// Bytes of one element of a safetensors dtype, 0 for a dtype this reader does not know.
size_t dtype_bytes(const std::string& dtype) {
    static const std::map<std::string, size_t> bytes = {
        {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"F8_E5M2", 1}, {"F8_E4M3", 1}, {"I16", 2}, {"U16", 2}, {"F16", 2}, {"BF16", 2},
        {"I32", 4}, {"U32", 4}, {"F32", 4}, {"I64", 8}, {"U64", 8}, {"F64", 8}};
    const auto found = bytes.find(dtype);
    return found == bytes.end() ? 0 : found->second;
}

}   // namespace

int64_t Tensor::count() const {
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    return n;
}

// The format: an 8-byte little-endian header length, a JSON header {name: {dtype, shape, data_offsets}}, the bytes.
SafeTensors::SafeTensors(const std::string& path) : path_(path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open %s", path.c_str());
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        fail("cannot read the size of %s", path.c_str());
    }
    size_ = size_t(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        fail("cannot map %s", path.c_str());
    }
    try {
        read_header();
    } catch (...) {
        munmap(map_, size_);                                           // no destructor runs for a constructor that throws
        map_ = nullptr;
        throw;
    }
}

void SafeTensors::read_header() {
    const uint8_t* base = static_cast<const uint8_t*>(map_);
    uint64_t header = 0;
    if (size_ < 8 || (memcpy(&header, base, 8), header > size_ - 8)) fail("%s is not a safetensors file", path_.c_str());
    const Json json = Json::parse(reinterpret_cast<const char*>(base) + 8, reinterpret_cast<const char*>(base) + 8 + header);
    if (json.kind != Json::Object) fail("%s: header must be a JSON object", path_.c_str());
    const uint8_t* data = base + 8 + header;
    const size_t room = size_ - 8 - size_t(header);
    std::vector<std::pair<size_t, size_t>> ranges;
    for (const auto& [name, entry] : json.members) {
        if (name == "__metadata__") continue;
        if (entry.kind != Json::Object) fail("%s: tensor %s entry must be an object", path_.c_str(), name.c_str());
        Tensor t;
        const Json& dtype = entry.at("dtype");
        if (dtype.kind != Json::String) fail("%s: tensor %s dtype must be a string", path_.c_str(), name.c_str());
        t.dtype = dtype.text;
        const size_t width = dtype_bytes(t.dtype);
        if (!width) fail("%s: tensor %s has the unknown dtype %s", path_.c_str(), name.c_str(), t.dtype.c_str());
        // Dimensions and offsets must be exact non-negative integers from the JSON source token (never rounded floats).
        auto exact_uint = [](const Json& v, uint64_t& out) {
            if (v.kind != Json::Number || !v.is_uint) return false;
            out = v.uint_value;
            return true;
        };
        const Json& shape = entry.at("shape");
        if (shape.kind != Json::Array) fail("%s: tensor %s shape must be an array", path_.c_str(), name.c_str());
        bool has_zero = false;
        for (const Json& s : shape.items) {
            uint64_t dim = 0;
            if (!exact_uint(s, dim) || dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                fail("%s: tensor %s has a bad shape", path_.c_str(), name.c_str());
            if (dim == 0) has_zero = true;
            t.shape.push_back(static_cast<int64_t>(dim));
        }
        size_t expected_bytes = 0;
        if (!has_zero) {
            size_t count = 1;
            for (int64_t dim : t.shape) {
                const size_t d = static_cast<size_t>(dim);
                if (d > room / count) fail("%s: tensor %s shape overflows file payload", path_.c_str(), name.c_str());
                count *= d;
            }
            if (count > room / width) fail("%s: tensor %s byte size overflows file payload", path_.c_str(), name.c_str());
            expected_bytes = count * width;
        }
        const Json& offsets = entry.at("data_offsets");
        if (offsets.kind != Json::Array || offsets.items.size() != 2)
            fail("%s: tensor %s data_offsets must be a 2-element array", path_.c_str(), name.c_str());
        uint64_t from = 0, to = 0;
        if (!(exact_uint(offsets.at(0), from) && exact_uint(offsets.at(1), to) && to >= from && to <= uint64_t(room)))
            fail("%s: tensor %s lies outside the file", path_.c_str(), name.c_str());
        const size_t first = static_cast<size_t>(from), last = static_cast<size_t>(to);
        // A tensor's bytes are exactly its elements: a short range would let a reader run into the next tensor.
        if (last - first != expected_bytes)
            fail("%s: tensor %s holds %zu bytes, its dtype and shape take %zu", path_.c_str(), name.c_str(), last - first, expected_bytes);
        t.data = data + first;
        t.bytes = last - first;
        if (last > first) ranges.emplace_back(first, last);
        if (!tensors_.emplace(name, std::move(t)).second)
            fail("%s: duplicate tensor \"%s\"", path_.c_str(), name.c_str());
    }
    // Nonempty tensor ranges must partition the data payload without overlaps or gaps.
    std::sort(ranges.begin(), ranges.end());
    size_t cursor = 0;
    for (const auto& [first, last] : ranges) {
        if (first != cursor)
            fail("%s: tensor data ranges overlap or leave a gap at byte %zu", path_.c_str(), cursor);
        cursor = last;
    }
    if (cursor != room)
        fail("%s: tensor data ranges cover %zu of %zu payload bytes", path_.c_str(), cursor, room);
}

SafeTensors::~SafeTensors() {
    if (map_) munmap(map_, size_);
}

const Tensor& SafeTensors::operator[](const std::string& name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) fail("%s has no tensor \"%s\"", path_.c_str(), name.c_str());
    return found->second;
}

const Tensor& SafeTensors::get(const std::string& name, const char* dtype) const {
    const Tensor& t = (*this)[name];
    if (t.dtype != dtype) fail("%s: \"%s\" is %s, expected %s", path_.c_str(), name.c_str(), t.dtype.c_str(), dtype);
    return t;
}

const Tensor& SafeTensors::get(const std::string& name, const char* dtype, const std::vector<int64_t>& shape) const {
    const Tensor& t = get(name, dtype);
    if (t.shape != shape) {
        auto text = [](auto first, auto last) {
            std::string s = "[";
            for (auto i = first; i != last; ++i) s += (i == first ? "" : ", ") + std::to_string(*i);
            return s + "]";
        };
        fail("%s: \"%s\" has the shape %s, the engine reads %s", path_.c_str(), name.c_str(), text(t.shape.begin(), t.shape.end()).c_str(),
             text(shape.begin(), shape.end()).c_str());
    }
    return t;
}

double SafeTensors::scalar(const std::string& name) const {
    const Tensor& t = (*this)[name];
    if (t.count() != 1) fail("%s: \"%s\" is not a scalar", path_.c_str(), name.c_str());
    if (t.dtype == "F32") { float v; memcpy(&v, t.data, 4); return v; }
    if (t.dtype == "F64") { double v; memcpy(&v, t.data, 8); return v; }
    fail("%s: scalar \"%s\" is %s", path_.c_str(), name.c_str(), t.dtype.c_str());
}

int SafeTensors::layers() const {
    int most = -1;
    for (const auto& [name, tensor] : tensors_) {
        if (name.rfind("layers.", 0) != 0) continue;
        const char* s = name.c_str() + 7;
        char* end = nullptr;
        errno = 0;
        const long idx = strtol(s, &end, 10);
        if (end == s || (*end != '.' && *end != '\0') || errno == ERANGE || idx < 0 || idx >= INT_MAX)
            fail("%s: invalid layer index in tensor \"%s\"", path_.c_str(), name.c_str());
        most = std::max(most, int(idx));
    }
    return most + 1;
}

}   // namespace a2e
