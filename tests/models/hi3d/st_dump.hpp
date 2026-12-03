// Hi3D tests: minimal safetensors reader for the PyTorch probe dumps (F32 / F16 / I32 /
// I64 tensors, read whole into host vectors). Test-only; the model code uses
// models::wan22::TensorFile.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "src/models/wan22/tensor_file.hpp"

namespace hi3d_test {

struct StTensor {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t begin = 0, end = 0;
    std::int64_t numel() const {
        std::int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

class StFile {
public:
    bool Open(const std::filesystem::path& path, std::string* error) {
        in_.open(path, std::ios::binary);
        if (!in_) {
            *error = "cannot open " + path.string();
            return false;
        }
        std::uint64_t n = 0;
        in_.read(reinterpret_cast<char*>(&n), 8);
        std::string h(n, '\0');
        in_.read(h.data(), static_cast<std::streamsize>(n));
        base_ = 8 + n;
        pos_ = 0;
        text_ = std::move(h);
        if (!ParseTop()) {
            *error = "bad safetensors header in " + path.string();
            return false;
        }
        return true;
    }
    bool Has(const std::string& name) const { return tensors_.count(name) != 0; }
    const StTensor& Info(const std::string& name) const { return tensors_.at(name); }
    std::vector<float> Floats(const std::string& name) {
        const StTensor& t = tensors_.at(name);
        std::vector<char> raw = Raw(t);
        std::vector<float> out(static_cast<std::size_t>(t.numel()));
        if (t.dtype == "F32") std::memcpy(out.data(), raw.data(), out.size() * 4);
        else if (t.dtype == "F16")
            for (std::size_t i = 0; i < out.size(); ++i) {
                std::uint16_t h;
                std::memcpy(&h, raw.data() + 2 * i, 2);
                out[i] = gufo::models::wan22::HalfBitsToFloat(h);
            }
        return out;
    }
    std::vector<std::int64_t> Ints(const std::string& name) {
        const StTensor& t = tensors_.at(name);
        std::vector<char> raw = Raw(t);
        std::vector<std::int64_t> out(static_cast<std::size_t>(t.numel()));
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (t.dtype == "I64") std::memcpy(&out[i], raw.data() + 8 * i, 8);
            else {
                std::int32_t v;
                std::memcpy(&v, raw.data() + 4 * i, 4);
                out[i] = v;
            }
        }
        return out;
    }

private:
    std::vector<char> Raw(const StTensor& t) {
        std::vector<char> raw(t.end - t.begin);
        in_.seekg(static_cast<std::streamoff>(base_ + t.begin));
        in_.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        return raw;
    }
    void Ws() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\n' || text_[pos_] == '\r' || text_[pos_] == '\t')) ++pos_;
    }
    bool Str(std::string* s) {
        Ws();
        if (pos_ >= text_.size() || text_[pos_] != '"') return false;
        ++pos_;
        s->clear();
        while (pos_ < text_.size() && text_[pos_] != '"') {
            if (text_[pos_] == 92) ++pos_;   // backslash escape
            s->push_back(text_[pos_++]);
        }
        ++pos_;
        return true;
    }
    bool Num(std::int64_t* v) {
        Ws();
        std::size_t used = 0;
        *v = std::stoll(text_.substr(pos_, 24), &used);
        pos_ += used;
        return used > 0;
    }
    bool IntList(std::vector<std::int64_t>* out) {
        Ws();
        if (text_[pos_] != '[') return false;
        ++pos_;
        Ws();
        if (text_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            std::int64_t v;
            if (!Num(&v)) return false;
            out->push_back(v);
            Ws();
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
    }
    bool SkipValue() {
        Ws();
        if (text_[pos_] == '"') {
            std::string s;
            return Str(&s);
        }
        if (text_[pos_] == '{') {
            int depth = 0;
            do {
                if (text_[pos_] == '{') ++depth;
                if (text_[pos_] == '}') --depth;
                ++pos_;
            } while (depth > 0 && pos_ < text_.size());
            return true;
        }
        while (pos_ < text_.size() && text_[pos_] != ',' && text_[pos_] != '}') ++pos_;
        return true;
    }
    bool ParseTop() {
        Ws();
        if (text_[pos_] != '{') return false;
        ++pos_;
        while (true) {
            Ws();
            if (text_[pos_] == '}') return true;
            std::string name;
            if (!Str(&name)) return false;
            Ws();
            if (text_[pos_++] != ':') return false;
            if (name == "__metadata__") {
                SkipValue();
            } else {
                Ws();
                if (text_[pos_++] != '{') return false;
                StTensor t;
                while (true) {
                    std::string key;
                    if (!Str(&key)) return false;
                    Ws();
                    ++pos_;   // ':'
                    if (key == "dtype") {
                        if (!Str(&t.dtype)) return false;
                    } else if (key == "shape") {
                        if (!IntList(&t.shape)) return false;
                    } else if (key == "data_offsets") {
                        std::vector<std::int64_t> o;
                        if (!IntList(&o) || o.size() != 2) return false;
                        t.begin = static_cast<std::uint64_t>(o[0]);
                        t.end = static_cast<std::uint64_t>(o[1]);
                    } else {
                        SkipValue();
                    }
                    Ws();
                    if (text_[pos_] == ',') {
                        ++pos_;
                        continue;
                    }
                    if (text_[pos_] == '}') {
                        ++pos_;
                        break;
                    }
                    return false;
                }
                tensors_[name] = t;
            }
            Ws();
            if (text_[pos_] == ',') ++pos_;
        }
    }

    std::ifstream in_;
    std::string text_;
    std::size_t pos_ = 0;
    std::uint64_t base_ = 0;
    std::map<std::string, StTensor> tensors_;
};

}  // namespace hi3d_test
