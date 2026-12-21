// MiniMax H3 latent upscaler: checkpoint loader, conditioning and the FP32
// CPU forward (see latent_upscaler.hpp).
// Written with AI assistance (Claude Code).
#include "src/models/minimax_h3/latent_upscaler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <map>
#include <utility>

#include "src/models/minimax_h3/json.hpp"

namespace gufo::minimax_h3 {

const std::array<float, kLatentUpscalerLatentChannels> kLatentUpscalerMean = {
    0.858090341091156F,    -0.9606591463088989F,  1.0661640167236328F,
    -0.5090325474739075F,  -0.2727581858634949F,  -1.3675414323806763F,
    -0.2553254961967468F,  -0.26907554268836975F, -0.5376840829849243F,
    -0.0464097298681736F,  0.6657370328903198F,   0.19690127670764923F,
    -0.5460608005523682F,  -0.4035342037677765F,  -0.23683024942874908F,
    0.25928452610969543F,  -0.30133944749832153F, 0.211341992020607F,
    -1.1206848621368408F,  0.3581933379173279F,   -0.04225143790245056F,
    0.2604829967021942F,   0.22864092886447906F,  0.7056031823158264F};
const std::array<float, kLatentUpscalerLatentChannels> kLatentUpscalerStd = {
    1.2223774194717407F,  1.2767263650894165F,  1.6831774711608887F,
    1.7549455165863037F,  1.5636216402053833F,  2.194143533706665F,
    0.9653137922286987F,  1.0569885969161987F,  0.841948926448822F,
    0.7729952931404114F,  1.8955937623977661F,  0.946841835975647F,
    0.7996809482574463F,  0.44988900423049927F, 0.7197399735450745F,
    0.6936293244361877F,  2.961095094680786F,   2.7694199085235596F,
    3.0496184825897217F,  2.1088054180145264F,  3.276226282119751F,
    3.1627357006073F,     2.2816812992095947F,  2.6127843856811523F};

namespace {

constexpr std::uint64_t kMaximumHeaderBytes = 16ULL << 20U;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

float HalfToFloat(std::uint16_t half) {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
  const std::uint32_t exponent = (half >> 10U) & 0x1FU;
  const std::uint32_t mantissa = half & 0x3FFU;
  if (exponent == 0) {
    const float value = std::ldexp(static_cast<float>(mantissa), -24);
    return sign != 0 ? -value : value;
  }
  if (exponent == 31) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13U));
  }
  return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) |
                              (mantissa << 13U));
}

struct HeaderTensor {
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t begin{0};
  std::uint64_t end{0};
};

using HeaderMap = std::map<std::string, HeaderTensor, std::less<>>;

bool ReadHeader(const std::filesystem::path& path, HeaderMap* tensors,
                std::uint64_t* payload, std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    SetError(error, "cannot open H3 latent upscaler " + path.string());
    return false;
  }
  unsigned char length_bytes[8] = {};
  input.read(reinterpret_cast<char*>(length_bytes), 8);
  std::uint64_t header_bytes = 0;
  for (int index = 7; index >= 0; --index) {
    header_bytes = (header_bytes << 8U) | length_bytes[index];
  }
  if (input.gcount() != 8 || header_bytes == 0 ||
      header_bytes > kMaximumHeaderBytes) {
    SetError(error,
             "H3 latent upscaler is not a safetensors file: " + path.string());
    return false;
  }
  std::string header(static_cast<std::size_t>(header_bytes), '\0');
  input.read(header.data(), static_cast<std::streamsize>(header_bytes));
  if (static_cast<std::uint64_t>(input.gcount()) != header_bytes) {
    SetError(error, "H3 latent upscaler header is truncated");
    return false;
  }
  *payload = 8U + header_bytes;
  try {
    const json::Value root = json::Parse(header);
    for (const auto& [key, value] : root.AsObject()) {
      if (key == "__metadata__") {
        continue;
      }
      const json::Value* dtype = value.Find("dtype");
      const json::Value* shape = value.Find("shape");
      const json::Value* offsets = value.Find("data_offsets");
      if (dtype == nullptr || shape == nullptr || offsets == nullptr ||
          offsets->AsArray().size() != 2) {
        throw json::Error("incomplete tensor entry " + key);
      }
      HeaderTensor tensor;
      tensor.dtype = dtype->AsString();
      for (const json::Value& dimension : shape->AsArray()) {
        tensor.shape.push_back(dimension.AsUint64());
      }
      tensor.begin = offsets->AsArray()[0].AsUint64();
      tensor.end = offsets->AsArray()[1].AsUint64();
      std::string name = key;
      if (name.starts_with("upscaler.")) {
        name.erase(0, 9);
      }
      (*tensors)[name] = std::move(tensor);
    }
  } catch (const std::exception& exception) {
    SetError(error,
             std::string("H3 latent upscaler header: ") + exception.what());
    return false;
  }
  return true;
}

std::size_t DtypeBytes(std::string_view dtype) {
  if (dtype == "F32") {
    return 4;
  }
  if (dtype == "F16" || dtype == "BF16") {
    return 2;
  }
  return 0;
}

// Config from the tensor shapes; the layout check is the visitor's.
bool DetectConfig(const HeaderMap& t, LatentUpscalerConfig* config,
                  std::string* error) {
  const auto find = [&](std::string_view name) -> const HeaderTensor* {
    const auto it = t.find(name);
    return it == t.end() ? nullptr : &it->second;
  };
  const HeaderTensor* conv_in = find("resizer.conv_in.weight");
  const HeaderTensor* embed = find("resizer.embed.linear.0.weight");
  const HeaderTensor* dw = find("temporal_blocks.0.dwconv.weight");
  if (conv_in == nullptr || embed == nullptr || dw == nullptr ||
      conv_in->shape.size() != 4 || embed->shape.size() != 2 ||
      dw->shape.size() != 5) {
    for (const auto& [name, tensor] : t) {
      if (name.starts_with("conv_in.") || name.starts_with("in_blocks.")) {
        SetError(error,
                 "H3 latent upscaler: this is the 3D release "
                 "(LatentResizer3D); use minimax_h3_latent_upscaler_2d_conv_v1");
        return false;
      }
    }
    SetError(error, "H3 latent upscaler: not a 2D LatentResizer checkpoint");
    return false;
  }
  if (embed->shape[1] != kLatentUpscalerEmbedInput) {
    SetError(error,
             "H3 latent upscaler: checkpoint has no sharpness-tier embedding "
             "(expected the 2d_conv_v1 release)");
    return false;
  }
  if (conv_in->shape[1] != kLatentUpscalerLatentChannels) {
    SetError(error,
             "H3 latent upscaler: CoordConv and other input layouts are not "
             "supported");
    return false;
  }
  config->channels = static_cast<int>(conv_in->shape[0]);
  config->embed_dim = static_cast<int>(embed->shape[0]);
  config->temporal_kernel = static_cast<int>(dw->shape[2]);
  int in_blocks = 0;
  int out_blocks = 0;
  for (const auto& [name, tensor] : t) {
    if (name.starts_with("resizer.in_blocks.")) {
      in_blocks = std::max(in_blocks, std::atoi(name.c_str() + 18) + 1);
    } else if (name.starts_with("resizer.out_blocks.")) {
      out_blocks = std::max(out_blocks, std::atoi(name.c_str() + 19) + 1);
    }
  }
  config->in_blocks = in_blocks;
  config->out_blocks = out_blocks;
  if (config->channels % 64 != 0 || config->embed_dim < 1 || in_blocks < 1 ||
      out_blocks < 1 || in_blocks > 64 || out_blocks > 64 ||
      config->temporal_kernel < 1 || config->temporal_kernel % 2 == 0 ||
      config->temporal_kernel > 15) {
    SetError(error, "H3 latent upscaler: unsupported dimensions");
    return false;
  }
  return true;
}

bool OpenCheckpoint(const std::filesystem::path& path, HeaderMap* tensors,
                    std::uint64_t* payload, LatentUpscalerWeights* weights,
                    std::string* error) {
  if (!ReadHeader(path, tensors, payload, error) ||
      !DetectConfig(*tensors, &weights->config, error)) {
    return false;
  }
  std::vector<std::string> expected;
  std::string failure;
  const bool ok = VisitLatentUpscalerTensors(
      weights, [&](std::string_view name, std::span<const std::uint64_t> shape,
                   std::vector<float>*) {
        expected.emplace_back(name);
        const auto it = tensors->find(name);
        if (it == tensors->end()) {
          failure = "missing tensor " + std::string(name);
          return false;
        }
        const HeaderTensor& tensor = it->second;
        std::uint64_t elements = 1;
        for (const std::uint64_t dimension : shape) {
          elements *= dimension;
        }
        if (!std::equal(shape.begin(), shape.end(), tensor.shape.begin(),
                        tensor.shape.end()) ||
            DtypeBytes(tensor.dtype) == 0 || tensor.end < tensor.begin ||
            tensor.end - tensor.begin != elements * DtypeBytes(tensor.dtype)) {
          failure = "unexpected shape or dtype of " + std::string(name);
          return false;
        }
        return true;
      });
  if (!ok) {
    SetError(error, "H3 latent upscaler: " + failure);
    return false;
  }
  for (const auto& [name, tensor] : *tensors) {
    if (std::find(expected.begin(), expected.end(), name) == expected.end()) {
      SetError(error,
               "H3 latent upscaler: unsupported extra tensor " + name +
                   " (SE, large-kernel and PixelShuffle variants are not "
                   "supported)");
      return false;
    }
  }
  return true;
}

float Silu(float value) { return value / (1.0F + std::exp(-value)); }

void Linear(std::span<const float> input, const std::vector<float>& weight,
            const std::vector<float>& bias, std::vector<float>* output) {
  const std::size_t rows = bias.size();
  const std::size_t columns = input.size();
  output->assign(rows, 0.0F);
  for (std::size_t row = 0; row < rows; ++row) {
    double sum = bias[row];
    for (std::size_t column = 0; column < columns; ++column) {
      sum += static_cast<double>(weight[row * columns + column]) *
             input[column];
    }
    (*output)[row] = static_cast<float>(sum);
  }
}

// Activations: [frames][height][width][channels] FP32.
struct Tensor {
  int frames{0};
  int height{0};
  int width{0};
  int channels{0};
  std::vector<float> data;
  [[nodiscard]] std::size_t pixels() const {
    return static_cast<std::size_t>(height) * width;
  }
  float* at(int frame, int y, int x) {
    return data.data() +
           ((static_cast<std::size_t>(frame) * height + y) * width + x) *
               channels;
  }
  [[nodiscard]] const float* at(int frame, int y, int x) const {
    return data.data() +
           ((static_cast<std::size_t>(frame) * height + y) * width + x) *
               channels;
  }
};

Tensor MakeTensor(int frames, int height, int width, int channels) {
  Tensor tensor{frames, height, width, channels, {}};
  tensor.data.assign(
      static_cast<std::size_t>(frames) * height * width * channels, 0.0F);
  return tensor;
}

// GroupNorm per frame (PyTorch: biased variance), y = x_hat * w + b, SiLU.
Tensor GroupNormSilu(const Tensor& x, std::span<const float> weight,
                     std::span<const float> bias) {
  Tensor y = MakeTensor(x.frames, x.height, x.width, x.channels);
  const int per_group = x.channels / kLatentUpscalerGroups;
  const std::size_t pixels = x.pixels();
  for (int frame = 0; frame < x.frames; ++frame) {
    const float* source = x.at(frame, 0, 0);
    float* target = y.at(frame, 0, 0);
    for (int group = 0; group < kLatentUpscalerGroups; ++group) {
      double sum = 0.0;
      double squares = 0.0;
      for (std::size_t p = 0; p < pixels; ++p) {
        for (int c = 0; c < per_group; ++c) {
          const double v = source[p * x.channels + group * per_group + c];
          sum += v;
          squares += v * v;
        }
      }
      const double count = static_cast<double>(pixels) * per_group;
      const double mean = sum / count;
      const double variance = std::max(squares / count - mean * mean, 0.0);
      const float rstd = static_cast<float>(
          1.0 / std::sqrt(variance + kLatentUpscalerEpsilon));
      for (std::size_t p = 0; p < pixels; ++p) {
        for (int c = 0; c < per_group; ++c) {
          const int channel = group * per_group + c;
          const std::size_t index = p * x.channels + channel;
          const float v = (source[index] - static_cast<float>(mean)) * rstd *
                              weight[channel] +
                          bias[channel];
          target[index] = Silu(v);
        }
      }
    }
  }
  return y;
}

// 3x3 convolution, zero padding 1, per frame. weight [out][in][3][3].
Tensor Conv3x3(const Tensor& x, const std::vector<float>& weight,
               const std::vector<float>& bias) {
  const int out_channels = static_cast<int>(bias.size());
  const int in_channels = x.channels;
  // [tap][in][out] for a contiguous inner loop over out.
  std::vector<float> packed(static_cast<std::size_t>(9) * in_channels *
                            out_channels);
  for (int o = 0; o < out_channels; ++o) {
    for (int i = 0; i < in_channels; ++i) {
      for (int tap = 0; tap < 9; ++tap) {
        packed[(static_cast<std::size_t>(tap) * in_channels + i) *
                   out_channels +
               o] =
            weight[(static_cast<std::size_t>(o) * in_channels + i) * 9 + tap];
      }
    }
  }
  Tensor y = MakeTensor(x.frames, x.height, x.width, out_channels);
  std::vector<float> acc(static_cast<std::size_t>(out_channels));
  for (int frame = 0; frame < x.frames; ++frame) {
    for (int oy = 0; oy < x.height; ++oy) {
      for (int ox = 0; ox < x.width; ++ox) {
        std::copy(bias.begin(), bias.end(), acc.begin());
        for (int tap = 0; tap < 9; ++tap) {
          const int iy = oy + tap / 3 - 1;
          const int ix = ox + tap % 3 - 1;
          if (iy < 0 || iy >= x.height || ix < 0 || ix >= x.width) {
            continue;
          }
          const float* source = x.at(frame, iy, ix);
          const float* w = packed.data() +
                           static_cast<std::size_t>(tap) * in_channels *
                               out_channels;
          for (int i = 0; i < in_channels; ++i) {
            const float v = source[i];
            const float* row = w + static_cast<std::size_t>(i) * out_channels;
            for (int o = 0; o < out_channels; ++o) {
              acc[static_cast<std::size_t>(o)] += v * row[o];
            }
          }
        }
        std::copy(acc.begin(), acc.end(), y.at(frame, oy, ox));
      }
    }
  }
  return y;
}

void AddInPlace(Tensor* x, const Tensor& delta) {
  for (std::size_t index = 0; index < x->data.size(); ++index) {
    x->data[index] += delta.data[index];
  }
}

void ResBlock(const LatentUpscalerResBlock& block,
              std::span<const float> modulation, Tensor* x) {
  const Tensor a = GroupNormSilu(*x, block.norm1_weight, block.norm1_bias);
  const Tensor h = Conv3x3(a, block.conv1_weight, block.conv1_bias);
  const std::size_t channels = static_cast<std::size_t>(x->channels);
  const Tensor b = GroupNormSilu(h, modulation.subspan(0, channels),
                                 modulation.subspan(channels, channels));
  AddInPlace(x, Conv3x3(b, block.conv2_weight, block.conv2_bias));
}

void TemporalBlock(const LatentUpscalerTemporalBlock& block, int kernel,
                   Tensor* x) {
  const Tensor a = GroupNormSilu(*x, block.norm_weight, block.norm_bias);
  const int channels = x->channels;
  const std::size_t pixels = x->pixels();
  Tensor d = MakeTensor(x->frames, x->height, x->width, channels);
  const int half = kernel / 2;
  for (int frame = 0; frame < x->frames; ++frame) {
    for (std::size_t p = 0; p < pixels; ++p) {
      float* target =
          d.data.data() + (static_cast<std::size_t>(frame) * pixels + p) *
                              channels;
      for (int c = 0; c < channels; ++c) {
        float sum = block.dw_bias[static_cast<std::size_t>(c)];
        for (int k = 0; k < kernel; ++k) {
          const int source_frame = frame + k - half;
          if (source_frame < 0 || source_frame >= x->frames) {
            continue;
          }
          sum += block.dw_weight[static_cast<std::size_t>(c) * kernel + k] *
                 a.data[(static_cast<std::size_t>(source_frame) * pixels + p) *
                            channels +
                        c];
        }
        target[c] = sum;
      }
    }
  }
  // Pointwise conv [out][in], added to x.
  std::vector<float> packed(static_cast<std::size_t>(channels) * channels);
  for (int o = 0; o < channels; ++o) {
    for (int i = 0; i < channels; ++i) {
      packed[static_cast<std::size_t>(i) * channels + o] =
          block.pw_weight[static_cast<std::size_t>(o) * channels + i];
    }
  }
  std::vector<float> acc(static_cast<std::size_t>(channels));
  const std::size_t total = static_cast<std::size_t>(x->frames) * pixels;
  for (std::size_t p = 0; p < total; ++p) {
    const float* source = d.data.data() + p * channels;
    std::copy(block.pw_bias.begin(), block.pw_bias.end(), acc.begin());
    for (int i = 0; i < channels; ++i) {
      const float v = source[i];
      const float* row = packed.data() + static_cast<std::size_t>(i) * channels;
      for (int o = 0; o < channels; ++o) {
        acc[static_cast<std::size_t>(o)] += v * row[o];
      }
    }
    float* target = x->data.data() + p * channels;
    for (int o = 0; o < channels; ++o) {
      target[o] += acc[static_cast<std::size_t>(o)];
    }
  }
}

Tensor Bilinear(const Tensor& x, int target_height, int target_width) {
  const BilinearAxis ys = ResolveBilinearAxis(x.height, target_height);
  const BilinearAxis xs = ResolveBilinearAxis(x.width, target_width);
  Tensor y = MakeTensor(x.frames, target_height, target_width, x.channels);
  for (int frame = 0; frame < x.frames; ++frame) {
    for (int oy = 0; oy < target_height; ++oy) {
      const float ly = ys.lambda[static_cast<std::size_t>(oy)];
      for (int ox = 0; ox < target_width; ++ox) {
        const float lx = xs.lambda[static_cast<std::size_t>(ox)];
        const float* a = x.at(frame, ys.i0[oy], xs.i0[ox]);
        const float* b = x.at(frame, ys.i0[oy], xs.i1[ox]);
        const float* c = x.at(frame, ys.i1[oy], xs.i0[ox]);
        const float* d = x.at(frame, ys.i1[oy], xs.i1[ox]);
        float* target = y.at(frame, oy, ox);
        for (int k = 0; k < x.channels; ++k) {
          target[k] = (1.0F - ly) * ((1.0F - lx) * a[k] + lx * b[k]) +
                      ly * ((1.0F - lx) * c[k] + lx * d[k]);
        }
      }
    }
  }
  return y;
}

void AppendFourier(float value, std::vector<float>* output) {
  float frequency = 1.0F;
  const std::size_t base = output->size();
  output->resize(base + 2 * kLatentUpscalerFrequencies);
  for (int k = 0; k < kLatentUpscalerFrequencies; ++k) {
    const float phase = value * frequency;
    (*output)[base + k] = std::sin(phase);
    (*output)[base + kLatentUpscalerFrequencies + k] = std::cos(phase);
    frequency *= 2.0F;
  }
}

}  // namespace

bool VisitLatentUpscalerTensors(LatentUpscalerWeights* weights,
                                const LatentUpscalerTensorVisitor& visit) {
  const auto& config = weights->config;
  const std::uint64_t c = static_cast<std::uint64_t>(config.channels);
  const std::uint64_t e = static_cast<std::uint64_t>(config.embed_dim);
  const std::uint64_t l = kLatentUpscalerLatentChannels;
  const std::uint64_t k = static_cast<std::uint64_t>(config.temporal_kernel);
  weights->in_blocks.resize(static_cast<std::size_t>(config.in_blocks));
  weights->out_blocks.resize(static_cast<std::size_t>(config.out_blocks));
  const auto one = [&](const std::string& name,
                       std::initializer_list<std::uint64_t> dims,
                       std::vector<float>* tensor) {
    const std::vector<std::uint64_t> shape(dims);
    std::uint64_t elements = 1;
    for (const std::uint64_t dimension : shape) {
      elements *= dimension;
    }
    tensor->resize(static_cast<std::size_t>(elements));
    return visit(name, shape, tensor);
  };
  if (!one("resizer.conv_in.weight", {c, l, 3, 3}, &weights->conv_in_weight) ||
      !one("resizer.conv_in.bias", {c}, &weights->conv_in_bias) ||
      !one("resizer.embed.linear.0.weight",
           {e, static_cast<std::uint64_t>(kLatentUpscalerEmbedInput)},
           &weights->embed0_weight) ||
      !one("resizer.embed.linear.0.bias", {e}, &weights->embed0_bias) ||
      !one("resizer.embed.linear.2.weight", {e, e}, &weights->embed2_weight) ||
      !one("resizer.embed.linear.2.bias", {e}, &weights->embed2_bias)) {
    return false;
  }
  const std::pair<const char*, std::vector<LatentUpscalerResBlock>*> halves[] =
      {{"in_blocks", &weights->in_blocks}, {"out_blocks", &weights->out_blocks}};
  for (const auto& [half, blocks] : halves) {
    for (std::size_t index = 0; index < blocks->size(); ++index) {
      LatentUpscalerResBlock& b = (*blocks)[index];
      const std::string p = std::string("resizer.") + half + "." +
                            std::to_string(index) + ".";
      if (!one(p + "in_layers.0.weight", {c}, &b.norm1_weight) ||
          !one(p + "in_layers.0.bias", {c}, &b.norm1_bias) ||
          !one(p + "in_layers.2.weight", {c, c, 3, 3}, &b.conv1_weight) ||
          !one(p + "in_layers.2.bias", {c}, &b.conv1_bias) ||
          !one(p + "emb_layers.1.weight", {2 * c, e}, &b.emb_weight) ||
          !one(p + "emb_layers.1.bias", {2 * c}, &b.emb_bias) ||
          !one(p + "out_norm.weight", {c}, &b.norm2_weight) ||
          !one(p + "out_norm.bias", {c}, &b.norm2_bias) ||
          !one(p + "out_layers.2.weight", {c, c, 3, 3}, &b.conv2_weight) ||
          !one(p + "out_layers.2.bias", {c}, &b.conv2_bias)) {
        return false;
      }
    }
  }
  for (std::size_t t = 0; t < 2; ++t) {
    LatentUpscalerTemporalBlock& b = weights->temporal[t];
    const std::string p = "temporal_blocks." + std::to_string(t) + ".";
    if (!one(p + "norm.weight", {c}, &b.norm_weight) ||
        !one(p + "norm.bias", {c}, &b.norm_bias) ||
        !one(p + "dwconv.weight", {c, 1, k, 1, 1}, &b.dw_weight) ||
        !one(p + "dwconv.bias", {c}, &b.dw_bias) ||
        !one(p + "pwconv.weight", {c, c, 1, 1, 1}, &b.pw_weight) ||
        !one(p + "pwconv.bias", {c}, &b.pw_bias)) {
      return false;
    }
  }
  return one("resizer.norm_out.weight", {c}, &weights->norm_out_weight) &&
         one("resizer.norm_out.bias", {c}, &weights->norm_out_bias) &&
         one("resizer.conv_out.weight", {l, c, 3, 3},
             &weights->conv_out_weight) &&
         one("resizer.conv_out.bias", {l}, &weights->conv_out_bias);
}

bool CheckLatentUpscalerFile(const std::filesystem::path& path,
                             LatentUpscalerConfig* config, std::string* error) {
  HeaderMap tensors;
  std::uint64_t payload = 0;
  LatentUpscalerWeights weights;
  if (!OpenCheckpoint(path, &tensors, &payload, &weights, error)) {
    return false;
  }
  std::error_code ignored;
  const std::uint64_t size = std::filesystem::file_size(path, ignored);
  for (const auto& [name, tensor] : tensors) {
    if (payload + tensor.end > size) {
      SetError(error, "H3 latent upscaler file is truncated: " + path.string());
      return false;
    }
  }
  if (config != nullptr) {
    *config = weights.config;
  }
  return true;
}

std::optional<LatentUpscalerWeights> LoadLatentUpscalerWeights(
    const std::filesystem::path& path, std::string* error) {
  HeaderMap tensors;
  std::uint64_t payload = 0;
  LatentUpscalerWeights weights;
  if (!OpenCheckpoint(path, &tensors, &payload, &weights, error)) {
    return std::nullopt;
  }
  std::ifstream input(path, std::ios::binary);
  std::vector<unsigned char> bytes;
  std::string failure;
  const bool ok = VisitLatentUpscalerTensors(
      &weights, [&](std::string_view name, std::span<const std::uint64_t>,
                    std::vector<float>* tensor) {
        const HeaderTensor& entry = tensors.find(name)->second;
        bytes.resize(static_cast<std::size_t>(entry.end - entry.begin));
        input.seekg(static_cast<std::streamoff>(payload + entry.begin));
        input.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        if (static_cast<std::size_t>(input.gcount()) != bytes.size()) {
          failure = "cannot read " + std::string(name);
          return false;
        }
        for (std::size_t index = 0; index < tensor->size(); ++index) {
          float value = 0.0F;
          if (entry.dtype == "F32") {
            std::memcpy(&value, bytes.data() + index * 4U, 4U);
          } else {
            std::uint16_t half = 0;
            std::memcpy(&half, bytes.data() + index * 2U, 2U);
            value = entry.dtype == "BF16"
                        ? std::bit_cast<float>(static_cast<std::uint32_t>(half)
                                               << 16U)
                        : HalfToFloat(half);
          }
          if (!std::isfinite(value)) {
            failure = "non-finite value in " + std::string(name);
            return false;
          }
          (*tensor)[index] = value;
        }
        return true;
      });
  if (!ok) {
    SetError(error, "H3 latent upscaler: " + failure);
    return std::nullopt;
  }
  return weights;
}

std::vector<float> LatentUpscalerEmbedding(const LatentUpscalerWeights& weights,
                                           double scale_h, double scale_w,
                                           int tier) {
  std::vector<float> features;
  features.reserve(kLatentUpscalerEmbedInput);
  AppendFourier(static_cast<float>(scale_h), &features);
  AppendFourier(static_cast<float>(scale_w), &features);
  AppendFourier(static_cast<float>(tier) - 1.0F, &features);
  std::vector<float> hidden;
  Linear(features, weights.embed0_weight, weights.embed0_bias, &hidden);
  for (float& value : hidden) {
    value = Silu(value);
  }
  std::vector<float> embedding;
  Linear(hidden, weights.embed2_weight, weights.embed2_bias, &embedding);
  return embedding;
}

std::vector<std::vector<float>> LatentUpscalerModulation(
    const LatentUpscalerWeights& weights, std::span<const float> embedding) {
  std::vector<float> activated(embedding.begin(), embedding.end());
  for (float& value : activated) {
    value = Silu(value);
  }
  std::vector<std::vector<float>> result;
  const std::size_t channels =
      static_cast<std::size_t>(weights.config.channels);
  for (const auto* blocks : {&weights.in_blocks, &weights.out_blocks}) {
    for (const LatentUpscalerResBlock& block : *blocks) {
      std::vector<float> projected;
      Linear(activated, block.emb_weight, block.emb_bias, &projected);
      std::vector<float> affine(2 * channels);
      for (std::size_t c = 0; c < channels; ++c) {
        const float scale = 1.0F + projected[c];
        const float shift = projected[channels + c];
        affine[c] = block.norm2_weight[c] * scale;
        affine[channels + c] = block.norm2_bias[c] * scale + shift;
      }
      result.push_back(std::move(affine));
    }
  }
  return result;
}

BilinearAxis ResolveBilinearAxis(int input, int output) {
  BilinearAxis axis;
  axis.i0.resize(static_cast<std::size_t>(output));
  axis.i1.resize(static_cast<std::size_t>(output));
  axis.lambda.resize(static_cast<std::size_t>(output));
  // PyTorch area_pixel_compute_scale (align_corners false, size given):
  // input / output in float; source = scale * (o + 0.5) - 0.5, clamped at 0.
  const float scale = static_cast<float>(input) / static_cast<float>(output);
  for (int o = 0; o < output; ++o) {
    float source = scale * (static_cast<float>(o) + 0.5F) - 0.5F;
    source = std::max(source, 0.0F);
    const int i0 = std::min(static_cast<int>(source), input - 1);
    const int i1 = i0 < input - 1 ? i0 + 1 : i0;
    axis.i0[static_cast<std::size_t>(o)] = i0;
    axis.i1[static_cast<std::size_t>(o)] = i1;
    axis.lambda[static_cast<std::size_t>(o)] =
        std::min(source - static_cast<float>(i0), 1.0F);
  }
  return axis;
}

bool UpscaleLatentReference(const LatentUpscalerWeights& weights,
                            std::span<const float> latent, int frames,
                            int height, int width, int target_height,
                            int target_width, int tier,
                            std::vector<float>* output, std::string* error) {
  const std::size_t cells = static_cast<std::size_t>(frames) * height * width;
  if (frames < 1 || height < 1 || width < 1 ||
      latent.size() != cells * kLatentUpscalerLatentChannels ||
      target_height < height || target_width < width ||
      target_height > 4 * height || target_width > 4 * width ||
      tier < kLatentUpscalerMinimumTier || tier > kLatentUpscalerMaximumTier) {
    SetError(error, "H3 latent upscale: invalid shape, scale or tier");
    return false;
  }
  const std::vector<float> embedding = LatentUpscalerEmbedding(
      weights, static_cast<double>(target_height) / height,
      static_cast<double>(target_width) / width, tier);
  const std::vector<std::vector<float>> modulation =
      LatentUpscalerModulation(weights, embedding);
  // Second normalization, [C][T][H][W] -> [T][H][W][C].
  Tensor u = MakeTensor(frames, height, width, kLatentUpscalerLatentChannels);
  for (int c = 0; c < kLatentUpscalerLatentChannels; ++c) {
    for (std::size_t cell = 0; cell < cells; ++cell) {
      u.data[cell * kLatentUpscalerLatentChannels + c] =
          (latent[static_cast<std::size_t>(c) * cells + cell] -
           kLatentUpscalerMean[static_cast<std::size_t>(c)]) /
          kLatentUpscalerStd[static_cast<std::size_t>(c)];
    }
  }
  Tensor x = Conv3x3(u, weights.conv_in_weight, weights.conv_in_bias);
  std::size_t block_index = 0;
  for (std::size_t half = 0; half < 2; ++half) {
    if (half == 1) {
      x = Bilinear(x, target_height, target_width);
    }
    const auto& blocks = half == 0 ? weights.in_blocks : weights.out_blocks;
    for (std::size_t index = 0; index < blocks.size(); ++index) {
      ResBlock(blocks[index], modulation[block_index++], &x);
      if (index % 2 == 0) {
        TemporalBlock(weights.temporal[half], weights.config.temporal_kernel,
                      &x);
      }
    }
  }
  const Tensor a =
      GroupNormSilu(x, weights.norm_out_weight, weights.norm_out_bias);
  const Tensor out = Conv3x3(a, weights.conv_out_weight, weights.conv_out_bias);
  const std::size_t target_cells =
      static_cast<std::size_t>(frames) * target_height * target_width;
  output->resize(target_cells * kLatentUpscalerLatentChannels);
  for (int c = 0; c < kLatentUpscalerLatentChannels; ++c) {
    for (std::size_t cell = 0; cell < target_cells; ++cell) {
      (*output)[static_cast<std::size_t>(c) * target_cells + cell] =
          out.data[cell * kLatentUpscalerLatentChannels + c] *
              kLatentUpscalerStd[static_cast<std::size_t>(c)] +
          kLatentUpscalerMean[static_cast<std::size_t>(c)];
    }
  }
  return true;
}

std::optional<LatentUpscaleCanvas> ResolveLatentUpscaleCanvas(
    int output_width, int output_height, double factor, std::string* error) {
  if (!(factor >= kLatentUpscaleMinimumFactor &&
        factor <= kLatentUpscaleMaximumFactor)) {
    SetError(error, "'gufo.latent_upscale.factor' must be in 1.25..4");
    return std::nullopt;
  }
  const auto side = [&](int output) {
    return static_cast<int>(std::llround(output / factor / 32.0) * 32LL);
  };
  const LatentUpscaleCanvas canvas{side(output_width), side(output_height)};
  if (canvas.width < kLatentUpscaleMinimumSide ||
      canvas.height < kLatentUpscaleMinimumSide) {
    SetError(error,
             "'gufo.latent_upscale': the generation canvas would be below 128 "
             "px per side; use a smaller factor");
    return std::nullopt;
  }
  // Rounding may push the per-axis scale past the released 4x.
  if (output_width > 4 * canvas.width || output_height > 4 * canvas.height ||
      canvas.width >= output_width || canvas.height >= output_height) {
    SetError(error,
             "'gufo.latent_upscale': factor out of range for this size");
    return std::nullopt;
  }
  return canvas;
}

}  // namespace gufo::minimax_h3
