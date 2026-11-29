// Host signal processing of the voice isolator: the STFT the network reads
// (torch.stft: periodic Hann window, center, reflect padding), the bounded
// mask + residual correction its decoder encodes, the inverse STFT
// (torch.istft with the window-square envelope) and the overlapping render
// windows of VoiceIsolatorNetwork.enhance.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_VOICE_ISOLATOR_DSP_HPP_
#define GUFO_MODELS_VOICE_ISOLATOR_DSP_HPP_

#include <complex>
#include <cstddef>
#include <vector>

namespace gufo::models::voice_isolator {

class Stft {
public:
  Stft(int n_fft, int hop);

  [[nodiscard]] int n_fft() const { return n_fft_; }
  [[nodiscard]] int hop() const { return hop_; }
  [[nodiscard]] int bins() const { return n_fft_ / 2 + 1; }
  /// Frames of a clip of `samples` (center = True).
  [[nodiscard]] int Frames(std::size_t samples) const;

  /// spectrum[frame][bin][re, im] (frame-major, interleaved), Frames(n)
  /// frames.
  void Forward(const float* audio, std::size_t samples,
               std::vector<float>* spectrum) const;
  /// Audio of `samples` from spectrum[frame][bin][re, im].
  void Inverse(const std::vector<float>& spectrum, int frames,
               std::size_t samples, std::vector<float>* audio) const;

private:
  void Fft(std::complex<double>* data, bool inverse) const;

  int n_fft_;
  int hop_;
  std::vector<double> window_;
  std::vector<std::complex<double>> twiddles_;
  std::vector<int> bit_reverse_;
};

/// The decoder's raw output raw[frame][bin][4] applied to the spectrum:
///   spectrum * 2 tanh(raw[0..1]) + bounded(raw[2..3])
/// where bounded = tanh(r) / max(|tanh(r)|, 1) * bound * |spectrum|.
/// Writes the correction (not the corrected spectrum) into *correction.
void Correction(const std::vector<float>& spectrum,
                const std::vector<float>& raw, float bound,
                std::vector<float>* correction);

struct RenderWindow {
  std::size_t start{0};
  std::vector<float> weight;  // chunk samples
};

/// The windows of `samples` audio in chunks of `chunk` overlapping by
/// `overlap` with a linear crossfade; one window when samples <= chunk.
/// Every window of a longer clip is a full one: the last ends at the clip's
/// end and fades in where the one before it fades out.
[[nodiscard]] std::vector<RenderWindow> RenderWindows(std::size_t samples,
                                                      std::size_t chunk,
                                                      std::size_t overlap);

}  // namespace gufo::models::voice_isolator

#endif  // GUFO_MODELS_VOICE_ISOLATOR_DSP_HPP_
