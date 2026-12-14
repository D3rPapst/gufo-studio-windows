// Compiled as HIP, like every *.hip source and the hip/ sources of the models
// (src/models/qwen_image_21/hip/pipeline.cpp). See
// hip_exception_unwind_test.cpp.
#include <mutex>
#include <stdexcept>

namespace gufo::test {

std::mutex hip_unwind_mutex;
int hip_unwind_cleanups = 0;
int hip_unwind_catches = 0;

namespace {

struct Cleanup {
  ~Cleanup() { ++hip_unwind_cleanups; }
};

[[gnu::noinline]] void Cancel(bool cancelled) {
  if (cancelled)
    throw std::runtime_error("image request cancelled");
}

}  // namespace

// The shape of qwen_image_21::Model::Generate: a lock for the whole call,
// a catch that tidies up and rethrows.
void HipUnwindGenerate(bool cancelled) {
  std::unique_lock lock(hip_unwind_mutex);
  Cleanup cleanup;
  try {
    Cancel(cancelled);
  } catch (const std::exception&) {
    ++hip_unwind_catches;
    throw;
  }
}

}  // namespace gufo::test
