// An exception thrown inside a HIP source must unwind it like C++: run its
// destructors and catch blocks. On Windows the HIP sources are compiled by
// clang-cl, which enables that only with /EHsc (CMake adds it for CXX, not
// for HIP). Without it the throw still reached this host code, but the HIP
// frames were skipped: Qwen-Image's model mutex stayed locked after a
// cancelled request and the next request hung (14.12., 2.2.27). No GPU work.
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace gufo::test {
extern std::mutex hip_unwind_mutex;
extern int hip_unwind_cleanups;
extern int hip_unwind_catches;
void HipUnwindGenerate(bool cancelled);
}  // namespace gufo::test

int main() {
  using namespace gufo::test;
  bool caught = false;
  try {
    HipUnwindGenerate(true);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  const bool unlocked = hip_unwind_mutex.try_lock();
  if (unlocked)
    hip_unwind_mutex.unlock();
  std::printf("caught=%d hip_catch=%d hip_cleanup=%d mutex=%s\n", caught,
              hip_unwind_catches, hip_unwind_cleanups,
              unlocked ? "free" : "still locked");
  if (!caught || hip_unwind_catches != 1 || hip_unwind_cleanups != 1 ||
      !unlocked) {
    std::fprintf(stderr,
                 "HIP sources do not unwind exceptions (Windows: /EHsc "
                 "missing from CMAKE_HIP_FLAGS)\n");
    return 1;
  }
  HipUnwindGenerate(false);
  std::puts("HIP exception unwinding passed");
  return 0;
}
