// JSON summary line of music_separator_run. Built with the core JSON writer so
// that Separator::details() (which quotes the device name) stays valid JSON.
// Written with AI assistance (Claude Code).
#pragma once

#include <cmath>
#include <string>

#include "src/core/json.hpp"

namespace gufo::models::music_separator {

struct RunSummary {
  std::string device;
  std::string details;
  double load_seconds = 0;
  double input_seconds = 0;
  double seconds = 0;
  double mix_db = 0;
  double vocals_db = 0;
  double instrumental_db = 0;
};

inline double RoundTo(double v, double scale) { return std::round(v * scale) / scale; }

inline std::string RunSummaryJson(const RunSummary& s) {
  json::Value o = json::Value::object();
  o["device"] = s.device;
  o["details"] = s.details;
  o["load_seconds"] = RoundTo(s.load_seconds, 100);
  o["input_seconds"] = RoundTo(s.input_seconds, 100);
  o["seconds"] = RoundTo(s.seconds, 100);
  o["realtime_factor"] = RoundTo(s.input_seconds > 0 ? s.seconds / s.input_seconds : 0.0, 1000);
  o["mix_db"] = RoundTo(s.mix_db, 100);
  o["vocals_db"] = RoundTo(s.vocals_db, 100);
  o["instrumental_db"] = RoundTo(s.instrumental_db, 100);
  return o.dump();
}

}  // namespace gufo::models::music_separator
