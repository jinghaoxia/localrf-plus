#pragma once
#include "tracking/core.hpp"

namespace tracking {
// The shared frontend has already produced the cached PnP seeds and LK tracks.
int run_two_stage(const Dataset &, const Frontend &, const std::filesystem::path &out);
} // namespace tracking
