// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/core.h>
#include <exception>

namespace flotelle {
// Propagate local failures before any rank enters the next halo exchange.
void collective(const Runtime &rt, auto action) {
  if (rt.size() == 1) return action();
  std::exception_ptr issue;
  try { action(); } catch (...) { issue = std::current_exception(); }
  if (rt.maximum(issue ? 1 : 0) != 0) {
    if (issue) std::rethrow_exception(issue);
    throw Error("partition evaluation failed on another rank");
  }
}
} // namespace flotelle
