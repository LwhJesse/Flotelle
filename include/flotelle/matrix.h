// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <vector>
struct flotelle_matrix {
  std::size_t rows = 0, columns = 0;
  std::vector<std::size_t> row_offsets, column_indices;
  std::vector<double> values;
};
