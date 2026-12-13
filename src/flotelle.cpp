// SPDX-License-Identifier: MIT
#include <cmath>
#include <flotelle/flotelle.h>
#include <flotelle/linalg.h>
flotelle_status flotelle_solve(const flotelle_matrix *A, flotelle_multivector *X,
                               const flotelle_multivector *B, flotelle_result *result,
                               const flotelle_config *config) {
  if (!A || !X || !B || !result || !config || A->rows != A->columns || X->values.size() != A->rows ||
      B->values.size() != A->rows || config->tolerance <= 0 || config->max_iterations == 0)
    return flotelle_status::invalid_argument;
  try {
    flotelle::SparseMatrix matrix;
    matrix.n = A->rows;
    matrix.offsets = A->row_offsets;
    matrix.columns = A->column_indices;
    matrix.entries = A->values;
    matrix.validate();
    flotelle::IdentityPreconditioner preconditioner;
    auto info = flotelle::gmres(matrix, B->values, X->values, preconditioner, config->tolerance,
                                config->max_iterations);
    result->iterations = info.iterations;
    result->residual = info.residual;
    return info.converged ? flotelle_status::success : flotelle_status::no_convergence;
  } catch (const flotelle::Error &) {
    return flotelle_status::invalid_argument;
  }
}
