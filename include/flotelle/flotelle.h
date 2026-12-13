// SPDX-License-Identifier: MIT
#pragma once
#include <flotelle/config.h>
#include <flotelle/error.h>
#include <flotelle/matrix.h>
#include <flotelle/result.h>
#include <flotelle/vector.h>
flotelle_status flotelle_solve(const flotelle_matrix *A, flotelle_multivector *X,
                               const flotelle_multivector *B, flotelle_result *result,
                               const flotelle_config *config);
