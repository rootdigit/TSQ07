/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026 Root Digit LLC. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <TSQ07/utils/openmp_wrapper.h>

int TSQ07_MAX_NUM_THREADS = -1;

int TSQ07_DEFAULT_NUM_THREADS = -1;

#ifdef _OPENMP

#include <omp.h>

int OMP_NUM_THREADS() {
  int default_num_threads = 1;

  if (TSQ07_DEFAULT_NUM_THREADS > 0) {
    // if TSQ07-specific default has been set, ignore OpenMP-global config
    default_num_threads = TSQ07_DEFAULT_NUM_THREADS;
  } else {
    // otherwise, default to OpenMP-global config
    default_num_threads = omp_get_max_threads();
  }

  // ensure that if TSQ07_SetMaxThreads() was ever called, TSQ07 doesn't
  // use more than that many threads
  if (TSQ07_MAX_NUM_THREADS > 0 && default_num_threads > TSQ07_MAX_NUM_THREADS) {
    return TSQ07_MAX_NUM_THREADS;
  }

  return default_num_threads;
}

void OMP_SET_NUM_THREADS(int num_threads) {
  if (num_threads <= 0) {
    TSQ07_DEFAULT_NUM_THREADS = -1;
  } else {
    TSQ07_DEFAULT_NUM_THREADS = num_threads;
  }
}

#endif  // _OPENMP
