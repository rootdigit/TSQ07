/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026 Root Digit LLC. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef TSQ07_INCLUDE_TSQ07_PREDICTION_EARLY_STOP_H_
#define TSQ07_INCLUDE_TSQ07_PREDICTION_EARLY_STOP_H_

#include <TSQ07/export.h>

#include <string>
#include <functional>

namespace TSQ07 {

struct PredictionEarlyStopInstance {
  /// Callback function type for early stopping.
  /// Takes current prediction and number of elements in prediction
  /// @returns true if prediction should stop according to criterion
  using FunctionType = std::function<bool(const double*, int)>;

  FunctionType callback_function;  // callback function itself
  int          round_period;       // call callback_function every `runPeriod` iterations
};

struct PredictionEarlyStopConfig {
  int round_period;
  double margin_threshold;
};

/// Create an early stopping algorithm of type `type`, with given round_period and margin threshold
TSQ07_EXPORT PredictionEarlyStopInstance CreatePredictionEarlyStopInstance(const std::string& type,
                                                                              const PredictionEarlyStopConfig& config);

}   // namespace TSQ07

#endif  // TSQ07_INCLUDE_TSQ07_PREDICTION_EARLY_STOP_H_
