// Copyright 2025 Qilimanjaro Quantum Tech
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <vector>
#include "../../../libs/pybind.h"
#include "../config/qilisim_config.h"
#include "../digital/gate.h"
#include "../noise/noise_model.h"

bool has_classical_bit_measurements(const py::object& circuit);
py::object execute_branched_digital_propagation(const py::object& functional, const py::object& readout, NoiseModelCpp& noise_model_cpp, const std::vector<Gate>& gates, const std::vector<bool>& final_qubits_to_measure, const py::object& initial_state, QiliSimConfig& config);
