// Copyright 2026 Qilimanjaro Quantum Tech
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

#include <bitset>
#include "matrix_free_operator.h"

#ifdef _WIN32
#ifdef qilisim_module_EXPORTS
#define QILISIM_EXPORT __declspec(dllexport)
#else
#define QILISIM_EXPORT __declspec(dllimport)
#endif
#else
#define QILISIM_EXPORT
#endif

// GCOV_EXCL_BR_START

const int MAX_QUBITS_PAULI = 256;

typedef std::bitset<MAX_QUBITS_PAULI> Bitset;

// moving now to use a bitmask for x and z rather than storing operators and strings
class PauliString {
   public:
    // neither means i, x means x, z means z, both means y
    Bitset x_mask;
    Bitset z_mask;
    int nqubits;

    struct HashFunction {
        std::size_t operator()(const PauliString& ps) const {
            // Hash whole words rather than bit by bit
            std::size_t hash = std::hash<Bitset>()(ps.x_mask);
            hash ^= std::hash<Bitset>()(ps.z_mask) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            return hash;
        }
    };

    PauliString() { throw std::runtime_error("Default constructor for PauliString is not allowed. Please specify the number of qubits."); }
    PauliString(int num_qubits) : x_mask(), z_mask(), nqubits(num_qubits) {
        if (num_qubits > MAX_QUBITS_PAULI) {
            throw std::invalid_argument("Number of qubits should be at most " + std::to_string(MAX_QUBITS_PAULI));
        }
    }
    PauliString(int num_qubits, char pauli, int target_qubit) : x_mask(), z_mask(), nqubits(num_qubits) {
        if (num_qubits > MAX_QUBITS_PAULI) {
            throw std::invalid_argument("Number of qubits should be at most " + std::to_string(MAX_QUBITS_PAULI));
        }
        if (pauli == 'X') {
            x_mask.set(target_qubit);
        } else if (pauli == 'Z') {
            z_mask.set(target_qubit);
        } else if (pauli == 'Y') {
            x_mask.set(target_qubit);
            z_mask.set(target_qubit);
        }
    }
    PauliString(int num_qubits, const std::vector<MatrixFreeOperator>& ops) : x_mask(), z_mask(), nqubits(num_qubits) {
        if (num_qubits > MAX_QUBITS_PAULI) {
            throw std::invalid_argument("Number of qubits should be at most " + std::to_string(MAX_QUBITS_PAULI));
        }
        for (const auto& op : ops) {
            for (int target : op.get_target_qubits()) {
                if (op.get_name() == "X") {
                    x_mask.set(target);
                } else if (op.get_name() == "Z") {
                    z_mask.set(target);
                } else if (op.get_name() == "Y") {
                    x_mask.set(target);
                    z_mask.set(target);
                } else if (op.get_name() != "I") {
                    throw std::invalid_argument("Unsupported operator name: " + op.get_name());
                }
            }
        }
    }

    size_t size() const { return (x_mask | z_mask).count(); }

    bool operator==(const PauliString& other) const { return x_mask == other.x_mask && z_mask == other.z_mask; }

    friend std::ostream& operator<<(std::ostream& os, const PauliString& ps) {
        bool printed_something = false;
        for (size_t i = 0; i < ps.x_mask.size(); ++i) {
            if (ps.x_mask[i] && ps.z_mask[i]) {
                os << "Y(" << i << ")";
                printed_something = true;
            } else if (ps.x_mask[i]) {
                os << "X(" << i << ")";
                printed_something = true;
            } else if (ps.z_mask[i]) {
                os << "Z(" << i << ")";
                printed_something = true;
            }
        }
        if (!printed_something) {
            os << "I";
        }
        return os;
    }
};

class MatrixFreeHamiltonian {
   private:
    int nqubits = 0;
    std::unordered_map<PauliString, Complex, PauliString::HashFunction> operators;
    mutable DenseMatrix m_temp_state;
    mutable DenseMatrix m_new_state;

    // A Pauli term as it acts on a basis index i: P|i> = (sign_mask parity of i ? -1 : 1) * base_phase |i ^ flip_mask>
    struct Term {
        Complex base_phase;      // coefficient * (-i)^n_Y, precomputed
        Complex base_phase_neg;  // -coefficient * (-i)^n_Y, precomputed
        long flip_mask;          // XOR of all X and Y qubit masks
        long sign_mask;          // OR of all Y and Z qubit masks (popcount parity = sign flip)
    };
    std::vector<Term> precompute_terms(int num_qubits) const;

   public:
    MatrixFreeHamiltonian(int nqubits) : nqubits(nqubits) {}
    MatrixFreeHamiltonian(int nqubits, double val) : nqubits(nqubits) { operators[PauliString(nqubits)] = Complex(val, 0.0); }
    MatrixFreeHamiltonian(int nqubits, const MatrixFreeOperator& op, Complex coeff = 1.0);
    MatrixFreeHamiltonian(int nqubits, const PauliString& op, Complex coeff = 1.0) : nqubits(nqubits) { operators[op] = coeff; }
    MatrixFreeHamiltonian(int nqubits, const std::unordered_map<PauliString, Complex, PauliString::HashFunction>& ops) : nqubits(nqubits), operators(ops) {}

    QILISIM_EXPORT void apply(const DenseMatrix& input_state, MatrixFreeApplicationType application_type, DenseMatrix& output_state) const;
    double expectation_value(const DenseMatrix& state) const;
    QILISIM_EXPORT Complex trace_product(const DenseMatrix& rho) const;
    double expectation_value(const MatrixFreeHamiltonian& other) const;
    MatrixFreeHamiltonian operator*(const Complex& scalar) const;
    MatrixFreeHamiltonian operator*(const double& scalar) const;
    friend MatrixFreeHamiltonian operator*(const Complex& scalar, const MatrixFreeHamiltonian& hamiltonian);
    MatrixFreeHamiltonian operator*(const MatrixFreeHamiltonian& other) const;
    MatrixFreeHamiltonian operator+(const MatrixFreeHamiltonian& other) const;
    MatrixFreeHamiltonian operator-(const MatrixFreeHamiltonian& other) const;
    MatrixFreeHamiltonian& operator*=(const Complex& scalar);
    MatrixFreeHamiltonian& operator+=(const MatrixFreeHamiltonian& other);
    bool operator==(const MatrixFreeHamiltonian& other) const;
    void add(const Complex& coeff, const PauliString& op);
    void add(const Complex& coeff, const std::vector<MatrixFreeOperator>& ops);
    void add(const Complex& coeff, const MatrixFreeOperator& op);
    friend std::ostream& operator<<(std::ostream& os, const MatrixFreeHamiltonian& hamiltonian);
    std::unordered_map<PauliString, Complex, PauliString::HashFunction>& get_operators() { return operators; }
    const std::unordered_map<PauliString, Complex, PauliString::HashFunction>& get_operators() const { return operators; }
    void prune(double threshold, int max_terms);
    int get_nqubits() const { return nqubits; }
    MatrixFreeHamiltonian conjugate() const;
    size_t size() const { return operators.size(); }
};

// Estimate the expectation value of an observable from a finite number of measurements
// (used in parsers.cpp and qtensor.cpp)
QILISIM_EXPORT Complex sample_expectation_value(const std::vector<std::pair<Complex, double>>& terms, int nshots, int seed);

// GCOV_EXCL_BR_STOP