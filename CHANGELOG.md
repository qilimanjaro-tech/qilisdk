# qilisdk 0.3.3.dev0 (2026-12-16)

## Features

- Users can now submit QiliSDK `Models` directly to SpeQtrum, which will then return a `SolverResult` - a unified results object with the `ClassicalSolver` classes. ([PR #550](https://github.com/qilimanjaro-tech/qilisdk/pull/550))
- SimulatedAnnealingSolver now also accepts a Model rather than just a QUBO, running `.to_qubo()` to convert before performing the anneal. ([PR #599](https://github.com/qilimanjaro-tech/qilisdk/pull/599))
- Quantum reservoirs now explicitly allow digital circuits for the dynamics. Although they were technically supported already, they were not mentioned in the type hinting nor documentation. To make a simple reservoir with a digital dynamics layer:

  ```python
  from qilisdk.analog import Z
  from qilisdk.backends import QiliSim
  from qilisdk.core import ket
  from qilisdk.digital import CNOT, RX, RY, Circuit
  from qilisdk.algorithms import QuantumReservoir, ReservoirInput, ReservoirLayer
  from qilisdk.readout import Readout

  dynamics = Circuit(3)
  dynamics.add(RX(0, theta=ReservoirInput("x", 0.0)))
  dynamics.add(CNOT(0, 1))
  dynamics.add(RY(1, theta=0.7))
  dynamics.add(CNOT(1, 2))

  layer = ReservoirLayer(evolution_dynamics=dynamics, qubits_to_reset=[0])

  reservoir = QuantumReservoir(
      initial_state=ket(0, 0, 0),
      reservoir_layer=layer,
      input_per_layer=[{"x": 0.1}, {"x": 0.9}, {"x": -0.4}],
  )

  results = QiliSim().execute(reservoir, Readout().with_expectation(observables=[Z(1), Z(2)]))
  print(results.get_intermediate_expectation_values(), results.get_expectation_values())
  ``` ([PR #642](https://github.com/qilimanjaro-tech/qilisdk/pull/642))
- Added the ability to generate a Circuit which encodes a state. `Circuit.from_state()` takes a QTensor ket and returns a circuit which uses only 1 and 2-qubit gates to prepare it. For example:

  ```python
  from qilisdk.core import QTensor
  from qilisdk.digital import Circuit

  state = QTensor.random(3, seed=42)
  circuit = Circuit.from_state(state)
  circuit.draw()
  ``` ([PR #645](https://github.com/qilimanjaro-tech/qilisdk/pull/645))
- Added barrier gates. These can be used to separate sections of the circuit so they are easier to see visually. The transpiler keeps them in place and never cancels or fuses gates across them, while simulators ignore them.

  ```python
  from qilisdk.digital import Barrier, Circuit, H

  circuit = Circuit(3)
  circuit.add(H(0))
  circuit.add(Barrier())
  circuit.add(H(1))
  circuit.add(H(2))
  circuit.draw()
  ``` ([PR #647](https://github.com/qilimanjaro-tech/qilisdk/pull/647))
- Added the ability to calculate the Out-of-Time-Ordered Correlator (OTOC) for both Hamiltonians and Circuits. This measures the spreading of information, for instance how quickly a Hamiltonian lets information spread from qubit 1 to qubit 5 after a certain time t, or how much spreading can happen for circuits of different depths/topologies. Usage for Hamiltonians:

  ```python
  import numpy as np
  from qilisdk.analog import Hamiltonian, Z

  hamiltonian = Hamiltonian.ising_chain(nqubits=4) + Hamiltonian.transverse_field(nqubits=4)
  otoc_curve = hamiltonian.otoc(w=Z(0), v=Z(3), t=np.linspace(0, 5, 100))
  ```

  Usage for Circuits:

  ```python
  from qilisdk.analog import Z
  from qilisdk.digital import CNOT, H, Circuit

  circuit = Circuit(2)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))
  otoc_value = circuit.otoc(w=Z(1), v=Z(0))  # (-1+0j)
  ``` ([PR #655](https://github.com/qilimanjaro-tech/qilisdk/pull/655))
- The `Model.random_knapsack()` can now generate a knapsack with integer coefficients, via the new flag `Model.random_knapsack(value_range=(1,10), integer=True)`. Integer knapsacks convert better to QUBOs, so they can be useful for benchmark annealing without having to worry about floating point slack variables. ([PR #657](https://github.com/qilimanjaro-tech/qilisdk/pull/657))
- A distinction has been made between Functionals and Algorithms: Functionals (now just `DigitalPropagation` and `AnalogEvolution`) are the primitive classes upon which Algorithms (now `VariationalProgram` and `QuantumReservoir`) are built. Each algorithm is now in charge of handling its own execution via an `_execute` method, rather than having it all in `Backend`. The API change is that `VariationalProgram` and `QuantumReservoir` are now imported from `qilisdk.algorithms`:

  ```python
  from qilisdk.algorithms import VariationalProgram, QuantumReservoir
  from qilisdk.functionals import DigitalPropagation, AnalogEvolution
  ```

  Importing them from `qilisdk.functionals` still works for now, but raises a `DeprecationWarning`.

  Backend subclasses that call `super()._execute_variational_program()` or `super()._execute_quantum_reservoir()` must be updated, as `Backend` no longer defines these methods. Defining them in a subclass still overrides the algorithm's own `_execute`. ([PR #659](https://github.com/qilimanjaro-tech/qilisdk/pull/659))
- Added TopologyPreset with presets for common hardware layouts (line, ring, grid, all_to_all, heavy_hex, plus from_coupling_map), which can be passed anywhere a coupling map is accepted.

  ```python
  from qilisdk.digital import CNOT, Circuit, CircuitTranspiler, H, TopologyPreset

  # 2x3 grid
  topology = TopologyPreset.grid(rows=2, cols=3)

  circuit = Circuit(4)
  circuit.add(H(0))
  for target in range(1, 4):
      circuit.add(CNOT(0, target))

  result = CircuitTranspiler.default(topology=topology).transpile(circuit)
  print(result.layout)
  ``` ([PR #662](https://github.com/qilimanjaro-tech/qilisdk/pull/662))
- The theme used by all draw methods can now be set globally via the settings, rather than having to set it per draw call:

  ```python
  from qilisdk.settings import get_settings

  get_settings().theme = "christmas"  # "light", "dark" or "christmas"
  ```

  As with all QiliSDK global settings, this can also be set in your environment. So if you really like a particular theme, you can add this line to your `.bashrc` to always have it active:

  ```bash
  export QILISDK_THEME="christmas"
  ```

  Other changes

   - Experiment plots now also allow theming too.
   - Settings assigned in code are now validated, just like those read from the environment. Invalid values raise a `ValidationError` immediately, e.g. `get_settings().theme = "xmas"`.
   - A new christmas theme has been added. ([PR #690](https://github.com/qilimanjaro-tech/qilisdk/pull/690))

## Bugfixes

- Indexing a QTensor out of range now raises an IndexError instead of returning a wrong value or crashing. ([PR #605](https://github.com/qilimanjaro-tech/qilisdk/pull/605))
- The adaptive integrator in QiliSim experienced a slowdown between 0.3.1 and 0.3.2, which has now been corrected. More specifically, in 0.3.2 it used a different method of calculating the error, unified with the Monte-Carlo noise path, which meant the adaptive integrator slowed down more for the same tolerance. Now it computes error as before if there are no jumps. ([PR #637](https://github.com/qilimanjaro-tech/qilisdk/pull/637))
- Added an extra check to the RK4 integrator to check for state divergence, warning the user (at most once) that they should consider reducing dt. ([PR #639](https://github.com/qilimanjaro-tech/qilisdk/pull/639))
- `QTensor.reset_qubits()` wasn't handling the qubit order correctly, so in QutipBackend and CudaqBackend it would cause the wrong qubits to be reset. This wasn't a problem in QiliSim, since that handles qubit resets differently. ([PR #644](https://github.com/qilimanjaro-tech/qilisdk/pull/644))
- Trotterization now sets the `trainable=False` flag on the RX gates it generates for basis changes. Previously it just set the limits to be equal. ([PR #651](https://github.com/qilimanjaro-tech/qilisdk/pull/651))
- Adjoint and Controlled gates now inherit the parameter names from their base gate, rather than using a generic name. Previously this would have meant that two parameterized adjoint/controlled gates in the same circuit would have used the same parameter name like `theta`, rather than the positional label like `U3†(0)_theta_0` that we normally use. ([PR #653](https://github.com/qilimanjaro-tech/qilisdk/pull/653))
- `DecomposeToCanonicalBasisPass` no longer reverses the rotations of `U3`, `U2` and `H` gates when the single-qubit basis is `SingleQubitGateBasis.RxRyRz`. Circuits transpiled to that basis could implement a different unitary. ([PR #667](https://github.com/qilimanjaro-tech/qilisdk/pull/667))

## Misc

- [PR #598](https://github.com/qilimanjaro-tech/qilisdk/pull/598), [PR #632](https://github.com/qilimanjaro-tech/qilisdk/pull/632), [PR #633](https://github.com/qilimanjaro-tech/qilisdk/pull/633), [PR #674](https://github.com/qilimanjaro-tech/qilisdk/pull/674), [PR #681](https://github.com/qilimanjaro-tech/qilisdk/pull/681), [PR #687](https://github.com/qilimanjaro-tech/qilisdk/pull/687), [PR #688](https://github.com/qilimanjaro-tech/qilisdk/pull/688)


# qilisdk 0.3.2 (2026-11-11)

## Features

- Noise models are now supported when doing Monte-Carlo in QiliSim. Usage:

  ```python
  from qilisdk.digital import Circuit, H, CNOT
  from qilisdk.noise import NoiseModel, Depolarizing
  from qilisdk.readout import Readout
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.backends import QiliSim, ExecutionConfig, MonteCarloConfig, DigitalMethod

  # Set up the circuit, here creating a Bell state
  circuit = Circuit(nqubits=2)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))

  # Simple noise model on all qubits
  noise_model = NoiseModel()
  noise_model.add(Depolarizing(probability=0.15))

  # Set up the simulation
  monte_carlo = MonteCarloConfig(trajectories=1000)
  backend = QiliSim(
      digital_simulation_method=DigitalMethod.statevector(),
      noise_model=noise_model,
      execution_config=ExecutionConfig(seed=5, num_threads=1, monte_carlo=monte_carlo),
  )
  readout = Readout().with_sampling(1000)

  # Run it
  result = backend.execute(DigitalPropagation(circuit=circuit), readout=readout)
  print(result)
  ```

  For analog evolutions, `MonteCarloConfig` also takes `max_expected_jumps_per_step` (defaults to `0.5`), the number of quantum jumps per schedule step above which QiliSim warns. ([PR #355](https://github.com/qilimanjaro-tech/qilisdk/pull/355))
- A new circuit simulation method has been added to QiliSim: a matrix-product-state (MPS) simulator. This represents a quantum state as a product of matrices, truncated at some bond dimension which restricts the amount of entanglement that can be represented, but allows for efficient simulation of low-entanglement circuits.

  For example, the following 25 qubit trotterized annealing job takes around 3 seconds:

  ```python
  from qilisdk.digital import TrotterizedSchedule
  from qilisdk.backends import QiliSim, ExecutionConfig, DigitalMethod
  from qilisdk.digital import Circuit, H
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.readout import Readout
  from qilisdk.analog import Schedule, X, Z
  import time

  # General settings
  nqubits = 25
  nshots = 100
  nsteps = 300
  T = 300.0

  # Define the annealing task
  Hx = -sum(X(i) for i in range(nqubits))
  Hz = sum(Z(i) * Z((i + 1) % nqubits) for i in range(nqubits))
  schedule = Schedule.linear(Hx, Hz, T, T / nsteps)

  # Convert it to a circuit
  circuit = TrotterizedSchedule(schedule)
  init_circuit = Circuit(circuit.nqubits)
  for i in range(circuit.nqubits):
      init_circuit.add(H(i))
  circuit.prepend(init_circuit)

  # Simulator settings
  digital_method = DigitalMethod.mps(max_bond_dimension=20)
  config = ExecutionConfig(seed=42, num_threads=8)

  # Set everything up
  func = DigitalPropagation(circuit)
  readout = Readout().with_expectation([Hz])
  backend = QiliSim(digital_simulation_method=digital_method, execution_config=config)

  print("Running...")
  t0 = time.time()
  res = backend.execute(func, readout)
  t1 = time.time()
  val = res.get_expectation_values()[0]
  print(f"Execution time for {nqubits} qubits, {nsteps} steps: {t1 - t0} seconds, val: {val}")
  ``` ([PR #441](https://github.com/qilimanjaro-tech/qilisdk/pull/441))
- Variational annealing can now return expectation values and samples mid-evolution, as per the other analog simulation methods. State tomography remains disabled.

  ```python
  from qilisdk.analog import Schedule, X, Z
  from qilisdk.backends import AnalogMethod, QiliSim
  from qilisdk.core import InitialState
  from qilisdk.functionals import AnalogEvolution
  from qilisdk.readout import Readout

  schedule = Schedule.linear(-X(0), Z(0), 10.0, 0.1)
  backend = QiliSim(analog_simulation_method=AnalogMethod.variational_annealing())
  result = backend.execute(
      AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM, store_intermediate_results=True),
      readout=Readout().with_expectation(observables=[Z(0)]),
  )
  vals = [step[0].real for step in result.get_intermediate_expectation_values()]
  print("Intermediate expectation values of Z(0):", vals)
  ``` ([PR #485](https://github.com/qilimanjaro-tech/qilisdk/pull/485))
- Support for non-Markovian noise has been added to QiliSDK/QiliSim. Markovian noise is the standard noise type that was supported before, stuff like `DepolarizingNoise` and `DephasingNoise`. These don't depend on the past state at all, at every instance they do something based only on the current state of the system. Meanwhile, non-Markovian noise has some memory, i.e. it depends on the history of the system. The way we do this in QiliSDK is via a new class and noise type: `EnvironmentNoise`. This works by allowing the simulation of an extra set of qubits, which itself is coupled to the main qubits and can experience it's own Markovian noise. For instance, one might consider a Two-Level System (i.e. qubit) that's attached to the main qubit set via some couplings, which can absorb/retain/return information. This environment is always traced out when you get the results, so although the evolution is still done using a Markovian master equation, the results you get can be non-Markovian. This is supported in both digital and analog simulation, digital by conversion to an analog evolution first.

  Here's an example showing a circuit showing non-Markovian behaviour, specifically that for varying wait times (set by the gate duration of the I gate) you can see the way the expectation value of <X> fluctuates rather than simply decaying as would happen with pure Markovian dephasing noise:

  ```python
  import numpy as np

  from qilisdk.analog import X, Z
  from qilisdk.backends import QiliSim
  from qilisdk.core import ket
  from qilisdk.digital import Circuit, H, I
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.noise import EnvironmentNoise, NoiseModel
  from qilisdk.readout import Readout

  # Create the circuit: put the qubit in the |+> state and wait
  circuit = Circuit(nqubits=1)
  circuit.add(H(0))
  circuit.add(I(0))

  # Consider different wait times
  for idle_time in [np.pi / 8, np.pi / 4, np.pi / 2]:
      # The noise model for this wait time
      noise_model = NoiseModel()
      noise_model.add(
          EnvironmentNoise(
              n_environment_qubits=1,
              couplings=[(1.0, Z(0), Z(0))],
              environment_state=(ket(0) + ket(1)).unit(),
          )
      )
      noise_model.noise_config.set_gate_time(H, 1e-6)
      noise_model.noise_config.set_gate_time(I, idle_time)

      # Run the simulation
      result = QiliSim(noise_model=noise_model).execute(
          DigitalPropagation(circuit), readout=Readout().with_expectation(observables=[X(0)])
      )
      print(f"t = {idle_time:.3f}: <X> = {result.get_expectation_values()[0]:+.3f}")
  ``` ([PR #535](https://github.com/qilimanjaro-tech/qilisdk/pull/535))
- The performance of the variational annealing method has been improved, via better hashing, not using OpenMP for small workloads, using a smaller formulation depending on if we have less samples or less parameters, and a few other small tweaks. It now doesn't have such a big overhead for tiny qubit counts. For a fully-connected randomised Ising model annealing:

  | Qubits | Before  | After   | Speedup |
  |-------:|--------:|--------:|--------:|
  | 1      | 0.102 s  | 0.0037 s  | 28×     |
  | 2      | 0.103 s  | 0.0067 s  | 15×     |
  | 4      | 0.103 s  | 0.013.6 s | 7.6×    |
  | 32     | 2.37 s  | 0.31 s  | 7.7×    |
  | 48     | 13.6 s  | 0.66 s  | 20×     | ([PR #537](https://github.com/qilimanjaro-tech/qilisdk/pull/537))
- Since a lot of our efforts have been to improve simulation performance for 20+ qubits, the few-qubits case hadn't had many performance improvements. Now, for a 100-gate 10-qubit Clifford circuit, stabilizer states take 1.2 ms rather than 8.2 ms, whilst statevector simulation takes 0.95 ms rather than 6.5 ms. ([PR #552](https://github.com/qilimanjaro-tech/qilisdk/pull/552))
- Added a new function to `QTensor`, `QTensor.permute()`. This allows someone to permute the qubit indices of a state or operator:

  ```python
  from qilisdk.core import QTensor

  # start in |011>
  state = QTensor.ket(0, 1, 1)

  # i.e. make it so we instead have qubit 2, then qubit 0, then qubit 1
  permuted = state.permute([2, 0, 1])

  # we now have |101>
  print(permuted == QTensor.ket(1, 0, 1))
  ```

  This functionality can now also be used in QTensor.tensor_product(), which now also accepts the list of indices of the provided QTensors to use when forming the overall system:

  ```python
  from qilisdk.core import QTensor

  # a = |1>, b = |01>
  a = QTensor.ket(1)
  b = QTensor.ket(0, 1)

  # form a (x) b, but assume a has qubit 1 and b has qubits 0 and 2
  c = QTensor.tensor_product([a, b], qubits=[[1], [0, 2]])

  # thus we have |011>
  print(c == QTensor.ket(0, 1, 1))  # True
  ``` ([PR #553](https://github.com/qilimanjaro-tech/qilisdk/pull/553))
- Generic multi-controlled gates are now supported in QiliSim's matrix-free digital simulation method. Previously only X was supported with more than one control, now any single-qubit gate or SWAP can be used with any number of controls. ([PR #563](https://github.com/qilimanjaro-tech/qilisdk/pull/563))
- `QTensor.expectation_value()` now takes a seed, which is passed down to the C++, so now when asking for a finite-shot expectation value the results can be made reproducible. ([PR #575](https://github.com/qilimanjaro-tech/qilisdk/pull/575))
- The Stabilizer-state simulator in QiliSim now supports mid-circuit measurements:

  ```python
  from qilisdk.backends import DigitalMethod, QiliSim
  from qilisdk.digital import Circuit, M, X
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.readout import Readout

  circuit = Circuit(nqubits=1)
  circuit.add(X(0))
  circuit.add(M(0))  # mid-circuit measurement: should give an intermediate result of '1'
  circuit.add(X(0))
  circuit.add(M(0))  # final measurement: should give '0'

  backend = QiliSim(digital_simulation_method=DigitalMethod.stabilizer())
  result = backend.execute(DigitalPropagation(circuit=circuit), readout=Readout().with_sampling(nshots=100))

  print("intermediate:", [r.get_samples() for r in result.intermediate_results])
  print("final:", result.get_samples())
  ``` ([PR #576](https://github.com/qilimanjaro-tech/qilisdk/pull/576))
- A seed can now be passed to QutipBackend or CudaqBackend, so now sampling is reproducible. For CudaqBackend this covers both the CUDA-Q sampler (with or without a noise model) and the readout assignment errors, which previously always used a fixed seed of 42. Usage is like:

  ```python
  from qilisdk.backends import QutipBackend

  backend = QutipBackend(seed=1234)
  ``` ([PR #590](https://github.com/qilimanjaro-tech/qilisdk/pull/590))
- Added two new QTensor state constructors: `QTensor.random()` and `QTensor.w()`

  `QTensor.random(nqubits)` generates a random statevector of nqubits, sampled uniformly over the Bloch sphere using the Haar measure (i.e. no clustering at the poles).

  `QTensor.w()` generates the state given by the following equation:

  |W⟩ = (|10…0⟩ + |01…0⟩ + … + |00…1⟩) / √n

  i.e. the equal superposition of all n-qubit basis states with exactly one qubit in |1⟩. ([PR #601](https://github.com/qilimanjaro-tech/qilisdk/pull/601))

## Bugfixes

- `SamplingReadoutResult.probabilities` now correctly marginalizes as `SamplingReadoutResult.samples` does for circuits with partial measurements. Previously `.probabilities` would return the raw distribution without any post-processing, i.e. returning `{"00": 0.5, "11": 0.5}` rather than `{"0_": 0.5, "1_": 0.5}` for a Bell state with a single measurement on the first qubit. ([PR #395](https://github.com/qilimanjaro-tech/qilisdk/pull/395))
- Lowered the limit on how many binary variables a single variable may be expanded into when building a QUBO, down from 2**32 to 32. ([PR #473](https://github.com/qilimanjaro-tech/qilisdk/pull/473))
- A variety of improvements have been made to the various renderers, ensuring that titles and legends are always visible. The center circle of a QTensor plot can also now be properly changed, previously the color was hard-coded. ([PR #476](https://github.com/qilimanjaro-tech/qilisdk/pull/476))
- A warning is no longer raised if you import a specific non-SCIP classical solver but don't have SCIP installed. ([PR #479](https://github.com/qilimanjaro-tech/qilisdk/pull/479))
- Added some better error messages in case a user tries to add a X object to a circuit or tries to add an X gate to a Hamiltonian or Schedule. ([PR #480](https://github.com/qilimanjaro-tech/qilisdk/pull/480))
- Variational annealing and the stabilizer digital method now return expectation values as floats instead of complex numbers, to be more consistent with the other simulation methods. ([PR #483](https://github.com/qilimanjaro-tech/qilisdk/pull/483))
- The default constructor for Hamiltonians now correctly sorts by qubit index and combines like terms, so something like:

  ```python
  from qilisdk.analog import Hamiltonian, PauliX, PauliZ

  a = Hamiltonian({(PauliX(1), PauliZ(0)): 1.0})
  b = Hamiltonian({(PauliZ(0), PauliX(1)): 1.0})
  print("a + b:", a + b)
  ```

  actually results in the correct object, which here is `2 Z(0) X(1)`, but previously would have been `X(1) Z(0) + Z(0) X(1)`. Note that this bug wouldn't have happened with the X and Z constructors (`from qilisdk.analog import X, Z`) which is how most people would construct a Hamiltonian. ([PR #525](https://github.com/qilimanjaro-tech/qilisdk/pull/525))
- QiliSim now rejects bad methods, rather than defaulting to dense simulation.

  Setting max_cache_size=0 now no longer raises an error on the C++ side, since that's how the user should disable gate caching. ([PR #526](https://github.com/qilimanjaro-tech/qilisdk/pull/526))
- Fixed a bug in which analog simulations via the  CudaqBackend would have their final expectation values calculated for qubits in the reversed order, so a state like |01> would be treated like |10>. We now correctly reverse the order of qubits for analog evolution as we were already doing for digital. ([PR #530](https://github.com/qilimanjaro-tech/qilisdk/pull/530))
- Fixed some init files missing some public names, so imports that work fine at runtime were rejected by type checkers. ([PR #538](https://github.com/qilimanjaro-tech/qilisdk/pull/538))
- ScipyOptimizer now correctly works for methods "brute" and "basinhopping" when given bounds. Previously these bounds were silently ignored. All methods apart from "brute" now also allow you to store intermediate results now, too. ([PR #539](https://github.com/qilimanjaro-tech/qilisdk/pull/539))
- The `MatplotlibScheduleRenderer` classes now actually use the matplotlib axes given to them, if provided. Previously they would just use the global axes instead. Also, the default title for the eigenvalue renderer is now set at the class level.

  Note that both of these bugs were only reproducible if the user created a `MatplotlibScheduleRenderer` directly, rather than using `Schedule.draw()`, which is unlikely. ([PR #540](https://github.com/qilimanjaro-tech/qilisdk/pull/540))
- Controlled gates with a multi-qubit target (specifically controlled SWAPs) are now correctly handled in the transpiler. Previously they would have been considered multi-controlled gates and rejected too early.

  Also now we raise an error if trying to run them through CudaqBackend, which doesn't accept them. ([PR #556](https://github.com/qilimanjaro-tech/qilisdk/pull/556))
- SABRE now correctly ignores multi-qubit measurements when considering topology, previously it considered them multi-qubit gates, i.e. that M(0, 1) needed qubits 0 and 1 to be adjacent in topology. ([PR #557](https://github.com/qilimanjaro-tech/qilisdk/pull/557))
- The SABRE transpilation method can no longer loop forever, it has a release valve which triggers after a number of simulated swaps that fail to schedule any gate. ([PR #559](https://github.com/qilimanjaro-tech/qilisdk/pull/559))
- `ObservableCostFunction` now handles qubit indices better in the case where you give it a Hamiltonian or Pauli. Previously if you gave it a Pauli it would convert it to a 2x2 QTensor and thus when you actually used it the index that you gave to the Pauli will be lost. Now Paulis and Hamiltonians keep their indices rather than converting to QTensor. We now use expect_val in both cost functions so everything is unified. ([PR #560](https://github.com/qilimanjaro-tech/qilisdk/pull/560))
- The `BruteForceSolver` can now solve models containing a variable with `OneHot` or `DomainWall` encoding. Previously it iterated over all possible bitstrings (rather than just the ones valid for that encoding), so it would throw an error as soon as it tried to evaluate the encoding with an invalid bitstring. It now only enumerates bitstrings that are valid for the variable's encoding. ([PR #565](https://github.com/qilimanjaro-tech/qilisdk/pull/565))
- The stabilizer simulation method now correctly ignores measurements during the execution, as previously it would raise a "gate not supported" error for measurements acting on multiple qubits, but would ignore single qubit measurements. Mid-circuit measurements are still not supported in this simulation method, so now we also throw a warning as in the other methods that don't support them. ([PR #568](https://github.com/qilimanjaro-tech/qilisdk/pull/568))
- The OpenQASM exporters now only write gates defined in the target standard library and raise an `UnsupportedGateError` for anything else. Previously some controlled gates were written under invalid names such as `ccz`. Custom OpenQASM 3.0 gates applied to several qubits of one register, or to indexed qubits of larger registers, are also now imported correctly instead of raising an error. ([PR #571](https://github.com/qilimanjaro-tech/qilisdk/pull/571))
- An error is now raised if an `ObservableCostFunction` is calculated from samples in which the observable contains X and Y terms. Since these can't be calculated (only things in the Z basis can be calculated from samples) we now raise an informative error letting the user know. ([PR #577](https://github.com/qilimanjaro-tech/qilisdk/pull/577))
- Variational programs now ensure that parameters are always bounded, in case the chosen optimizer doesn't properly ensure this. ([PR #581](https://github.com/qilimanjaro-tech/qilisdk/pull/581))
- The Lindbladian form of `PauliChannel` has been made more consistent with its Kraus operator form. Previously the two were out of sync, as the Lindblad form was only calculating rates up to first order. The conversion to Lindblad form also now raises errors/warnings for certain `PauliChannels` that don't have exact Lindblad forms (e.g. a `BitFlip` with probability 0.7). ([PR #585](https://github.com/qilimanjaro-tech/qilisdk/pull/585))
- `ExperimentResult` now inherits from `Result` rather than `FunctionalResult`. `FunctionalResult` contains a variety of fields that `ExperimentResult` never initialized, so it had a bunch of inherited methods that would return empty objects or irrelevant results, like `ExperimentResult.has_samples()`. ([PR #586](https://github.com/qilimanjaro-tech/qilisdk/pull/586))
- `_zyz_from_unitary` no longer modifies the array it is given in place, it now normalises a copy instead. ([PR #587](https://github.com/qilimanjaro-tech/qilisdk/pull/587))
- `CustomLayoutPass` now supports every gate that the SABRE passes support, including H, X, S, U1, Controlled and Adjoint, previously it raised a `NotImplementedError` for any gate outside a small hardcoded list. ([PR #589](https://github.com/qilimanjaro-tech/qilisdk/pull/589))
- QutipBackend now passes its noise model to the base Backend, so running a QuantumReservoir with a noise model correctly warns that the noise model is ignored. ([PR #590](https://github.com/qilimanjaro-tech/qilisdk/pull/590))
- Adjoint/Exponential of controlled gates now pass the controls correctly. Previously something like `Adjoint(CNOT(0, 1))` only passed the target so it reported `nqubits == 1`. ([PR #591](https://github.com/qilimanjaro-tech/qilisdk/pull/591))
- `ScipSolver` no longer fails with a `TypeError` when the objective has a negative or fractional power, such as `1 / x`. These objectives now go to SCIP's nonlinear objective path. ([PR #596](https://github.com/qilimanjaro-tech/qilisdk/pull/596))

## Improved Documentation

- Added a docs page describing the global QiliSDK settings. ([PR #498](https://github.com/qilimanjaro-tech/qilisdk/pull/498))
- Added a utils section to the docs. ([PR #505](https://github.com/qilimanjaro-tech/qilisdk/pull/505))
- Updated the `docs.sh` script to also check the code blocks found in function docstrings. In doing so, all of the wrong docstrings have also been fixed. The checker does the same as it does with the code block in the docs: copying them to a new python script, running it and ensuring that it runs successfully. This will help prevent older code examples in the docstrings from going out of sync with the rest of the code. ([PR #543](https://github.com/qilimanjaro-tech/qilisdk/pull/543))
- Added a code of conduct and a `CONTRIBUTING.md` guide, which includes the policy on using AI tools in pull requests. ([PR #610](https://github.com/qilimanjaro-tech/qilisdk/pull/610))

## Misc

- [PR #570](https://github.com/qilimanjaro-tech/qilisdk/pull/570)


# qilisdk 0.3.1 (2026-10-14)

## Features

- The initial state for a `DigitalPropagaton` functional can now be set, just as in the case of the `AnalogEvolution` functional. It can be set to either an `InitialState` (i.e. `InitialState.ZERO`, `InitialState.ONE` or `InitialState.UNIFORM`), or a `QTensor`. Note that the `QTensor` input will not be supported on real hardware. Usage:

  ```python
  from qilisdk.digital import Circuit
  from qilisdk.backends import QiliSim
  from qilisdk.readout import Readout
  from qilisdk.core import InitialState
  from qilisdk.functionals import DigitalPropagation

  c = Circuit(5)
  digital = DigitalPropagation(circuit=c, initial_state=InitialState.ONE)
  backend = QiliSim()
  readout = Readout().with_sampling(1000)

  results = backend.execute(digital, readout)
  print(results.get_samples())
  ``` ([PR #264](https://github.com/qilimanjaro-tech/qilisdk/pull/264))
- All gates now return QTensors rather than a numpy array when their ` .matrix `property is queried, this allows for better compatibility with the rest of the library,

  ```python
  from qilisdk.digital import X

  gate = X(0)
  print(gate.matrix)
  # prints a QTensor, not a numpy array
  ``` ([PR #330](https://github.com/qilimanjaro-tech/qilisdk/pull/330))
- Big circuits are now rendered better, both in notebooks and in normal Python. Circuits are wrapped and have better performance when scrolling, since now non-visible gate aren't rendered. The wrapping can be controlled with the new `fold`, `row_separation` and `fold_edges` attributes.

  ```python
  from qilisdk.digital import Circuit, X
  from qilisdk.utils.visualization import CircuitStyle

  circuit = Circuit(3)
  for _ in range(30):
      circuit.add(X(0))
  circuit.draw(style=CircuitStyle(fold=10, row_separation=1.5, fold_edges="dashed"))
  ``` ([PR #490](https://github.com/qilimanjaro-tech/qilisdk/pull/490))
- Performance has been improved for Qubo.to_hamiltonian(). For a 100-qubit fully connected Ising model, the time to convert to Hamiltonian has been reduced from 128.7 s to 0.2 s, via smarter Hamiltonian construction and better hashing. ([PR #521](https://github.com/qilimanjaro-tech/qilisdk/pull/521))

## Bugfixes

- QiliSDK (specifically QiliSim) now uses some AVX2 CPU instructions, which means people running pre-2013 CPUs might have issues. A warning will now be raised if this is the case. This should not affect any users of QiliSDK, as pre-2013 CPUs are very rare to find these days, especially amongst those doing quantum simulation. ([PR #442](https://github.com/qilimanjaro-tech/qilisdk/pull/442))
- The number of qubits is now checked when trying to densify a large stabilizer state, so that now it throws a nice error rather than crashing. ([PR #482](https://github.com/qilimanjaro-tech/qilisdk/pull/482))
- There are now signal checks in the long running loops, which allow the user to stop a simulation part way through. They have been benchmarked and don't affect performance at all, since it's just checking a flag in memory. ([PR #486](https://github.com/qilimanjaro-tech/qilisdk/pull/486))
- Fixed a typo in `conf.py` which would cause the `to_yaml` and `from_yaml` methods to not be skipped in the API docs are they were supposed to be. Added tests for the `conf.py` since previously there weren't any. ([PR #492](https://github.com/qilimanjaro-tech/qilisdk/pull/492))
- `Model.ising()` and `Model.random_ising()` now return a model featuring SpinVariables rather than BinaryVariables, to better fit the literature. In doing so, the classical solvers have been updated to allow for optimization over spins, and SpinVariable has been given a `.to_binary()` like the other variable types to help conversion. ([PR #494](https://github.com/qilimanjaro-tech/qilisdk/pull/494))
- Multiple quantum registers are now supported in the OpenQASM2 parser. ([PR #495](https://github.com/qilimanjaro-tech/qilisdk/pull/495))
- `QTensor.draw()` now accepts single-qubit density matrices as well as kets and bras, so one qubit of a larger state can be drawn after reducing it with `partial_trace`. Kets with a complex phase were also drawn with the Y component flipped, so |+i⟩ pointed at |-i⟩. This is now fixed. ([PR #496](https://github.com/qilimanjaro-tech/qilisdk/pull/496))
- `ExecutionConfig`, `MonteCarloConfig`, `AnalogMethod` and `DigitalMethod` now reject integer settings above `2**31 - 1` when they are built, with an error naming the field. Before, something like `ExecutionConfig(seed=2**40)` was accepted and only failed at `execute()` with a `RuntimeError` that didn't say which setting was wrong.

  `DigitalMethod.stabilizer(max_states=...)` no longer accepts negative values. Use `0` for no limit. ([PR #497](https://github.com/qilimanjaro-tech/qilisdk/pull/497))
- Doing `new_circuit = circuit_1 + circuit_2` no longer mutates the `circuit_1`, now `new_circuit` is an entirely new object which has the gates of `circuit_1` and `circuit_2` appended to it.

  Fixed a bug in which doing `Circuit.insert(gate_list, index=-1)` would change the order of the gate list appended. ([PR #499](https://github.com/qilimanjaro-tech/qilisdk/pull/499))
- Fixed a bug in which QiliSim would misbehave or error for qubit counts greater than 30 when doing dense simulation, as 2**31 caused some issues in SciPy and C++ due to integer overflows. ([PR #529](https://github.com/qilimanjaro-tech/qilisdk/pull/529))

## Improved Documentation

- Fixed the `U3` docstring, which claimed a global phase between `U3` and the OpenQASM `u` gate that doesn't exist, and had two typos in its matrix. The `U2` docstring now also says it matches OpenQASM `u2`. ([PR #487](https://github.com/qilimanjaro-tech/qilisdk/pull/487))
- A section about logging in QiliSDK has been added to the docs. ([PR #504](https://github.com/qilimanjaro-tech/qilisdk/pull/504))
- Improvements have been made to how QiliSDK's CudaqBackend handles multiple GPUs: we now ensure that the session is being ran with mpi and warn the user if not, as well as better debug logging. The docs have also been updated with a small paragraph about how one can use multiple GPUs. ([PR #532](https://github.com/qilimanjaro-tech/qilisdk/pull/532))

## Misc

- [PR #493](https://github.com/qilimanjaro-tech/qilisdk/pull/493)


# qilisdk 0.3.0 (2026-09-09)

## Features

- Introduced a real expression-tree AST rooted at the new `qilisdk.core.Expression` base class, replacing the previous flattened-polynomial model. Building expressions is unchanged: `2 * BinaryVariable("b") + 1` and every other arithmetic spelling still works exactly as before, the resulting object is just an `Expression` instead of a `Term`. Symbolic values (gate angles, Hamiltonian coefficients, schedule coefficients, model objectives/constraints) are now uniformly typed `Expression`, built from `Add`/`Mul`/`Pow`/`Constant` and the unary `Function` nodes `Sin`/`Cos`/`Exp`/`Log`/`Tan`/`Sqrt`/`Abs`. The new tree adds symbolic differentiation (`Expression.derivative`), distribution (`Expression.expand`), substitution (`Expression.substitute`), operand listing (`Expression.to_list`), arbitrary unary functions, and non-integer/symbolic powers, while preserving order-independent structural equality (`x + y == y + x`). `Variable` now defaults to `Domain.INTEGER`, so the domain only has to be passed when you want a different one. It also fixes a wrong-answer bug in the old model, where a product of two identical function terms collapsed into a sum: `Sin(x) * Sin(x)` evaluated as `2 * sin(x)` and is now `sin(x) ** 2`. ([PR #226](https://github.com/qilimanjaro-tech/qilisdk/pull/226))
- A new digital simulation method has been added to QiliSim, based on stabilizer states. This allow efficient simulation of circuits with small numbers of T gates. For example, to sample from a 1000-qubit GHZ state in around 10s on a laptop:

  ```python
  from time import time
  from qilisdk.digital import Circuit, H, CNOT
  from qilisdk.backends import QiliSim, DigitalMethod
  from qilisdk.readout import Readout
  from qilisdk.functionals import DigitalPropagation

  # Settings
  nqubits = 1000
  nshots = 10000

  # Circuit creating a GHZ state
  c = Circuit(nqubits)
  c.add(H(0))
  for i in range(1, nqubits):
      c.add(CNOT(i - 1, i))

  # Set everything up
  digital = DigitalPropagation(circuit=c)
  backend_stab = QiliSim(digital_simulation_method=DigitalMethod.stabilizer())
  readout = Readout().with_sampling(nshots)

  # Run it
  t0 = time()
  results_stab = backend_stab.execute(digital, readout)
  t1 = time()
  samples_stab = results_stab.get_samples()
  print(samples_stab)
  print(f"Execution time: {t1 - t0} seconds")
  ``` 

  It can also do more general circuits, however either a performance cost (scaling as 2^{number of T gates}) or an accuracy cost (if truncation is enabled via setting `max_states` to something non-zero). ([PR #239](https://github.com/qilimanjaro-tech/qilisdk/pull/239))
- Support for time-dependent Lindblad noise has been added, supported in both `QiliSim` and `QutipBackend`:

  ```python
  from qilisdk.noise import LindbladGenerator
  from qilisdk.core import QTensor
  import numpy as np

  J1 = QTensor(np.array([[0, 1], [0, 0]]))
  T = 100
  lindblad_noise = LindbladGenerator(jump_operators=[J1], rates=[lambda t: 0.005 * (1 + np.sin(t / T))])
  ```

  By extension, `QutipBackend` now also supports general noise for analog evolution (but for now still not for digital). ([PR #245](https://github.com/qilimanjaro-tech/qilisdk/pull/245))
- GPU support has been added to the Variational Annealing method in QiliSim. No extra dependencies have been added, it tries to load the CUDA libraries as they would be installed via the QiliSDK CUDA optional install, and defaults to CPU if that fails. Usage is via a flag in the `ExecutionConfig`:

  ```python
  from qilisdk.backends import QiliSim, AnalogMethod, ExecutionConfig

  backend = QiliSim(
      analog_simulation_method=AnalogMethod.variational_annealing(),
      execution_config=ExecutionConfig(gpu=True),
  )
  ```

  For a 60-qubit test case (an X to ZZ chain, second-order ansatz, defaults nshots), the time taken goes from 108s (8-core CPU), to 18s (8-core CPU + RTX 4060 GPU). ([PR #252](https://github.com/qilimanjaro-tech/qilisdk/pull/252))
- QiliSim statevector performance has been improved for both digital and analog simulation:

   - For a 27 qubit random circuit of 1000 gates, sampling time is down from 44s -> 16s (**2.75x speedup**).
   - For a 25 qubit X to ZZ annealing task, time to reach 99% of the solution is down from 122s -> 79s (**1.54x speedup**).

  This was done by analyzing the assembly via `perf`, then improving the memory accesses and ensuring that we correctly use SIMD instructions. We also implement gate-fusion, where nearby gates that act on similar sections of the statevector are grouped and applied together to improve memory access. To control this, there are two new arguments to the `DigitalMethod.statevector()` method: `fuse_gates` and `max_fused_qubits`. `fuse_gates` is a boolean toggle to decide whether to use gate fusion (defaults to on), whilst `max_fused_qubits` decides how many qubits we should try to fuse at once, defaulting to 4, which has been benchmarked and seems to be optimum (based on modern CPU cache sizes).

  Performance can be pushed if the user compiles specific to their machine with the new compile flag
   `-Ccmake.define.build_native=ON`, which for newer CPUs can offer some slight benefit. If the user cares more about performance than precision, they can also compile using single-precision floats rather than doubles with the new flag `-Ccmake.define.single_precision=ON`. This is fine for sampling (since finite sampling is inherently noisy) but can give non-physical values for expectation values or state tomography. On my laptop with both flags the above random circuit takes 14s instead, so a ~10% speedup. ([PR #255](https://github.com/qilimanjaro-tech/qilisdk/pull/255))
- Two new classical solvers have been added: ScipySolver and ScipSolver. SCIP is one of the leading mixed-integer programming solvers which doesn't need a license (compared to something like Gurobi). It can be installed via an optional extra:

  ```bash
  uv pip install qilisdk[scip]
  ```

  Usage is the same as with the BruteForceSolver:
  ```python
  from qilisdk.core import Model
  from qilisdk.utils.classical_solvers import BruteForceSolver, ScipySolver, ScipSolver

  model = Model.random_ising(10)
  # solver = BruteForceSolver()
  # solver = ScipSolver()
  solver = ScipySolver(method="nelder-mead")
  solution = solver.solve(model)
  print(solution)
  ```
  For a random Ising model with 13 qubits:
  ```
  Solver                               Time           Solution
  ------------------------------------------------------------------
  Brute force                         7.4171 s        -5.1688
  Scipy (Nelder-Mead)                 0.6702 s        -4.4559
  Scipy (Powell)                      0.7337 s        -4.4559
  Scipy (TNC)                         0.1107 s        -2.8488
  Scipy (COBYLA)                      0.1357 s        -4.4323
  Scipy (differential_evolution)      4.3912 s        -5.1688
  Scipy (basinhopping)                1.4425 s        -3.3048
  SCIP                                0.4231 s        -5.1688
  QiliSim (statevector)               1.4903 s        -5.0092
  QiliSim (VA, order=1)               1.0353 s        -4.5232
  QiliSim (VA, order=2)               2.3634 s        -5.1386
  ```

  For a random Ising model with 30 qubits:
  ```
  Solver                               Time          Solution
  ------------------------------------------------------------------
  SCIP                                2.3561 s       -28.1468
  QiliSim (VA, order=1)               3.4792 s       -28.0689
  QiliSim (VA, order=2)              32.7094 s       -28.1075
  ``` ([PR #259](https://github.com/qilimanjaro-tech/qilisdk/pull/259))
- Previously `QTensor` used a row-sparse matrix format, which was better some quantum objects (e.g. gates) but not so good for things like statevectors. Now, the C++ side of `QTensor` detects the best sparsity pattern based on the initialization, allowing faster initialization and manipulation. The before and after, comparing versus `numpy` for some 25-qubit state initializatons:

  ```
  # Task    |  Numpy  | QTensor Before | QTensor After
  # --------|---------|----------------|----------------
  # zero    | 0.00003 | 0.37700        | 0.00001
  # uniform | 0.09614 | 1.19820        | 0.08174
  # ket     | 0.00002 | 0.38340        | 0.00001
  # bra     | 0.00001 | 0.00002        | 0.00000
  ``` ([PR #265](https://github.com/qilimanjaro-tech/qilisdk/pull/265))
- Updated SpeQtrum job submission to display maintenance messages from PublicAPI and fixed the execution type when submitting a quantum reservoir payload. ([PR #270](https://github.com/qilimanjaro-tech/qilisdk/pull/270))
- When executing a job, there is now a new field that can be returned: the time taken for execution. For now this is only used for local simulation jobs, but later support may be added for real quantum hardware execution time. Example:

  ```python
  from qilisdk.digital import Circuit, H, CNOT
  from qilisdk.backends import QiliSim
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.readout import Readout

  c = Circuit(5)
  c.add(H(0))
  c.add(CNOT(0, 1))
  func = DigitalPropagation(c)
  readout = Readout().with_sampling(nshots=100)
  backend = QiliSim()
  res = backend.execute(func, readout)
  print(res)
  ``` ([PR #276](https://github.com/qilimanjaro-tech/qilisdk/pull/276))
- More logging has been added to QiliSDK, using the loguru library as before. Different logging levels are now used throughout the library (TRACE, DEBUG, INFO, SUCCESS, WARNING, ERROR, CRITICAL) and can be enabled either via changed the `logging_config.yaml` or via the configure function as follows:

  ```python
  from qilisdk.logging import configure_logging

  configure_logging(level="DEBUG")
  ``` 
  ([PR #278](https://github.com/qilimanjaro-tech/qilisdk/pull/278))
- The normalization of the state in all simulation methods in QiliSim can now be disabled:

  ```python
  from qilisdk.backends import QiliSim, ExecutionConfig

  backend = QiliSim(execution_config=ExecutionConfig(normalize_state=False))
  ```
  ([PR #280](https://github.com/qilimanjaro-tech/qilisdk/pull/280))
- QiliSim performance has been generally increased via a variety of micro-optimizations and improvements to gate fusion. The Arnoldi step now does matrix-free operations by default, increasing performance, although the integrators are still faster. Reservoirs have benefited especially from these performance improvements.

  Approximate performance improvements:
  - digital statevector simulation: ~1.5x
  - analog integration: ~1.2x
  - reservoirs: ~10x

  ([PR #283](https://github.com/qilimanjaro-tech/qilisdk/pull/283))
- Some generators of common machine-learning datasets have been added to QiliSDK. These are useful when working with quantum reservoirs. They all have a generate method that allows generating samples as follows:

  ```python
  from qilisdk.ml.datasets import MackeyGlass

  inputs, targets = MackeyGlass().generate(100)
  ```

  You can also draw the datasets:
  ```python
  MackeyGlass.draw(inputs, style="2d")
  ```

  An example of this use with a quantum reservoir is as follows:
  ```python
  import numpy as np

  from qilisdk.analog import Schedule, X, Y, Z
  from qilisdk.backends import AnalogMethod, QiliSim
  from qilisdk.core import QTensor
  from qilisdk.digital import RY, Circuit
  from qilisdk.functionals import QuantumReservoir, ReservoirInput, ReservoirLayer
  from qilisdk.ml.datasets import NARMA
  from qilisdk.readout import Readout

  NQUBITS = 5
  NSTEPS = 500  # one reservoir layer per time step
  WASHOUT = 50  # steps dropped while the reservoir forgets its initial state
  NTRAIN = 300  # training steps; the remaining steps are the test set

  # The NARMA task: a random drive u(t) and the nonlinear response y(t) to predict.
  inputs, targets = NARMA(order=2, seed=42).generate(NSTEPS)
  u, y = inputs[:, 0], targets[:, 0]

  # The Hamiltonian to use
  J = 1
  hx = 0.5
  hz = 1.05
  hamiltonian = (
      J * sum(X(i) * X(i + 1) for i in range(NQUBITS - 1))
      + hz * sum(Z(i) for i in range(NQUBITS))
      + hx * sum(X(i) for i in range(NQUBITS))
  )

  # Each layer encodes one input sample as an RY rotation on qubit 0, evolves the whole
  # register, and then resets qubit 0. That reset is what gives the reservoir a fading
  # memory: information injected at step t leaks into the other qubits and slowly decays.
  input_encoding = Circuit(NQUBITS)
  input_encoding.add(RY(0, theta=ReservoirInput("u", 0.0)))

  # Set up the reservoir
  layer = ReservoirLayer(
      evolution_dynamics=Schedule.constant(hamiltonian, total_time=5.0, dt=0.5),
      input_encoding=input_encoding,
      qubits_to_reset=[0],
  )
  reservoir = QuantumReservoir(
      initial_state=QTensor.zero(NQUBITS),
      reservoir_layer=layer,
      input_per_layer=[{"u": float(2 * np.arcsin(np.sqrt(sample / 0.5)))} for sample in u],
  )

  # The expectation values measured after each layer are the features of the readout
  observables = [op(q) for op in (X, Y, Z) for q in range(NQUBITS)]
  observables += [(Z(i) * Z(j)) for i in range(NQUBITS) for j in range(i + 1, NQUBITS)]

  # Set up the simulation
  backend = QiliSim(analog_simulation_method=AnalogMethod.direct())
  result = backend.execute(reservoir, Readout().with_expectation(observables=observables))

  # The intermediate readouts cover layers 0 to L-2 and the final one is layer L-1, so
  # together they give exactly one feature row per input sample.
  features = np.array([*result.get_intermediate_expectation_values(), result.get_expectation_values()])

  # Only a linear readout is trained (ridge regression with a bias column)
  design = np.hstack([features[WASHOUT:], np.ones((NSTEPS - WASHOUT, 1))])
  target = y[WASHOUT:]
  x_train, y_train = design[:NTRAIN], target[:NTRAIN]
  x_test, y_test = design[NTRAIN:], target[NTRAIN:]
  penalty = 1e-8 * np.eye(x_train.shape[1])
  penalty[-1, -1] = 0.0  # never penalize the bias
  weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)

  # Score the prediction with the normalized mean squared error.
  predictions = x_test @ weights
  nmse = np.mean((y_test - predictions) ** 2) / np.var(y_test)
  print(f"test NMSE: {nmse:.4f}")

  import matplotlib.pyplot as plt

  plt.plot(y_test, label="y_test")
  plt.plot(predictions, label="prediction", linestyle="--")
  plt.legend()
  plt.show()
  ```
  ([PR #284](https://github.com/qilimanjaro-tech/qilisdk/pull/284))
- A new function has been added to QTensor: `QTensor.magic()`. This computes how "magic" a state is, correlating to how hard it is to simulate in the stabilizer state formalism. The method used is the efficient method used in this paper: https://arxiv.org/abs/2601.07824. Usage:

  ```python
  from qilisdk.core import QTensor

  state = QTensor.zero(3)
  magic = state.magic()
  print(magic)
  ```
  ([PR #285](https://github.com/qilimanjaro-tech/qilisdk/pull/285))
- The optional simulation backends are now imported lazily: their heavy third-party dependencies (`cudaq` for `CudaqBackend`/`CudaqSamplingMethod`, `qutip` for `QutipBackend`) are only loaded the first time the backend is actually accessed, not when `qilisdk.backends` (or the default `QiliSim`) is imported. This keeps import times and memory usage low when you only use one backend.

  ```python
  import sys

  from qilisdk.backends import QiliSim  # neither cudaq nor qutip is imported

  assert "cudaq" not in sys.modules
  assert "qutip" not in sys.modules

  # The optional dependency is imported only on first access of its backend:
  from qilisdk.backends import QutipBackend  # now qutip is imported

  assert "qutip" in sys.modules
  ```
  ([PR #288](https://github.com/qilimanjaro-tech/qilisdk/pull/288))
- The performance of `Model.random_ising()` has been improved, a 50 qubit fully-connected Ising model used to take 30s, it now takes 0.08s. ([PR #297](https://github.com/qilimanjaro-tech/qilisdk/pull/297))
- `Hamiltonian` now has a `draw()` method that renders the Hamiltonian as an interaction graph, alongside the existing `Circuit.draw()` and `Schedule.draw()`. Qubits are laid out with `rustworkx` and drawn as discs split into one slice per local field (labelled with its Pauli type), two-qubit terms become edges whose line style identifies the coupling type, and terms acting on three or more qubits become star-shaped hyperedges. Slice and edge colours encode the term coefficients, as described by the accompanying colour bar. The appearance is controlled with `HamiltonianStyle`, which follows the same themes as the circuit and schedule renderers.

  ```python
  from qilisdk.analog import X, Z
  from qilisdk.utils.visualization.style import HamiltonianStyle

  H = X(0) + 2 * Z(0) - 1.5 * Z(1) + 0.5 * Z(0) * Z(1) + 0.3 * X(0) * X(1)

  H.draw()

  # Pick a layout, split the colour scale between local fields and couplings, and save to disk:
  H.draw(
      HamiltonianStyle(layout="circular", separate_color_scales=True, title="My Hamiltonian"),
      filepath="hamiltonian.png",
  )
  ```
  ([PR #301](https://github.com/qilimanjaro-tech/qilisdk/pull/301))
- A new ClassicalSolver has been added to QiliSDK, allowing classical simulated annealing. This is only supported for QUBO models, and is the classical analogue to quantum annealing. By starting in a hot "temperature" (meaning we accept any possible binary spin flips) and slowly transitioning to a colder "temperature" (meaning we only accept spin flips that lower the energy), in theory we slowly converge towards the global optimum.

  Usage (here a comparison with SCIP, a very fast global solver):

  ```python
  from qilisdk.core import Model
  from qilisdk.utils.classical_solvers import ScipSolver, SimulatedAnnealingSolver
  from time import time

  # Generate the random problem
  nqubits = 30
  model = Model.random_ising(nqubits)

  # Solve with SCIP
  t0 = time()
  sol = ScipSolver().solve(model).objective
  t1 = time()
  print(f"Scip solver found ground state energy {sol} in {t1 - t0:.4f} seconds for {nqubits} bits.")

  # Solve with Simulated Annealing
  t0 = time()
  sol = SimulatedAnnealingSolver().solve(model.to_qubo()).objective
  t1 = time()
  print(f"Simulated annealing found ground state energy {sol} in {t1 - t0:.4f} seconds for {nqubits} bits.")
  ```

  Output on my laptop:
  ```
  Scip solver found ground state energy -28.146801667784096 in 2.3119 seconds for 30 bits.
  Simulated annealing found ground state energy -28.146801667784207 in 0.0171 seconds for 30 bits.
  ``` ([PR #304](https://github.com/qilimanjaro-tech/qilisdk/pull/304))
- Adding model constuctors for randomized problems (previously we only had `Model.random_ising()`):
  - `Model.random_knapsack()`
  - `Model.random_max_cut()`
  - `Model.random_graph_coloring()`
  - `Model.random_travelling_salesman()`

  Usage:

  ```python
  from qilisdk.core import Model

  model = Model.random_knapsack(3)
  ```

  ([PR #312](https://github.com/qilimanjaro-tech/qilisdk/pull/312))
- Added some convenience constructors for Hamiltonians:

  ```python
  from qilisdk.analog import Hamiltonian

  H = Hamiltonian.transverse_field_ising(nqubits=2, x_coefficient=1.3, zz_coefficient=-2)
  H = Hamiltonian.transverse_field(nqubits=2, x_coefficient=1.3)
  H = Hamiltonian.longitudinal_field(nqubits=2, z_coefficient=1.3)
  H = Hamiltonian.ising(nqubits=2, zz_coefficient=2.0)
  H = Hamiltonian.ising_chain(nqubits=4, zz_coefficient=2.0, periodic=True)
  H = Hamiltonian.ising_grid(rows=2, columns=3, zz_coefficient=2.0)
  H = Hamiltonian.heisenberg(nqubits=2, xx_coefficient=1.0, zz_coefficient=0.3)
  ```

  Any coefficient can also be given as a list holding one value per term, rather than a single value
  shared by every term:

  ```python
  H = Hamiltonian.ising(nqubits=3, zz_coefficient=[0.5, -1.0, 2.0])
  ```
  ([PR #315](https://github.com/qilimanjaro-tech/qilisdk/pull/315))
- The ability to sample from a QTensor statevector/density matrix has been added, this uses the same method and output format as the sampling readout:

  ```python
  from qilisdk.core import QTensor

  state = QTensor.ghz(5)
  samples = state.sample(100)
  print(samples)
  ```
  ([PR #328](https://github.com/qilimanjaro-tech/qilisdk/pull/328))
- Added the ability to specify a seed to `Circuit.random()`, rather than relying on the global rng.
  Usage remains the same, except now with the new optional `seed` argument:

  ```python
  from qilisdk.digital import Circuit, X, RX, S, RY, U1, U2, U3, CNOT

  c = Circuit.random(
      nqubits=3,
      single_qubit_gates={X, RX, S, RY, U1, U2, U3},
      two_qubit_gates={CNOT},
      ngates=10,
      seed=42,
  )
  print(c)
  ```
  ([PR #347](https://github.com/qilimanjaro-tech/qilisdk/pull/347))
- The `HardwareEfficientAnsatz` can now be customized as to whether it ends on a rotation or an entangling layer, by default the former, customizable via a new parameter:

  ```python
  from qilisdk.digital.ansatz import HardwareEfficientAnsatz

  ansatz = HardwareEfficientAnsatz(
      nqubits=2,
      layers=2,
      connectivity="Linear",
      structure="grouped",
      final_rotation_layer=False,
  )
  ```

  Note this changes the default behaviour: by default there is now a trailing single-qubit block, so an ansatz has `(layers + 1)` parameterized blocks instead of `layers`. ([PR #352](https://github.com/qilimanjaro-tech/qilisdk/pull/352))
- `CudaqBackend` and `QutipBackend` now check the version of the framework you installed, not just that it is there. CUDA-Q below 0.14.0, QuTiP below 5.2.2 or qutip-qip below 0.4.0 raise `OptionalDependencyError` on first use, naming the version that was found and the one that is needed. These are the versions the test suite runs against. ([PR #453](https://github.com/qilimanjaro-tech/qilisdk/pull/453))
- Added support for Python 3.14. Wheels are published for it, and the test suite, the type checks and the platform builds all run against it. `CudaqBackend` is the one exception: CUDA-Q publishes no Python 3.14 wheels, so it stays unavailable there and asking for it raises the usual `OptionalDependencyError`. Supporting 3.14 raised a few lower bounds to the first release with wheels for it: `numpy>=2.3.2`, `scipy>=1.16.1` and, for the `scip` extra, `pyscipopt>=5.7.0`. ([PR #453](https://github.com/qilimanjaro-tech/qilisdk/pull/453))

## Bugfixes

- A bug has been fixed in which global jump operator noise was expanded as L (x) L rather than two separate jump operators L (x) I and I (x) L, which resulted in global analog noise being applied inconsistently. ([PR #282](https://github.com/qilimanjaro-tech/qilisdk/pull/282))
- Previously in analog simulation in QiliSim if the dt was set to high and the integrator diverged, it returned all zeros. It now raises a warning and returns quiet (i.e. not crashing anything) NaNs.

  Also fixed a bug in which trying to use the adaptive integrator in a quantum reservoir wouldn't be detected correctly. ([PR #287](https://github.com/qilimanjaro-tech/qilisdk/pull/287))
- Fixed a few cases of some parallelized loops using `#pragma omp for` instead of `#pragma omp parallel for`. Whilst this results in 2-3x speedup for those cases, those particular code paths are not currently used, and so instead this is just future-proofing their use. ([PR #305](https://github.com/qilimanjaro-tech/qilisdk/pull/305))
- A bug was fixed in which some `MathematicalMaps` would have identical hashes, and thus some Terms (or anything using `MathematicalMaps` as keys) might have unintentionally combined them. ([PR #307](https://github.com/qilimanjaro-tech/qilisdk/pull/307))
- The expectation value of a Hamiltonian when nshots is specified (i.e. asking for an expectation value with shot noise) is now correctly handled, previously the nshots was silently ignored. ([PR #310](https://github.com/qilimanjaro-tech/qilisdk/pull/310))
- Fixed a bug in which Parameterized gates generated in random circuits had their ranges specified incorrectly so trying to adjust their parameters later would fail. ([PR #347](https://github.com/qilimanjaro-tech/qilisdk/pull/347))
- Previously after creating a QiliSim instance, each simulation would use the same seed for subsequent runs, now the seed is advanced after each run, so the following would produce different outputs (although still reproducible with the same base seed):

  ```python
  backend = QiliSim(execution_config=ExecutionConfig(seed=42))
  results_1 = backend.execute(...)
  results_2 = backend.execute(...)
  # results_1 != results_2
  ```

  If you want the previous behavior, simply create a new backend each time to reset the random generator with a given seed. ([PR #348](https://github.com/qilimanjaro-tech/qilisdk/pull/348))
- Fixed a bug in which Circuits could not be hashed if they contained a measurement.

  Also tweaked the Circuit hash so that it follows the `Circuit.__eq__` method closer with respect to Parameters, such that now both are rounded to the same `atol` when compared. ([PR #353](https://github.com/qilimanjaro-tech/qilisdk/pull/353))
- A bug was fixed in which the qubit resets in the QuantumReservoir QiliSim implementation were being done on the wrong qubits, specifically that trying to target qubit `0` would instead target qubit `nqubits-1` and vice-versa because of a endianness typo. ([PR #358](https://github.com/qilimanjaro-tech/qilisdk/pull/358))
- A bug has been fixed in which decomposed multi-controlled gates produced a wrong unitary, specifically that since it used the square root of certain gates to build the decomposition, so phases were incorrectly ignored. ([PR #361](https://github.com/qilimanjaro-tech/qilisdk/pull/361))
- A bug was fixed in which the topology-aware transpiler applied the initial layout twice, specifically that `SabreLayoutPass` retargeted the circuit onto physical qubits and also recorded the mapping in the transpilation context, so `SabreSwapPass` applied the same mapping again and inserted SWAPs that were not needed. The reported `result.layout` was also keyed on physical labels rather than logical qubits, so reading it could return the wrong qubit or raise an `IndexError`. ([PR #375](https://github.com/qilimanjaro-tech/qilisdk/pull/375))
- Previously if you created a Schedule with `T = 1` and `dt= 0.1`, it would instead make 9 steps with `dt = 0.125`, as opposed to the expected 10 steps with `dt = 0.1`. Now the tlist construction behaves as one would expect, as well as rounding the dt if an integer multiple isn't possible (emitting a warning if so).

  Two things to watch when upgrading: `len(schedule)` and iterating a schedule now give N+1 items instead of N, and `schedule.dt` is now derived so it can differ from the value you passed in.

  ```python
  from qilisdk.analog import PauliX, PauliZ, Schedule

  T = 1.0
  dt = 0.1
  tlist = Schedule.linear(PauliX(0), PauliZ(0), T, dt=dt).tlist
  print(tlist)
  ```
  ([PR #377](https://github.com/qilimanjaro-tech/qilisdk/pull/377))
- A bug was fixed in which `Schedule.eig()` didn't pass nqubits when calling to `Hamiltonian.to_qtensor()`, so if one Hamiltonian had less qubits than the other (i.e. one Hamiltonian was `X(0)` and the other was `X(0) + X(1)`) then there was a mismatch in the array sizes. ([PR #378](https://github.com/qilimanjaro-tech/qilisdk/pull/378))
- Schedules with coefficients that don't span the full time are now kept constant rather than extrapolating. Previously a Schedule like the following would extrapolate it's coefficient to below zero, whilst the user probably expected that it remain at zero. This behavior can be re-enabled by an `extrapolate` arg to Schedule, but by default it's off:

  ```python
  from qilisdk.analog import PauliX, PauliZ, Schedule

  s = Schedule(
      hamiltonians={"driver": PauliX(0).to_hamiltonian(), "problem": PauliZ(0).to_hamiltonian()},
      coefficients={"driver": {0.0: 1.0, 2.0: 0.0}, "problem": {0.0: 0.0, 10.0: 1.0}},
      dt=1.0,
      extrapolate=False,
  )
  s.draw()
  ```

  Now correctly outputs the following, rather than the driver line going below zero as before:

  <img width="1214" height="754" alt="image" src="https://github.com/user-attachments/assets/16ac5553-1941-40eb-aac6-16085ced956c" /> ([PR #381](https://github.com/qilimanjaro-tech/qilisdk/pull/381))
- Printing a Schedule now correctly shows the interpolation type. ([PR #381](https://github.com/qilimanjaro-tech/qilisdk/pull/381))
- Fixed a bug in which integer variables using Bitwise encoding would raise an unnecessary error when doing `Model.to_qubo()`. ([PR #384](https://github.com/qilimanjaro-tech/qilisdk/pull/384))
- Fixed a bug in which simulating parameter perturbations via QiliSim would perturb the original Circuit/Schedule rather than making copies of the Parameters and perturbing those. ([PR #396](https://github.com/qilimanjaro-tech/qilisdk/pull/396))
- QiliSim now handles noise acting on controls correctly: previously if you had noise on qubit 1 and then did a CNOT controlled on qubit 1, the noise would not apply since it only checked for the targets of the gate, not the controls.

  Also fixed qubit-specific noise spreading to all the targets of a multi-target gate: previously if you had noise on qubit 1 and then did a swap between qubits 1 and 2, the noise was applied to both, but it should only be applied to qubit 1.

  Global and per-gate noise is now applied independently to each qubit a gate acts on, instead of as one correlated operator across the targets. ([PR #397](https://github.com/qilimanjaro-tech/qilisdk/pull/397))
- CudaqBackend now handles noise on multi-qubit gates correctly: previously if you had noise on qubit 1 and then did a swap or a CNOT involving qubit 1, the noise was just ignored. Now it is correctly applied to that qubit alone, whether it is a target or a control.

  Global and per-gate noise is now applied independently to each qubit a gate acts on, instead of as one correlated operator across the qubits.

  A global multi-qubit Kraus channel is now applied to any gate acting on that many qubits, rather than only to a gate spanning the whole register. Channels that do not fit the gate are skipped with a warning. ([PR #398](https://github.com/qilimanjaro-tech/qilisdk/pull/398))
- A bug was fixed in which GEQ and LEQ resulted in the same QUBO constraint. ([PR #401](https://github.com/qilimanjaro-tech/qilisdk/pull/401))
- QUBO models now support the use of bounded floats and negative integers. Whilst the encoding of such variables
  existed before, they were over-cautiously disallowed by QUBO, however as long as the variable is bounded and has a finite binary encoding, there is no reason why it cannot be put in QUBO form.

  ```python
  from qilisdk.core import Variable, Domain, Model, GEQ
  from qilisdk.core.variables import Bitwise
  from qilisdk.utils.classical_solvers import BruteForceSolver

  x = Variable("x", Domain.INTEGER, bounds=(-3, 3), encoding=Bitwise)
  m = Model("m")
  m.set_objective(x + 1)
  m.add_constraint("c", GEQ(x, 0))
  q = m.to_qubo()
  sol = BruteForceSolver().solve(q)
  print(sol)
  ```
  ([PR #401](https://github.com/qilimanjaro-tech/qilisdk/pull/401))
- A bug was fixed in which `Schedule.draw()` labelled its plot "Schedule Eigenvalues", but now titles the plot "Schedule Coefficients" (which is what it actually plots). ([PR #451](https://github.com/qilimanjaro-tech/qilisdk/pull/451))
- `Readout.with_*` no longer mutates the specification it is called on. The class documents that each `with_*` builder returns a new `Readout` and leaves the original untouched, but `with_* was setting the sampling slot on `self` and returning it, so a shared base specification was silently modified:

  ```python
  from qilisdk.readout import Readout

  base = Readout()
  sampled = base.with_sampling(nshots=1000)

  print(base.sampling)  # previously the SamplingReadout, now None
  ```

  `with_*` now populates a copy, so `base` stays reusable for building further specifications. ([PR #452](https://github.com/qilimanjaro-tech/qilisdk/pull/452))
- Corrected the lower bound of the `qir` extra. It now needs `pyqir>=0.12.0`, since `to_qir` and `from_qir` use `pyqir.ptr_id`, which does not exist before that release. Missing-extra install hints also name the right extra now, `pip install qilisdk[qir]` rather than the non-existent `qilisdk[pyqir]`. ([PR #453](https://github.com/qilimanjaro-tech/qilisdk/pull/453))
- A number of small bugs have been fixed with the OpenQASM 2 and 3 conversion routines:

   - Registers are no longer assumed to be called "c" and "q" in OpenQASM 2 code.
   - Adjoints are now handled correctly, specifically that they no longer use the unicode dagger symbol which caused problems on reimport.
   - All supported gates now survive a round-trip. ([PR #456](https://github.com/qilimanjaro-tech/qilisdk/pull/456))
- 2D `ExperimentResult.plot()` maps were mirrored whenever a sweep ran downwards, and every 2D map had slightly wrong cell geometry. The plot built its mesh edges with `np.linspace(values.min(), values.max(), len(values) + 1)`, which always ascends, while the data was painted in the order it was measured.

  Any experiment sweeping a parameter from high to low (for example a flux bias ramped down) therefore produced a map flipped about the midpoint of that axis, with correct-looking tick labels and no warning. **Anyone who has published or fitted a figure from a descending sweep should re-plot it.** Only the rendering was affected: the stored data is intact, so re-plotting an existing `ExperimentResult` is enough to recover the correct figure.

  The same edge calculation also treated the first and last swept points as the outer edges of the mesh rather than as cell centres, so `n` points were drawn as `n` cells of width `(n - 1) * step / n`: the axis was compressed and shifted by half a cell, and non-uniformly spaced sweeps (a log sweep, say) were redrawn as an even grid. The error is negligible for a few thousand points but reaches 9% at 11 points.

  Each cell is now centred on the point it was measured at, so descending and non-uniformly spaced sweeps are drawn correctly:

  ```python
  import numpy as np

  from qilisdk.experiments import Dimension, ExperimentResult


  class TwoToneVsFluxBias(ExperimentResult):
      plot_title = "two_tone_vs_flux_bias"


  flux = np.arange(0.515, 0.48, -0.0035)  # a ramp played downwards
  frequency = np.arange(-0.2e9, -0.05e9, 1e6)
  data = np.zeros((len(flux), len(frequency), 2))
  data[0, :, 0] = 50.0  # a feature measured at flux[0] == 0.515

  result = TwoToneVsFluxBias(
      qubit=0,
      averages=1,
      data=data,
      dims=[Dimension(["Flux bias (V)"], [flux]), Dimension(["Frequency (Hz)"], [frequency])],
  )
  result.plot()  # the feature now renders at 0.515, not at 0.480
  ```

  Secondary (twin) axes were fixed alongside: they took their limits from the smallest and largest secondary values, which flipped a secondary axis running opposite to its primary one, and left it misaligned with the primary axis. They are now placed by mapping the primary axis limits onto the secondary values, so both axes label the same positions. ([PR #467](https://github.com/qilimanjaro-tech/qilisdk/pull/467))
- `ExperimentResult.plot()` now lays out the figure before writing it to disk, so a saved plot looks like the one on screen.

  Two separate problems: `_plot_2d` called `tight_layout()` *after* saving, so the file kept the untidied layout while the displayed figure got the tidy one, and `_plot_1d` never called it at all. In both cases a secondary axis label pushed the title off the top of the canvas, so every saved figure with a `twiny`/`twinx` axis came out with its title clipped. Re-saving an affected figure is enough to fix it. ([PR #467](https://github.com/qilimanjaro-tech/qilisdk/pull/467))
- On a 1D `ExperimentResult.plot()` with a secondary x axis, the fit curve was drawn on the secondary axis instead of the primary one, in the secondary axis' coordinates, which placed it far outside the visible range: the fit did not appear at all.

  `add_fit` is handed no axes, so an implementation can only draw on pyplot's current axes, and `Axes.twiny()` had already made the secondary axis current by the time it was called. The fit is now performed before the secondary axis is created, so the current axes is the primary one:

  ```python
  import numpy as np

  from qilisdk.experiments import Dimension, ExperimentResult


  class ResonatorSpectroscopy(ExperimentResult):
      plot_title = "resonator_spectroscopy"

      @staticmethod
      def add_fit(x_values, y_values, initial_guess=None):
          import matplotlib.pyplot as plt

          plt.plot(x_values, y_values, "-", color="red", label="fit")


  frequency = np.linspace(4.0e9, 5.0e9, 8)
  data = np.stack([np.linspace(0.1, 1.0, 8), np.linspace(-0.5, 0.5, 8)], axis=-1)
  result = ResonatorSpectroscopy(
      qubit=0,
      averages=1,
      data=data,
      dims=[Dimension(["Frequency (Hz)", "Flux bias (V)"], [frequency, np.linspace(-1.0, 1.0, 8)])],
  )
  result.plot(fit=True)  # the fit curve is now visible over the data
  ```

  Fitting first also keeps the secondary axis aligned when the fit is evaluated on a grid reaching past the measured points, since the secondary axis is positioned from the primary axis limits and those limits grow to fit the curve. ([PR #467](https://github.com/qilimanjaro-tech/qilisdk/pull/467))

## Improved Documentation

- fixed Mac installation instruction for optional dependencies, changed the background color of the code blocks, and added gradient to per OS tabs. ([PR #302](https://github.com/qilimanjaro-tech/qilisdk/pull/302))

## Deprecations and Removals

- **Breaking change.** Removed `Term`, `Operation`, and `MathematicalMap` from `qilisdk.core.variables`; use `Expression` and the node classes (`Add`, `Mul`, `Pow`, `Constant`, `Sin`, `Cos`, ...) instead, importing them from `qilisdk.core` or `qilisdk.core.expression`. Consequences of the new model: `Mul` no longer auto-distributes, so `x * (y + z)` stays factored until `.expand()` is called (it is no longer structurally equal to `x*y + x*z`); `Expression.degree` raises `NonPolynomialError` for non-polynomial expressions (e.g. non-integer/symbolic powers of a variable, or a function of a variable); `Pow` is now a node built with `**` whose exponent is an `Expression`, so `Pow(x, 2.0)` becomes `x ** 2`; `Inv` is a helper that returns `x ** -1` rather than a class, so `isinstance(expr, Inv)` no longer works; expression nodes are immutable, so `Constant.value`, `Add.args`, `Mul.args`, `Pow.base`, `Pow.exp` and `Function.arg` are read-only; `Variable.term` is renamed to `Variable.expression`; `ComparisonTerm` is renamed to `Comparison` and, with `ComparisonOperation` and the `LT`/`LEQ`/`EQ`/`NEQ`/`GT`/`GEQ` helpers, now lives in the new `qilisdk.core.comparison` module rather than `qilisdk.core.variables` (all of them are still re-exported from `qilisdk.core`); `BaseVariable.evaluate` takes an environment mapping like every other node, so `variable.evaluate(bits)` becomes `variable.evaluate({variable: bits})`; and the YAML serialization tags for symbolic expressions changed, so expression-bearing documents (Schedules, Models, Hamiltonians) serialized by earlier versions will not deserialize. ([PR #226](https://github.com/qilimanjaro-tech/qilisdk/pull/226))
- Removed the concrete calibration experiments from `qilisdk.experiments`, keeping only the generic `ExperimentFunctional`, `ExperimentResult` and `Dimension` base classes. The `RabiExperiment`, `T1Experiment`, `T1SoftSaturationHWLExperiment`, `T2Experiment`, `TwoTonesAtFixedFluxBiasExperiment`, `TwoTonesVsFluxBiasExperiment`, `TwoTonesPulsedSoftExperiment` and `TwoTonesFrequencyVsFluxQdacRampCWExperiment` classes (and their matching `*ExperimentResult` classes).

  The SpeQtrum backend follows the same simplification: the per-experiment payloads, results and job handles collapse into a single generic experiment path. `ExecuteType` now exposes one `EXPERIMENT` member instead of the five experiment-specific ones, `ExecutePayload` carries a single `experiment_payload: ExperimentPayload` field, and `ExecuteResult` a single `experiment_result: ExperimentResult` field. ([PR #300](https://github.com/qilimanjaro-tech/qilisdk/pull/300))
- **Breaking change.** QiliSDK no longer installs CUDA-Q or QuTiP. `CudaqBackend` and `QutipBackend` now work against whatever version of their framework you have installed yourself: `pip install cuda-quantum-cu12` (or `cuda-quantum-cu13`) for `CudaqBackend`, `pip install qutip qutip-qip` for `QutipBackend`. The `qutip` extra is gone, and the `cuda`, `cuda12` and `cuda13` extras now only install the CUDA math libraries that give QiliSim GPU support. Everything else is unchanged: the backends are still imported lazily, and asking for one whose framework is missing still raises `OptionalDependencyError` with an install hint. ([PR #453](https://github.com/qilimanjaro-tech/qilisdk/pull/453))
- **Breaking change.** `CudaBackend` and `CudaSamplingMethod` are now `CudaqBackend` and `CudaqSamplingMethod`, and `qilisdk.backends.cuda_backend` is now `qilisdk.backends.cudaq_backend`, so the names say CUDA-Q, the framework they run on, rather than CUDA, which is what the `cuda12` and `cuda13` extras give QiliSim. The old names still resolve to the new ones and raise a `DeprecationWarning` when used, so existing code keeps working. ([PR #453](https://github.com/qilimanjaro-tech/qilisdk/pull/453))

## Misc

- [PR #291](https://github.com/qilimanjaro-tech/qilisdk/pull/291), [PR #292](https://github.com/qilimanjaro-tech/qilisdk/pull/292), [PR #296](https://github.com/qilimanjaro-tech/qilisdk/pull/296), [PR #357](https://github.com/qilimanjaro-tech/qilisdk/pull/357), [PR #360](https://github.com/qilimanjaro-tech/qilisdk/pull/360), [PR #404](https://github.com/qilimanjaro-tech/qilisdk/pull/404), [PR #444](https://github.com/qilimanjaro-tech/qilisdk/pull/444), [PR #450](https://github.com/qilimanjaro-tech/qilisdk/pull/450), [PR #453](https://github.com/qilimanjaro-tech/qilisdk/pull/453), [PR #465](https://github.com/qilimanjaro-tech/qilisdk/pull/465)


# qilisdk 0.2.1 (2026-07-08)

## Features

- New CudaSamplingMethods - CPU and STATE_VECTOR_MGPU, to tell the CudaBackend to use CPU or multiple GPUs, respectively. Multiple GPU statevector simulation requires a very specific setup, check the latest NVIDIA docs to see what versions of the various libraries they recommend. 

  The performance of post-processing CUDA samples has also been improved. When calculating an observable cost function from samples, previously .get_probabilities() was used which if the results contained a state (as per the output of CUDA dynamics), would be 2^n values, rather than just the number of samples. ([PR #217](https://github.com/qilimanjaro-tech/qilisdk/pull/217))
- Added a new analog simulation method to QiliSim - variational annealing, based on [this paper](https://arxiv.org/pdf/2403.05147) . This method supports any annealing schedule that transitions from an all X start to an Ising model, and  can offer big performance gains for larger numbers of qubits.

  For a fully connected uniform Ising model of 60 qubits, it can give a solution within 99% of the optimum in around 5 seconds:

  ```python
  from time import time
  from qilisdk.backends import QiliSim, AnalogMethod
  from qilisdk.readout import Readout
  from qilisdk.functionals import AnalogEvolution
  from qilisdk.analog import Schedule, X, Z
  from qilisdk.core import InitialState

  # Parameters to try tweaking
  nqubits = 60
  nsteps = 500
  T = 300.0
  order = 1
  shots = 100
  warmups = 100

  # Create the initial and final Hamiltonians
  Hx = -sum(X(i) for i in range(nqubits))
  Hz = 0
  for i in range(nqubits):
      for j in range(i + 1, nqubits):
          Hz += Z(i) * Z(j)

  # Set up the evolution
  dt = T / nsteps
  schedule = Schedule.linear(Hx, Hz, T, dt)
  analog = AnalogEvolution(schedule=schedule, initial_state=InitialState.UNIFORM)
  readout = Readout().with_expectation([Hz])

  # Initialize the backend with this new method
  backend = QiliSim(
      analog_simulation_method=AnalogMethod.variational_annealing(order=order, shots=shots, warmups=warmups)
  )

  # Run it
  print("Running evolution for nqubits =", nqubits, "and nsteps =", nsteps)
  t0 = time()
  results = backend.execute(analog, readout)
  t1 = time()
  print(f"Execution time: {t1 - t0} seconds")
  print(results)  # Optimum is -(nqubits / 2) if nqubits is even
  ```

  The speed and accuracy are controlled by a number of parameters:
   - the `order` of the ansatz, 1 for quick fast results like the above case, 2 and above for a more expressive (but slower) ansatz
   - the number of monte carlo `shots`
   - the number of monte carlo `warmups`

  The usual things apply as with the other analog simulation backends, a longer time `T` and more a smaller `dt` mean a better evolution. ([PR #220](https://github.com/qilimanjaro-tech/qilisdk/pull/220))
- More MathematicalMaps have been added: `Exp`, `Log`, `Tan`, `Sqrt`, `Inv`, `Abs`, `Pow`, to allow for more expressive Terms. ([PR #224](https://github.com/qilimanjaro-tech/qilisdk/pull/224))
- A number of constructors for Model representing common optimization problems have been added:

   - Model.random_ising()
   - Model.knapsack(values, weights, max_weight, label)
   - Model.max_cut(edges, weights, label)
   - Model.graph_coloring(graph, num_colors, label)
   - Model.travelling_salesman(edges, distances, label)
   - Model.factoring(n, label)
 
  To help test these binary models, a ``BruteForceSolver`` class has been added that allows a global search for the optimum to help to know what the quantum optimization should achieve. This solver is of course only for small problems as it is exponential in the worst case (as with all of these NP-hard problems).

  These can be all be used to help simplify the common optimization workflow, so that now to set up an annealing job for a randomized Ising model looks like:

  ```python
  from qilisdk.analog import Schedule, X
  from qilisdk.core import QTensor, Model
  from qilisdk.backends import QiliSim
  from qilisdk.functionals import AnalogEvolution
  from qilisdk.readout import Readout
  from qilisdk.utils.classical_solvers import BruteForceSolver

  model = Model.random_ising(num_variables=5, label="Random Ising")
  print(model)
  print("Brute forced solution:", BruteForceSolver().solve(model))

  # Define total time and timestep
  T = 100.0
  steps = 1000

  # Define Hamiltonians
  Hz = model.to_qubo().to_hamiltonian()
  nqubits = Hz.nqubits
  Hx = -sum(X(i) for i in range(nqubits))

  # Set up the schedule, initial state, analog evolution, and readout
  analog_evolution = AnalogEvolution(
      schedule=Schedule.linear(Hx, Hz, T, dt=T / steps),
      initial_state=QTensor.uniform(nqubits),
  )
  readout = Readout().with_expectation([Hz])

  # Execute the analog evolution
  print("Executing analog evolution...")
  results = QiliSim().execute(analog_evolution, readout)
  print(results)
  ```
  ([PR #225](https://github.com/qilimanjaro-tech/qilisdk/pull/225))
- Two new `Schedule` constructors have been added: `Schedule.constant()` and `Schedule.linear_list()`.

  Schedule.constant(hamiltonian, total_time, dt) allows for quickly defining the time evolution of a fixed Hamiltonian.

  Schedule.linear_list(list_of_hamiltonians, total_time, dt) allows for the definition of a schedule in which one does a linear ramp between successive Hamiltonians. The coefficients look like the following:

  <img width="1212" height="753" alt="image" src="https://github.com/user-attachments/assets/f512c435-3524-478c-bf0e-ef90f80c3954" />

  Usage is the same as with the other Schedule constructors:

  ```python
  from qilisdk.analog import Schedule, X, Z

  nqubits = 3
  H1 = -sum(X(i) for i in range(nqubits))
  H2 = sum(Z(i) for i in range(nqubits))
  H3 = sum(Z(i) * Z((i + 1) % nqubits) for i in range(nqubits))

  schedule_constant = Schedule.constant(H1, total_time=10.0, dt=0.01)
  schedule_constant.draw()

  schedule_list = Schedule.chained_linear([H1, H2, H3], total_time=10.0, dt=0.01)
  schedule_list.draw()
  ```
  ([PR #228](https://github.com/qilimanjaro-tech/qilisdk/pull/228))
- The plotting functions for the experiment classes have been updated:
  - fitting is now supported for most experiment types and can be toggled on/off
  - each of the experiment plots can also be done in dB if requested
  - the tests have been updated to use data that more accurately represents the experiment
  - units for various quantities have been added

  Usage remains the same as before, but now with optional parameters `fit` and `db`:
  
  ```python
  experiment_result.plot(db=True, fit=False)
  ```

  ([PR #230](https://github.com/qilimanjaro-tech/qilisdk/pull/230))
- Trotterization performance has been improved, done by optimizing the commutator checks. Trotterizing an 100-step X to ZZ schedule for 20 qubits previously took around 5 seconds, with this change it now takes around 0.2 seconds. ([PR #243](https://github.com/qilimanjaro-tech/qilisdk/pull/243))
- Support has been added for the SciPy global optimizers: `direct`, `dual_annealing`, `differential_evolution`, `shgo` and `basinhopping`, as per https://docs.scipy.org/doc/scipy/tutorial/optimize.html#global-optimization. They are quite slow, but they are guarenteed to find the global minimum, useful for testing small variational programs and ensuring that the ansatz covers the true solution. Usage is the same as choosing any other SciPy optimizer:

  ```python
  from qilisdk.optimizers.scipy_optimizer import SciPyOptimizer

  optimizer = SciPyOptimizer(method="shgo")
  ```
  ([PR #250](https://github.com/qilimanjaro-tech/qilisdk/pull/250))

## Bugfixes

- Fixed a bug in which the `CudaBackend` would crash if the user requested expectation values or a state from an MPS or tensor simulation. Now an error is correctly raised, telling the user to use sampling instead. This information has also been added to the docs. ([PR #221](https://github.com/qilimanjaro-tech/qilisdk/pull/221))
- Fixed a bug in the `QiliSim` matrix-free digital simulator where applying a complex, non-symmetric single-qubit gate (such as `U2` or `U3`) to a *mixed* density matrix computed `U·ρ·U*` (complex conjugate) instead of `U·ρ·U†` (conjugate transpose). This produced a non-Hermitian state and could raise a spurious "imaginary expectation value" error. Real-symmetric gates (`X`, `Z`, `H`) and diagonal gates (`S`, `T`) were unaffected. This most commonly surfaced in `QuantumReservoir` runs, where resetting a qubit turns the state mixed before the next layer's input-encoding gate is applied. ([PR #227](https://github.com/qilimanjaro-tech/qilisdk/pull/227))
- `ExperimentResult` can now be printed without error, previously it was using the `FunctionalResult` `__repr__` (since it inherits from `FunctionalResult`), but now it has its own dedicated print. ([PR #237](https://github.com/qilimanjaro-tech/qilisdk/pull/237))
- Fixed a bug in which the shots were not set as expected for the new Variational Annealing method. ([PR #247](https://github.com/qilimanjaro-tech/qilisdk/pull/247))
- The precision for CUDA-Q is now set correctly based on the QiliSDK precision setting. ([PR #258](https://github.com/qilimanjaro-tech/qilisdk/pull/258))
- A bug regarding QuTiP matrices being cast to dense unnecessarily has been fixed, reducing the conversion overhead. ([PR #258](https://github.com/qilimanjaro-tech/qilisdk/pull/258))
- Fixed a bug in which the default gate time was not being set correctly in QiliSim, as well as improving how per-gate noise is handled. ([PR #262](https://github.com/qilimanjaro-tech/qilisdk/pull/262))

## Improved Documentation

- The new logos for QiliSDK and QiliSim have been added to the documentation. ([PR #244](https://github.com/qilimanjaro-tech/qilisdk/pull/244))
- Examples demonstrating `Schedule.draw_eigenvalues()` have been added to the docs, in the `Schedule` module reference as well as the annealing tutorial. ([PR #261](https://github.com/qilimanjaro-tech/qilisdk/pull/261))

## Misc

- [PR #223](https://github.com/qilimanjaro-tech/qilisdk/pull/223), [PR #229](https://github.com/qilimanjaro-tech/qilisdk/pull/229), [PR #232](https://github.com/qilimanjaro-tech/qilisdk/pull/232), [PR #235](https://github.com/qilimanjaro-tech/qilisdk/pull/235), [PR #236](https://github.com/qilimanjaro-tech/qilisdk/pull/236), [PR #246](https://github.com/qilimanjaro-tech/qilisdk/pull/246), [PR #248](https://github.com/qilimanjaro-tech/qilisdk/pull/248), [PR #251](https://github.com/qilimanjaro-tech/qilisdk/pull/251), [PR #256](https://github.com/qilimanjaro-tech/qilisdk/pull/256), [PR #257](https://github.com/qilimanjaro-tech/qilisdk/pull/257), [PR #263](https://github.com/qilimanjaro-tech/qilisdk/pull/263), [PR #328](https://github.com/qilimanjaro-tech/qilisdk/pull/328), [PR #328](https://github.com/qilimanjaro-tech/qilisdk/pull/328)


# qilisdk 0.2.0 (2026-05-26)

## Features

- Added quantum reservoir computing support through the new`QuantumReservoir`, `ReservoirLayer`, and `ReservoirInput` APIs. Backends can now execute reservoir workflows with per-layer inputs, optional pre/post encoding stages, and optional intermediate/final state output.

  Example:

  ```python
  from qilisdk.analog import Schedule, Z
  from qilisdk.backends import QiliSim
  from qilisdk.core import ket
  from qilisdk.digital import Circuit, RX
  from qilisdk.functionals import QuantumReservoir, ReservoirInput, ReservoirLayer
  from qilisdk.readout import Readout

  theta = ReservoirInput("res_in", 0.0)
  pre = Circuit(1)
  pre.add(RX(0, theta=theta))

  layer = ReservoirLayer(
      evolution_dynamics=Schedule(
          hamiltonians={"h": Z(0)},
          coefficients={"h": {(0.0, 1.0): 1.0}},
          dt=0.1,
      ),
      input_encoding=pre,
  )

  reservoir = QuantumReservoir(
      initial_state=ket(0),
      reservoir_layer=layer,
      input_per_layer=[{"res_in": 0.1}, {"res_in": 0.4}],
  )

  result = QiliSim().execute(reservoir, Readout().with_expectation([Z(0)]))
  print(result.get_expectation_values())
  ```
  ([PR #143](https://github.com/qilimanjaro-tech/qilisdk/pull/143))
- Noise models are now supported in QiliSim. Usage is the same as with CudaBackend:
  ```python
  from qilisdk.digital import Circuit, X
  from qilisdk.noise import NoiseModel, BitFlip
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.backends import QiliSim
  from qilisdk.readout import Readout

  circuit = Circuit(nqubits=1)
  circuit.add(X(0))

  noise_model = NoiseModel()
  noise_model.add(BitFlip(probability=0.5))

  backend = QiliSim(noise_model=noise_model)
  result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(100))
  ```
  ([PR #146](https://github.com/qilimanjaro-tech/qilisdk/pull/146))
- CUDA 13 is now officially supported alongside CUDA 12, and the optional dependency system has been refactored to support these mutually exclusive CUDA variants in a clean and explicit way. The internal optional-import mechanism now supports "ANY-of" dependency groups, allowing the `cuda` feature to be satisfied by either the CUDA 12 or CUDA 13 distribution. If neither is installed, CUDA symbols (e.g., `CudaBackend`) resolve to informative stubs that raise an `OptionalDependencyError` with clear installation instructions indicating the valid extras.

  Two new mutually exclusive extras are introduced:

  * `cuda12` → installs the CUDA 12 backend stack
  * `cuda13` → installs the CUDA 13 backend stack

  For convenience, aggregated extras are also provided:

  * `all-cu12` → installs all optional features plus CUDA 12
  * `all-cu13` → installs all optional features plus CUDA 13

  For backwards compatibility, the legacy `cuda` and `all` specifiers are temporarily preserved and default to CUDA 12:

  * `cuda` → aliases to `cuda12`
  * `all` → equivalent to `all-cu12`

  This ensures existing environments and CI pipelines continue to work unchanged while users transition to explicit CUDA version selection. Conflicts between incompatible extras (e.g., `cuda12` vs `cuda13`, `all-cu12` vs `all-cu13`) are enforced via `uv` configuration to prevent invalid combinations.

  User installation examples:

  * Core only (no CUDA):
    `pip install qilisdk`

  * CUDA 12 (explicit):
    `pip install "qilisdk[cuda12]"`
    or
    `uv sync --extra cuda12`

  * CUDA 13 (explicit):
    `pip install "qilisdk[cuda13]"`
    or
    `uv sync --extra cuda13`

  * Full stack with CUDA 12:
    `pip install "qilisdk[all-cu12]"`
    or
    `uv sync --extra all-cu12`

  * Full stack with CUDA 13:
    `pip install "qilisdk[all-cu13]"`
    or
    `uv sync --extra all-cu13`

  * Backwards-compatible installs (defaulting to CUDA 12):
    `pip install "qilisdk[cuda]"`
    `pip install "qilisdk[all]"`

  Developer installation examples:

  * Development + CUDA 12:
    `uv sync --group dev --extra cuda12`
    or
    `pip install -e ".[dev,cuda12]"`

  * Development + CUDA 13:
    `uv sync --group dev --extra cuda13`
    or
    `pip install -e ".[dev,cuda13]"`

  * Development without CUDA (CPU-only CI):
    `uv sync --group dev`

  ([PR #154](https://github.com/qilimanjaro-tech/qilisdk/pull/154))
- Added a composable digital circuit transpilation framework centered around `CircuitTranspiler` and concrete implemetations of `CircuitTranspilerPass`. The new transpiler is intentionally thin: it executes an ordered list of non-mutating passes, resets shared state for every `transpile()` call, and returns a `CircuitTranspilerResult` that exposes the transpiled circuit through `circuit`, the per-pass outputs through `intermediate_results`, the final user-facing logical-to-physical mapping through `layout`, and any pass-level diagnostics through `metrics`.

  The default transpiler has two modes. Without topology information, `CircuitTranspiler.default()` builds a local-rewrite pipeline made of `DecomposeMultiControlledGatesPass`, `CancelIdentityPairsPass`, `DecomposeToCanonicalBasisPass`, and `FuseSingleQubitGatesPass`. This path is meant for basis normalization and cheap circuit cleanup without introducing device-specific constraints. When a topology is provided, the default pipeline becomes hardware-aware: it performs the same decomposition and simplification steps first, then applies layout and routing (`SabreLayoutPass` plus `SabreSwapPass` when no mapping is given, or `CustomLayoutPass` when a user mapping is supplied), and finally runs canonical decomposition and single-qubit fusion again so any routing artefacts are pushed back into the requested gate basis.

  `DecomposeMultiControlledGatesPass` handles the structural lowering of multi-controlled single-qubit operations before any basis work is attempted. Gates such as `X(2).controlled(0, 1)` are recursively rewritten into equivalent sequences containing only single-control operations, square roots of the target gate, their adjoints, and auxiliary controlled Pauli-X operations. Single-control gates are left unchanged, while controlled versions of multi-qubit payloads are rejected explicitly, which keeps later passes focused on 1Q/2Q synthesis only.

  `CancelIdentityPairsPass` performs fixed-point cancellation of gates whose product is the identity up to global phase, even when those gates are separated by operations on disjoint qubits. It removes explicit `I` gates immediately, recognizes self-inverse primitives such as `H`, `X`, `Y`, `Z`, `CNOT`, `CZ`, and `SWAP`, cancels parametric inverses such as `RX(theta)` with `RX(-theta)` and `U3(theta, phi, gamma)` with `U3(-theta, -gamma, -phi)`, understands `Adjoint(...)` wrappers and controlled inverse pairs, and falls back to matrix-based matching for custom gates that expose a unitary. Measurements and gates without a matrix act as barriers on the qubits they touch, so the pass stays conservative around non-unitary or opaque operations.

  `DecomposeToCanonicalBasisPass` is responsible for basis normalization. It maps supported one-qubit gates into either a `U3` basis or an `RX`/`RY`/`RZ` basis, depending on `single_qubit_basis`, and rewrites two-qubit structure into either `CNOT`-based or `CZ`-based entangling skeletons, depending on `two_qubit_basis`. In practice this means `H`, `X`, `Y`, `Z`, `U1`, `U2`, arbitrary one-qubit `BasicGate` instances, `CNOT`, `CZ`, `SWAP`, single-control controlled one-qubit gates, `Adjoint(...)`, and one-qubit `Exponential(...)` gates can all be rewritten into a circuit containing only the chosen 1Q basis, the chosen 2Q entangler, and measurements. Multi-controlled gates are deliberately out of scope here and are expected to be lowered by `DecomposeMultiControlledGatesPass` first.

  `FuseSingleQubitGatesPass` then compresses maximal adjacent runs of one-qubit unitary gates on each wire into a basis-respecting sequence. In `SingleQubitGateBasis.U3` mode, each fused run is emitted as a single `U3`. In `SingleQubitGateBasis.RxRyRz` mode, the pass emits compact axis-aligned rotations when the fused unitary is recognizable as pure `RX`, `RY`, or `RZ`, and otherwise falls back to a canonical `RZ-RY-RZ` realization. Multi-qubit gates, measurements, and any unsupported or non-unitary operations flush pending fusion on the affected qubits, so gate order and circuit semantics are preserved.

  The topology-aware passes cover both automatic placement and user-directed placement. `SabreLayoutPass` is a layout-only pass that chooses a logical-to-physical mapping with a SABRE-style heuristic using a front layer, a bounded look-ahead set, randomized trials, and a light decay penalty to avoid thrashing. It retargets the entire circuit to physical qubits, can enlarge the returned circuit to the device size, and records the selected initial layout in the shared context. `SabreSwapPass` starts from either an explicit `initial_layout`, the layout already present in the context, or a default identity-style placement, and then inserts SWAPs so every emitted two-qubit gate acts on an edge of the topology while preserving the original gate order. It stores the routed final layout in `result.layout` and exposes `swap_count` through `result.metrics`. `CustomLayoutPass` is the deterministic alternative for users who already know where logical qubits should live: it validates that the mapping covers every logical qubit exactly once, is injective, and only references physical qubits in the topology; it then retargets the circuit to the requested physical qubits and, when necessary, inserts shortest-path SWAPs and immediately undoes them so later operations remain pinned to the user-requested mapping.

  Changing the target basis is now a one-line configuration change on the default transpiler. The example below requests an `RX`/`RY`/`RZ` one-qubit basis and `CZ` as the only two-qubit entangler, so the final circuit contains only those basis gates plus measurements:

  ```python
  from qilisdk.digital import CNOT, H, Circuit
  from qilisdk.digital.circuit_transpiler import CircuitTranspiler
  from qilisdk.digital.circuit_transpiler_passes import SingleQubitGateBasis, TwoQubitGateBasis

  circuit = Circuit(2)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))

  transpiler = CircuitTranspiler.default(
      single_qubit_basis=SingleQubitGateBasis.RxRyRz,
      two_qubit_basis=TwoQubitGateBasis.CZ,
  )
  result = transpiler.transpile(circuit)

  assert all(gate.name in {"RX", "RY", "RZ", "CZ"} for gate in result.circuit.gates)
  ```

  Supplying a topology activates layout and routing automatically. The topology can be provided either as a `rustworkx.PyGraph` or as a simple edge list, and the transpiler will return both the routed circuit and routing diagnostics:

  ```python
  from qilisdk.digital import CZ, Circuit
  from qilisdk.digital.circuit_transpiler import CircuitTranspiler

  circuit = Circuit(3)
  circuit.add(CZ(0, 2))

  transpiler = CircuitTranspiler.default(topology=[(0, 1), (1, 2)])
  result = transpiler.transpile(circuit)

  print(result.layout)  # final logical -> physical mapping after routing
  print(result.metrics["swap_count"])
  ```

  If you want to pin logical qubits to specific physical locations, pass `qubit_mapping` together with the topology. In this mode the transpiler uses `CustomLayoutPass`, keeps the reported final layout equal to the user mapping, and routes non-adjacent two-qubit interactions with temporary SWAPs under the hood:

  ```python
  from qilisdk.digital import CZ, RX, Circuit
  from qilisdk.digital.circuit_transpiler import CircuitTranspiler

  circuit = Circuit(2)
  circuit.add(RX(0, theta=0.5))
  circuit.add(CZ(0, 1))

  transpiler = CircuitTranspiler.default(
      topology=[(0, 1), (1, 2)],
      qubit_mapping={0: 2, 1: 0},
  )
  result = transpiler.transpile(circuit)

  assert result.layout == {0: 2, 1: 0}
  assert result.circuit.nqubits == 3
  ```

  The pipeline is also fully customizable, which makes it easy to build a transpiler that only performs the stages you want and then inspect the circuit produced after each stage. In the example below, the transpiler lowers multi-controlled gates, removes trivial inverse pairs, canonicalizes everything to a `CZ` + `U3` basis, and finally fuses one-qubit runs; the returned `intermediate_results` preserve the per-pass circuit snapshots in execution order:

  ```python
  from qilisdk.digital import Controlled, X, Circuit
  from qilisdk.digital.circuit_transpiler import CircuitTranspiler
  from qilisdk.digital.circuit_transpiler_passes import (
      CancelIdentityPairsPass,
      DecomposeMultiControlledGatesPass,
      DecomposeToCanonicalBasisPass,
      FuseSingleQubitGatesPass,
      SingleQubitGateBasis,
      TwoQubitGateBasis,
  )

  circuit = Circuit(3)
  circuit.add(Controlled(0, 1, basic_gate=X(2)))

  transpiler = CircuitTranspiler(
      pipeline=[
          DecomposeMultiControlledGatesPass(),
          CancelIdentityPairsPass(),
          DecomposeToCanonicalBasisPass(
              single_qubit_basis=SingleQubitGateBasis.U3,
              two_qubit_basis=TwoQubitGateBasis.CZ,
          ),
          FuseSingleQubitGatesPass(single_qubit_basis=SingleQubitGateBasis.U3),
      ]
  )
  result = transpiler.transpile(circuit)

  print([step.name for step in result.intermediate_results])
  print(result.circuit)
  ```
  ([PR #164](https://github.com/qilimanjaro-tech/qilisdk/pull/164))
- Refactored the QiliSim backend configuration API around typed Pydantic models and aligned docs/tests with the new usage.

  Main changes:

  * Introduced structured QiliSim configuration models:
    * `AnalogMethod` (with `integrator`, `arnoldi`, and `direct` builders)
    * `DigitalMethod` (with `state_vector` builder)
    * `ExecutionConfig` (threading and RNG seed controls)
    * `MonteCarloConfig` (trajectory control for Monte Carlo mode)
  * Updated `QiliSim` initialization to accept:
    * `analog_simulation_method`
    * `digital_simulation_method`
    * `execution_config`
    instead of many flat constructor parameters.
  * Added `QiliSim.get_config()` and kept `solver_params` as a backward-compatible alias.
  * Fixed solver configuration wiring so execution paths use the refactored internal config dictionary.
  * Expanded docstrings for new and affected methods/classes, including:
    * per-field `Field(description=...)` metadata for Pydantic model fields
    * top-level model parameter documentation for better IDE hover help
    * classmethod argument documentation aligned with field descriptions.
  * Updated backend documentation (`docs/fundamentals/backends.rst`) to describe the new configuration objects and provide an updated configuration example.
  * Updated and expanded QiliSim unit/integration tests to validate:
    * new configuration builders and validation behavior
    * new backend construction patterns using `ExecutionConfig`/`AnalogMethod`/`DigitalMethod`/`MonteCarloConfig`
    * compatibility of shared backend integration suites with the new API.

  ([PR #165](https://github.com/qilimanjaro-tech/qilisdk/pull/165))
- Matrix-free methods have been added to QiliSim. This is now the default simulation method for circuit sampling, so without changing your workflow you should notice performance and memory improvements. ([PR #167](https://github.com/qilimanjaro-tech/qilisdk/pull/167))
- QTensor has been moved to C++, giving increased performance.

  The interface remains almost exactly the same, the only change being that now `QTensor * QTensor` does element-wise multiplication, for matrix multiplication please change to using `QTensor @ QTensor`. ([PR #168](https://github.com/qilimanjaro-tech/qilisdk/pull/168))
- Added an about() method to QiliSDK, as in Qililab, to output useful information about the installation to aid in debugging. ([PR #170](https://github.com/qilimanjaro-tech/qilisdk/pull/170))
- Almost all QiliSDK objects can now be printed (i.e. print(thing)) to show details about the object. ([PR #171](https://github.com/qilimanjaro-tech/qilisdk/pull/171))
- Restructured the functionals and results system with a decoupled, type-safe readout architecture.

  **Breaking Changes**

  - **`Sampling` renamed to `DigitalPropagation`**: The functional now takes only a `circuit` argument. Shot count is specified via readout.
  - **`TimeEvolution` renamed to `AnalogEvolution`**: The functional now takes `schedule`, `initial_state`, and `store_intermediate_results`. Observables and shot count are specified via readout.
  - **`SamplingResult` and `TimeEvolutionResult` removed**: All primitive functionals now return a unified `FunctionalResult`.
  - **`backend.execute()` now requires a `readout` parameter**: A `Readout` specification is passed at execution time instead of being bundled into the functional.

  **New Readout System**

  A new `qilisdk.readout` module provides the `Readout` builder and three readout types.
  Build a specification by chaining `with_*` methods and pass it to `backend.execute()`:

  ```python
  from qilisdk.analog import Z
  from qilisdk.readout import Readout
  from qilisdk.backends import QiliSim
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.digital import Circuit

  backend = QiliSim()
  functional = DigitalPropagation(Circuit(2))

  result = backend.execute(functional, readout=Readout().with_sampling(nshots=1000))
  result = backend.execute(functional, readout=Readout().with_expectation(observables=[Z(0)]))
  result = backend.execute(functional, readout=Readout().with_state_tomography())

  # Multiple readout types can be combined in a single execution
  result = backend.execute(
      functional,
      readout=Readout().with_sampling(nshots=500).with_expectation(observables=[Z(0)]),
  )
  ```

  The three readout types are:

  - `Readout().with_sampling(nshots)`: sample in the computational basis and collect bitstring counts.
  - `Readout().with_expectation(observables, nshots=0)`: compute `⟨ψ|O|ψ⟩` for each observable (`nshots=0` uses the exact state-vector inner product).
  - `Readout().with_state_tomography()`: return the full quantum state vector.

  **Type-Safe Results**

  `Readout` carries generic type parameters `S`, `E`, `T` that track which readout slots are populated.
  `backend.execute()` propagates these to the returned `FunctionalResult`, so the type checker knows
  which result fields are present without runtime guards:

  ```python
  from qilisdk.analog import Z
  from qilisdk.readout import Readout

  # result.sampling is SamplingReadoutResult — type checker knows this, no Optional guard needed
  result = backend.execute(functional, readout=Readout().with_sampling(nshots=1000))
  top2 = result.sampling.get_probabilities(n=2)

  # result.expectation is ExpectationReadoutResult — type checker knows this
  result = backend.execute(functional, readout=Readout().with_expectation(observables=[Z(0)]))
  evs = result.expectation.expectation_values
  ```

  **Migration Guide**

  **Before (digital circuit sampling):**

  ```python
  from qilisdk.functionals import Sampling

  sampling = Sampling(circuit=circuit, nshots=500)
  result = backend.execute(sampling)
  print(result.samples)
  ```

  **After:**

  ```python
  from qilisdk.functionals import DigitalPropagation
  from qilisdk.readout import Readout

  functional = DigitalPropagation(circuit)
  result = backend.execute(functional, readout=Readout().with_sampling(nshots=500))
  print(result.get_samples())
  ```

  **Before (analog time evolution):**

  ```python
  from qilisdk.functionals import TimeEvolution

  te = TimeEvolution(schedule=schedule, initial_state=psi0, observables=[Z(0)], nshots=100)
  result = backend.execute(te)
  print(result.expected_values)
  ```

  **After:**

  ```python
  from qilisdk.analog import Z
  from qilisdk.functionals import AnalogEvolution
  from qilisdk.readout import Readout

  evolution = AnalogEvolution(schedule=schedule, initial_state=psi0)
  result = backend.execute(evolution, readout=Readout().with_expectation(observables=[Z(0)]).with_state_tomography())
  print(result.expectation_values)
  ```

  **Before (variational program):**

  ```python
  vp = VariationalProgram(functional=Sampling(ansatz), optimizer=opt, cost_function=cost_fn)
  result = backend.execute(vp)
  ```

  **After:**

  ```python
  from qilisdk.readout import Readout

  vp = VariationalProgram(functional=DigitalPropagation(ansatz), optimizer=opt, cost_function=cost_fn)
  result = backend.execute(vp, readout=Readout().with_sampling(nshots=1000))
  ```

  **Result Properties**

  The unified `FunctionalResult` provides convenience shortcuts:

  - `get_samples`: shot counts (`with_sampling`)
  - `get_probabilities`: measurement probabilities (`with_sampling` or `with_state_tomography`)
  - `get_state`: full quantum state (`with_state_tomography`)
  - `get_expectation_values`: list of expectation values (`with_expectation`)
  - `intermediate_samples`, `intermediate_probabilities`, `intermediate_states`, `intermediate_expectation_values`: per-step lists when `store_intermediate_results=True`

  Typed forwarding properties (`result.sampling`, `result.expectation`, `result.state_tomography`) return the raw result objects and are preferred for production code.

  **Other Changes**

  - Added a `Readout` documentation page covering the builder pattern, all three readout types, result access, intermediate results, and a complete end-to-end example.
  - Added QiliSim C++ backend support for `DigitalPropagation`, `AnalogEvolution`, and `QuantumReservoir`.
  - Added CUDA and QuTiP backend support for the new readout system.
  - Updated SpeQtrum cloud submission (`SpeQtrum.submit`) to accept `Readout`.
  - Updated all documentation to reflect the new structure.

  ([PR #175](https://github.com/qilimanjaro-tech/qilisdk/pull/175))
- `Gate.matrix` is now a cached property instead of a stored instance attribute. This considerably reduces serialization size by excluding the matrix from YAML output. ([PR #177](https://github.com/qilimanjaro-tech/qilisdk/pull/177))
- Added a method to plot a single-qubit QTensor state on the Bloch sphere:
  ```
  from qilisdk.core import QTensor
  state = QTensor.ket(0)
  state.draw()
  ```
  ([PR #179](https://github.com/qilimanjaro-tech/qilisdk/pull/179))
- QiliSim now supports mid-circuit measurements. Additionally, partial samples are now returned as "11_0", where a "_" indicates that the qubit wasn't measured. Usage:

  ```python
  from qilisdk.digital import Circuit, X, M
  from qilisdk.backends import QiliSim
  from qilisdk.readout import Readout
  from qilisdk.functionals import DigitalPropagation

  c = Circuit(2)
  c.add(X(0))
  c.add(M(0))
  c.add(X(0))
  c.add(M(0))
  c.add(M(1))

  results = QiliSim().execute(DigitalPropagation(c), Readout().with_sampling(1000))
  print(results)
  ```
  ([PR #185](https://github.com/qilimanjaro-tech/qilisdk/pull/185))
- Added a new QTensor constructor to allow users to easily construct a uniform superposition state of a certain number of qubits:

  ```python
  from qilisdk.core import QTensor

  state = QTensor.uniform(2)
  ```
  ([PR #186](https://github.com/qilimanjaro-tech/qilisdk/pull/186))
- QiliSim's default analog simulator - integrator - has been optimized and now offers around 4x performance for the same number of steps.

  A new analog simulation method has also been added: adaptive_integrator, capable of speeding up when the problem is easy and slowing down when precision is needed. It does this using a Dormand-Prince-style RK45 method. For some cases this can offer a speedup, but the main advantage is that the user doesn't have to choose their dt carefully. Usage is as follows:

  ```python
  from qilisdk.backends import QiliSim, AnalogMethod

  backend = QiliSim(
      analog_simulation_method=AnalogMethod.adaptive_integrator(tol=0.01),
  )
  ```
  ([PR #188](https://github.com/qilimanjaro-tech/qilisdk/pull/188))
- Several init methods to simplify the construction of basic Schedules have been added:

  ```python
  from qilisdk.analog import Schedule, X, Z

  H1 = X(0)
  H2 = Z(0)
  T = 10
  dt = 0.1

  schedule = Schedule.linear(H1, H2, T, dt)
  schedule = Schedule.quadratic(H1, H2, T, dt)
  schedule = Schedule.polynomial(H1, H2, T, dt, 5)
  schedule = Schedule.sinusoidal(H1, H2, T, dt)
  ```
  ([PR #190](https://github.com/qilimanjaro-tech/qilisdk/pull/190))
- You can now generate a plot of the eigenspectrum of a Schedule for small (i.e. less than 7 qubits) systems.
  This can also be combined with simulation data to visualize how the state evolves.
  Usage is as follows:

  ```python
  from qilisdk.backends import QiliSim, AnalogMethod
  from qilisdk.readout import Readout
  from qilisdk.functionals import AnalogEvolution
  from qilisdk.analog import Schedule, X, Z
  from qilisdk.core import QTensor, Interpolation

  nqubits = 5
  T = 10.0
  dt = 0.1
  Hx = -sum(X(i) for i in range(nqubits))
  Hz = sum(Z(i) * Z((i + 1) % nqubits) for i in range(nqubits))
  schedule = Schedule(
      hamiltonians={"driver": Hx, "problem": Hz},
      coefficients={
          "driver": {(0.0, T): lambda t: 1 - t / T},
          "problem": {(0.0, T): lambda t: t / T},
      },
      dt=dt,
      interpolation=Interpolation.LINEAR,
  )

  backend = QiliSim(analog_simulation_method=AnalogMethod.integrator())
  evolution = AnalogEvolution(schedule=schedule, initial_state=QTensor.uniform(nqubits), store_intermediate_results=True)
  res = backend.execute(evolution, Readout().with_state_tomography())

  schedule.draw_eigenvalues(levels=200, intermediate_states=res.get_intermediate_states(), show_overlaps=True)
  ```

  which generates the following, where the percentages are the overlap with the evolved state versus each of the eigenstates:

  <img width="768" height="480" alt="fig" src="https://github.com/user-attachments/assets/6150d982-4734-4937-ab2c-90792daf191b" /> ([PR #191](https://github.com/qilimanjaro-tech/qilisdk/pull/191))
- `Model.to_qubo()` now automatically *linearizes* pseudo-Boolean objectives and constraints of degree greater than two. High-degree monomials are reduced pairwise to quadratic form by introducing fresh auxiliary binary variables `w = a * b` enforced via the Rosenberg penalty

  ```
  P(a, b, w) = a * b - 2 * a * w - 2 * b * w + 3 * w
  ```

  which is quadratic, non-negative, and zero iff `w = a * b`. Shared sub-products (e.g. `x*y*z` and `x*y*w` both reusing `x*y`) share a single auxiliary and a single penalty.

  Two new kwargs control the behavior:

  - `linearize` (default `True`): toggles the reduction. Set `linearize=False` to keep the previous strict behavior where exporting a model with terms of degree 3+ raises `ValueError`.
  - `linearization_lagrange_multiplier` (default `100`): the Lagrange multiplier applied to each Rosenberg penalty constraint.

  Usage:

  ```python
  from qilisdk.core import BinaryVariable, EQ, Model, ObjectiveSense

  x, y, z = BinaryVariable("x"), BinaryVariable("y"), BinaryVariable("z")

  model = Model("cubic")
  model.set_objective(x * y * z, sense=ObjectiveSense.MAXIMIZE)
  model.add_constraint("forbid_triple", EQ(x * y * z, 0), lagrange_multiplier=10)

  qubo = model.to_qubo(linearization_lagrange_multiplier=50)
  ham = qubo.to_hamiltonian()
  ```

  ([PR #195](https://github.com/qilimanjaro-tech/qilisdk/pull/195))
- Added QIR (Quantum Intermediate Representation) Base-Profile import and export, bridging `qilisdk.digital.Circuit` and Microsoft's [pyqir](https://pypi.org/project/pyqir/) library. The new entry points live in `qilisdk.utils.qir`:

  * `to_qir(circuit, *, name="circuit")` — serialize a `Circuit` to QIR textual LLVM IR.
  * `to_qir_file(circuit, filename, *, name=None)` — write a `.ll` (textual) or `.bc` (bitcode) file; dispatched on extension.
  * `from_qir(qir_text)` — parse QIR textual LLVM IR back into a `Circuit`.
  * `from_qir_file(filename)` — read a `.ll` or `.bc` file.

  `pyqir` is an optional dependency; install with `pip install qilisdk[qir]`.

  Example:

  ```python
  from qilisdk.digital import CNOT, Circuit, H, M
  from qilisdk.utils.qir import from_qir, to_qir

  circuit = Circuit(2)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))
  circuit.add(M(0, 1))

  qir_text = to_qir(circuit, name="bell")
  reparsed = from_qir(qir_text)
  ```

  Supported gates map to the standard `__quantum__qis__*__body` intrinsics: `X`, `Y`, `Z`, `H`, `S`, `T`, `Adjoint(S)`, `Adjoint(T)`, `RX`, `RY`, `RZ`, `CNOT`, `CZ`, `SWAP`, and `M`. Identity is emitted as a no-op. Gates outside this set (`U1` / `U2` / `U3`, three-qubit unitaries, arbitrary `Controlled` / `Exponential` wrappers) must be decomposed before export. Rotation angles are exported as their currently-resolved numeric values — rebind any `Parameter` values to concrete numbers before calling `to_qir`.

  OpenQASM 2 and 3 support has been moved to an optional dependency group and now lives under the `qilisdk.utils.openqasm` package. Install with `pip install qilisdk[openqasm]`; the public entry points (`to_qasm2`, `from_qasm2`, `to_qasm2_file`, `from_qasm2_file`, `to_qasm3`, `from_qasm3`, `to_qasm3_file`, `from_qasm3_file`) are unchanged but now imported from `qilisdk.utils.openqasm` rather than `qilisdk.utils.openqasm2` / `qilisdk.utils.openqasm3`:

  ```python
  # Before
  from qilisdk.utils.openqasm2 import to_qasm2, from_qasm2
  from qilisdk.utils.openqasm3 import to_qasm3, from_qasm3

  # After
  from qilisdk.utils.openqasm import to_qasm2, from_qasm2, to_qasm3, from_qasm3
  ```

  ([PR #209](https://github.com/qilimanjaro-tech/qilisdk/pull/209))

## Bugfixes

- Fixed a bug in the cuda backend with time evolution that was erasing information from the hamiltonian. ([PR #152](https://github.com/qilimanjaro-tech/qilisdk/pull/152))
- Fixed issues with empty elements in cuda hamiltonian that caused issues during simulation. ([PR #155](https://github.com/qilimanjaro-tech/qilisdk/pull/155))
- Fixed multiple backend issues in analog time evolution: CUDA now supports `QTensor` observables (via Hamiltonian conversion), CUDA Lindblad jump-operator dimension handling was corrected for global/per-qubit noise, and QiliSim now correctly applies Lindblad rates (`jump_operators_with_rates`) and expands global single-qubit jump operators per qubit so dephasing strength affects results as expected. ([PR #157](https://github.com/qilimanjaro-tech/qilisdk/pull/157))
- Fixed YAML serialization for `@yaml.register_class` objects so transient hash cache fields (`_hash_cache` and `_hash_chache`) are always dumped as `null` (`None`) without mutating the in-memory object state. ([PR #158](https://github.com/qilimanjaro-tech/qilisdk/pull/158))
- Reworked custom hashing to a deterministic `hashlib.blake2b`-based `qilisdk.utils.hashing.hash(...)` interface (no Python builtin hash dependency in the hashing pipeline), migrated Variable/Term/ComparisonTerm/QTensor/Hamiltonian/Pauli hashing to it, and added consistency tests for hashing behavior (stability, equality-consistency, and order-insensitive structures). ([PR #159](https://github.com/qilimanjaro-tech/qilisdk/pull/159))
- Fixed OpenQASM 2.0 import parsing by replacing parameter parsing with AST-based expression evaluation (supporting `pi`, arithmetic, and standard functions like `sin`/`cos`/`sqrt`), handling inline `//` comments, and adding stricter gate-parameter parsing with clear errors for invalid/deeply nested expressions; expanded unit tests to cover these cases and full supported gate round-trips. ([PR #162](https://github.com/qilimanjaro-tech/qilisdk/pull/162))
- Fix numpy version constraints for macOS to avoid MKL resolution issue ([PR #163](https://github.com/qilimanjaro-tech/qilisdk/pull/163))
- Fixed a bug when building the docs. Versions of sphinx >= 9 cause issues with the newest (0.2.4) version of sphinx-multiversion, so now we limit the version of sphinx to be less than 9. ([PR #182](https://github.com/qilimanjaro-tech/qilisdk/pull/182))
- Build issues have been fixed for Mac, the "compile from source" guide in the docs now works as expected. ([PR #193](https://github.com/qilimanjaro-tech/qilisdk/pull/193))
- Fixed `ReservoirLayer.set_parameters` and `ReservoirLayer.set_parameter_bounds` so they dispatch through each sub-component (input encoding, evolution dynamics, output encoding) instead of relying on the inherited `Parameterizable` implementation. The previous behavior updated `Parameter` values directly and bypassed the encoding gates' setters, leaving their cached matrices stale after a parameter update on the layer. Added tests covering both the matrix-cache invalidation on encoding gates and the propagation of bounds to each child component. ([PR #197](https://github.com/qilimanjaro-tech/qilisdk/pull/197))
- Fixed `Circuit.set_parameters`, `Circuit.set_parameter_bounds`, and `Circuit.set_prefix` so they correctly handle a single `Parameter` shared across multiple gates. Previously `Circuit._parameters_link` stored a single `(label, gate)` tuple per parameter, so only the last-added gate received the update; earlier gates kept their cached matrices stale after the underlying `Parameter` was mutated. The link is now a list of every `(label, gate)` pair sharing a parameter, and all of them are updated. Added regression tests covering shared parameters across `set_parameters`, `set_parameter_bounds`, and the `set_prefix` + `set_parameters` flow. ([PR #199](https://github.com/qilimanjaro-tech/qilisdk/pull/199))
- Fixed `.env` file loading in `QiliSDKSettings` so that only variables prefixed with `QILISDK_` are read, preventing unrelated environment variables in the user's `.env` from causing validation errors. ([PR #201](https://github.com/qilimanjaro-tech/qilisdk/pull/201))
- Fixed build issues when trying to compile QiliSDK from source on Windows using VSCode. ([PR #202](https://github.com/qilimanjaro-tech/qilisdk/pull/202))

## Improved Documentation

- Fixed a bug in the documentation whereby titles could be hidden by a highlight after searching. ([PR #160](https://github.com/qilimanjaro-tech/qilisdk/pull/160))
- Added a "Tutorials" section to the documentation, covering some quantum basics as well as a number of useful examples.
  The rest of the documentation has also been proof-read and adjusted. ([PR #183](https://github.com/qilimanjaro-tech/qilisdk/pull/183))
- The docs have been further refactored, splitting the larger pages into smaller ones. ([PR #194](https://github.com/qilimanjaro-tech/qilisdk/pull/194))
- Updated the QIR feature table and added missing Spanish and Catalan translations for the QIR and OpenQASM documentation. ([PR #214](https://github.com/qilimanjaro-tech/qilisdk/pull/214))
- Expanded the Backends documentation: full QiliSim page with simulation-method descriptions, per-backend functional-support tables (with partial-support markers for QuantumReservoir on CUDA and Qutip), a sampling-methods table for the CUDA backend, noise-model notes, and unified section structure across the QiliSim, CUDA, and Qutip pages. ([PR #216](https://github.com/qilimanjaro-tech/qilisdk/pull/216))

## Misc

- [PR #153](https://github.com/qilimanjaro-tech/qilisdk/pull/153), [PR #161](https://github.com/qilimanjaro-tech/qilisdk/pull/161), [PR #169](https://github.com/qilimanjaro-tech/qilisdk/pull/169), [PR #172](https://github.com/qilimanjaro-tech/qilisdk/pull/172), [PR #174](https://github.com/qilimanjaro-tech/qilisdk/pull/174), [PR #176](https://github.com/qilimanjaro-tech/qilisdk/pull/176), [PR #192](https://github.com/qilimanjaro-tech/qilisdk/pull/192), [PR #196](https://github.com/qilimanjaro-tech/qilisdk/pull/196), [PR #206](https://github.com/qilimanjaro-tech/qilisdk/pull/206), [PR #208](https://github.com/qilimanjaro-tech/qilisdk/pull/208), [PR #210](https://github.com/qilimanjaro-tech/qilisdk/pull/210), [PR #212](https://github.com/qilimanjaro-tech/qilisdk/pull/212)


# qilisdk 0.1.8 (2026-02-03)

## Features

- Users can now set the environment variable `QILISDK_COMPLEX_PRECISION` to either `COMPLEX_64` or `COMPLEX_128`, making it easy to globally select the complex dtype used across dense and sparse matrices; if the variable is unset we continue to default to the project-wide precision defined in `settings.py`. ([PR #98](https://github.com/qilimanjaro-tech/qilisdk/pull/98))
- Hamiltonian class now has a get_commuting_partitions() method, which generates partitions each containing only commuting Pauli strings. This is useful for time evolution, since each partition can then be trivially exponentiated without Trotterization. ([PR #113](https://github.com/qilimanjaro-tech/qilisdk/pull/113))
- All parameterizable gates (i.e. RX, RY, RZ, U1, U2, U3) now accept Terms rather than only Parameters, allowing for more general expressions. This is useful if one wants two gates in the same circuit parameterized by the same variable, but with different scaling, e.g. Rz(2*theta) and RZ(3*theta). ([PR #113](https://github.com/qilimanjaro-tech/qilisdk/pull/113))
- Added a QAOA ansatz, as well as corresponding documentation. This ansatz combines a problem Hamiltonian and a mixer Hamiltonian, performing the alternating time evolution of both, scaled by some parameters. By adjusting the values of said parameters using a Variational functional, the energy of the problem Hamiltonian is minimized thus a solution to the original problem is found. ([PR #113](https://github.com/qilimanjaro-tech/qilisdk/pull/113))
- HardwareEfficientAnsatz now supports explicit specification of connectivity via a list of tuples. ([PR #116](https://github.com/qilimanjaro-tech/qilisdk/pull/116))
- Added support for gates with multiple controls in QuTiP and CUDA backends. ([PR #117](https://github.com/qilimanjaro-tech/qilisdk/pull/117))
- Added method to generate a randomized circuit from a set of single- and two-qubit gates, providing a useful tool for benchmarking. Usage is as follows:
  ```python
  from qilisdk.digital import Circuit, X, H, CNOT

  c = Circuit.random(
      nqubits=3,
      single_qubit_gates=[X, H],
      two_qubit_gates=[CNOT],
      ngates=10,
  )
  ```
  ([PR #126](https://github.com/qilimanjaro-tech/qilisdk/pull/126))
- Added a new simulation backend: QiliSim. This is an internal simulator written in C++. It offers improved performance compared to the QuTiP CPU simulator and can even be faster than the CUDA backend for some small test cases. Both circuit simulation and time evolution are supported. There are a number of time evolution methods: direct exponention, Anrolid/Krylov exponentiation, RK4 integration, and Monte Carlo (which can be combined with any of the previous methods).

  Circuit sampling with QiliSim can be done as follows:
  ```python
  from qilisdk.digital import Circuit, H, CNOT
  from qilisdk.functionals import Sampling
  from qilisdk.backends import QiliSim

  # Create a 2‑qubit circuit
  circuit = Circuit(2)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))

  # Initialize the Sampling functional with 1000 shots
  sampling = Sampling(circuit=circuit, nshots=1000)

  # Use the QiliSim backend to execute the sampling
  backend = QiliSim()
  result = backend.execute(sampling)
  print(result)
  ```

  Time evolution with QiliSim can be done as follows:
  ```python
  from qilisdk.analog import Schedule, X, Z, Y
  from qilisdk.core import ket, tensor_prod
  from qilisdk.core.interpolator import Interpolation
  from qilisdk.backends import QiliSim
  from qilisdk.functionals import TimeEvolution

  # Define total time and timestep
  T = 10.0
  dt = 0.5
  nqubits = 1

  # Define Hamiltonians
  Hx = sum(X(i) for i in range(nqubits))
  Hz = sum(Z(i) for i in range(nqubits))

  # Build a time‑dependent schedule
  schedule = Schedule(
      hamiltonians={"driver": Hx, "problem": Hz},
      coefficients={
          "driver": {(0.0, T): lambda t: 1 - t / T},
          "problem": {(0.0, T): lambda t: t / T},
      },
      dt=dt,
      interpolation=Interpolation.LINEAR,
  )

  # Prepare an equal superposition initial state
  initial_state = tensor_prod([(ket(0) - ket(1)).unit() for _ in range(nqubits)]).unit()

  # Create the TimeEvolution functional
  time_evolution = TimeEvolution(
      schedule=schedule,
      initial_state=initial_state,
      observables=[Z(0), X(0), Y(0)],
      nshots=100,
      store_intermediate_results=False,
  )

  # Execute on the QiliSim backend and inspect results
  backend = QiliSim()
  results = backend.execute(time_evolution)
  print(results)
  ```
  ([PR #126](https://github.com/qilimanjaro-tech/qilisdk/pull/126))
- Introduced noise model abstractions with digital, analog, and parameter noise classes.

  Example:
  ```python
  from qilisdk.noise_models import (
      DissipationNoise,
      KrausNoise,
      NoiseModel,
      ParameterNoise,
  )
  from qilisdk.digital import X
  import numpy as np


  op = QTensor(np.array([[1.0, 0.0], [0.0, 1.0]]))
  model = NoiseModel()

  model.add(KrausNoise(kraus_operators=[op], affected_qubits=[0], affected_gates=[X]))

  # OR
  model.add(DissipationNoise(jump_operators=[op]))

  # OR
  model.add(ParameterNoise(affected_parameters=["theta"], noise_std=0.05))
  ```
  ([PR #127](https://github.com/qilimanjaro-tech/qilisdk/pull/127))
- Noise model support added to the CudaBackend. Now, when executing a functional using the CudaBackend, the given noise model is used to perform a noisy simulation. ([PR #131](https://github.com/qilimanjaro-tech/qilisdk/pull/131))
- Added internal support for density matrix initial states when simulating circuits in QiliSim, as well as Monte-Carlo simulation. ([PR #141](https://github.com/qilimanjaro-tech/qilisdk/pull/141))
- Added TrotterizedTimeEvolution with state initialization, introduced reusable trotterization utilities, tightened time-evolution state validation. Circuit now supports list-based add/insert, circuit append/prepend, and gate/circuit addition operators with new tests and documentation for those behaviors. Expanded docs/tests for trotterization, QAOA behavior, and backends.

  Examples:
  ```python
  from qilisdk.analog.hamiltonian import Z
  from qilisdk.analog.schedule import Schedule
  from qilisdk.digital import H
  from qilisdk.digital.ansatz import TrotterizedTimeEvolution

  schedule = Schedule(
      hamiltonians={"h": Z(0)},
      coefficients={"h": {0.0: 1.0, 1.0: 1.0}},
      dt=0.1,
      total_time=1.0,
  )
  ansatz = TrotterizedTimeEvolution(
      schedule=schedule,
      trotter_steps=2,
      state_initialization=[H(0)],
  )
  ansatz.draw()
  ```

  ```python
  from qilisdk.analog.hamiltonian import X, Z
  from qilisdk.utils.trotterization import trotter_evolution

  hamiltonian = X(0) + 2 * Z(0)
  gates = list(trotter_evolution(hamiltonian, time=0.5, trotter_steps=2))
  ```
  ([PR #193](https://github.com/qilimanjaro-tech/qilisdk/pull/193))

## Bugfixes

- Fixed the Hamiltonian `to_matrix()` and `to_qtensor()` routines to skip unnecessary sparse→dense→sparse conversions by caching single-qubit factors, resulting in noticeably faster tensor construction for medium- and large-qubit systems. ([PR #98](https://github.com/qilimanjaro-tech/qilisdk/pull/98))
- Parameters with equal bounds (i.e. min == max) are no longer optimized. ([PR #113](https://github.com/qilimanjaro-tech/qilisdk/pull/113))
- Reworked analog schedule timing so `T` derives from coefficients or an explicit max time and `tlist` is generated from `dt`, with all backends/renderers consuming the same steps (and tests adjusted accordingly); the interpolator now validates overlapping intervals, keeps interval endpoints only, and is exported via `qilisdk.core`; QuTiP builds Hamiltonians via `to_qtensor(...).dense()` with correct dimensions ([PR #118](https://github.com/qilimanjaro-tech/qilisdk/pull/118))
- Fixed a bug in which the CUDA backend would throw an error if given a gate with an integer parameter, e.g. RX with theta=1. ([PR #120](https://github.com/qilimanjaro-tech/qilisdk/pull/120))
- Added a extra check at the end of the variational program evaluation to confirm that the parameters that are being passed to the functional are actually valid. Provide a more helpful error message in case the optimizers fail. ([PR #121](https://github.com/qilimanjaro-tech/qilisdk/pull/121))
- Optional dependency handling is now more robust: missing optional symbols are exported as attribute-aware stubs so both calling them and accessing members (e.g. `SpeQtrum.login()`) raises an informative `OptionalDependencyError` with the correct `pip install qilisdk[extra]` hint, and optional imports fall back to stubs even when a dependency is installed but fails during import. ([PR #125](https://github.com/qilimanjaro-tech/qilisdk/pull/125))
- The test suite no longer errors during collection when optional extras aren’t installed; optional-feature tests (CUDA, QuTiP, SpeQtrum, OpenFermion) are skipped via `pytest.importorskip(..., exc_type=ImportError)` unless their dependencies can be imported. ([PR #125](https://github.com/qilimanjaro-tech/qilisdk/pull/125))
- Fixed a Dependabot-reported vulnerability of `nbconvert` by updating the affected dependency to a safe version. ([PR #144](https://github.com/qilimanjaro-tech/qilisdk/pull/144))

## Improved Documentation

- Added information about the C++ requirements to the README, as well as more informative error messages if a compiler is not available. This only concerns installing from source, when installing QiliSDK from pypi (i.e. "pip install qilisdk") a compiler will not be needed as there will be prebuild wheels available. ([PR #145](https://github.com/qilimanjaro-tech/qilisdk/pull/145))
- Updated TimeEvolution documentation examples (backends, functionals, cost_functions) to use the new Schedule signature with explicit driver/problem Hamiltonians, coefficient mappings, and linear interpolation import. ([PR #119](https://github.com/qilimanjaro-tech/qilisdk/pull/119))
- Documentation has been updated to include a section about noise models, detailing their usage in QiliSDK as well as a brief mathematical description of each supported noise type. ([PR #131](https://github.com/qilimanjaro-tech/qilisdk/pull/131))
- Fixed Time Evolution example in the code examples in the docs. ([PR #133](https://github.com/qilimanjaro-tech/qilisdk/pull/133))

## Deprecations and Removals

- Removed `kwargs` from the constructors of the ``Schedule`` and ``Interpolator`` classes. ([PR #122](https://github.com/qilimanjaro-tech/qilisdk/pull/122))

## Misc

- [PR #114](https://github.com/qilimanjaro-tech/qilisdk/pull/114), [PR #115](https://github.com/qilimanjaro-tech/qilisdk/pull/115), [PR #123](https://github.com/qilimanjaro-tech/qilisdk/pull/123), [PR #126](https://github.com/qilimanjaro-tech/qilisdk/pull/126), [PR #128](https://github.com/qilimanjaro-tech/qilisdk/pull/128), [PR #129](https://github.com/qilimanjaro-tech/qilisdk/pull/129), [PR #135](https://github.com/qilimanjaro-tech/qilisdk/pull/135), [PR #136](https://github.com/qilimanjaro-tech/qilisdk/pull/136), [PR #138](https://github.com/qilimanjaro-tech/qilisdk/pull/138), [PR #139](https://github.com/qilimanjaro-tech/qilisdk/pull/139), [PR #142](https://github.com/qilimanjaro-tech/qilisdk/pull/142)


# qilisdk 0.1.7 (2025-12-04)

## Features

- SpeQtrum's synchronous client now runs every request through a shared HTTPX client that refreshes bearer tokens automatically, ensuring submissions, listings, and polling continue seamlessly after 401s while still applying the SDK user agent. API failures now raise a dedicated SpeQtrum error that includes the message returned by the service and is logged in a human-friendly way, and job detail payloads, logs, and results are decoded defensively so malformed base64 no longer crashes the SDK. ([PR #94](https://github.com/qilimanjaro-tech/qilisdk/pull/94))
- Added a ``QiliSDK`` to ``OpenFermion`` converter. This allows to translate ``QubitOperator`` from ``OpenFermion`` to ``QiliSDK``'s ``Hamiltonian`` Objects and vice versa.

  This optional can be installed using ``pip install qilisdk[openfermion]``.

  here is an example of the usage: 
  ```python
  from openfermion.hamiltonians import jellium_model
  from openfermion.transforms import fourier_transform, jordan_wigner
  from openfermion.utils import Grid

  from qilisdk.utils.openfermion import openfermion_to_qilisdk, qilisdk_to_openfermion

  # Let's look at a very small model of jellium in 1D.
  grid = Grid(dimensions=1, length=3, scale=1.0)
  spinless = True

  # Get the momentum Hamiltonian.
  momentum_hamiltonian = jellium_model(grid, spinless)
  momentum_qubit_operator = jordan_wigner(momentum_hamiltonian)
  momentum_qubit_operator.compress()

  # Fourier transform the Hamiltonian to the position basis.
  position_hamiltonian = fourier_transform(momentum_hamiltonian, grid, spinless)
  position_qubit_operator = jordan_wigner(position_hamiltonian)
  position_qubit_operator.compress()

  qilisdk_ham = openfermion_to_qilisdk(position_qubit_operator)
  openfermion_ham = qilisdk_to_openfermion(qilisdk_ham)
  ``` 
  ([PR #96](https://github.com/qilimanjaro-tech/qilisdk/pull/96))
- Raised the SDK baseline to Python 3.11 and aligned the local version file, mypy config, CI tests, docs build, and publishing workflow up to Python 3.13. Linux and Windows installs use customized NumPy and SciPy, linked to Intel's high-performance oneAPI Math Kernel Library (Intel MKL). ([PR #99](https://github.com/qilimanjaro-tech/qilisdk/pull/99))
- Constraint-aware execution now threads through sampling, time evolution, variational programs, and optimizer loops, rejecting parameter sets that violate declared constraints; tests and serialization use the new APIs.

  ```python
  from qilisdk.core import GreaterThanOrEqual, Parameter
  from qilisdk.functionals import Sampling, VariationalProgram

  # Constrain theta >= phi for a variational run; violations short-circuit the optimizer step.
  theta = Parameter("theta", 0.4, bounds=(0, 1))
  phi = Parameter("phi", 0.3, bounds=(0, 1))
  constraints = [GreaterThanOrEqual(theta, phi)]

  vp = VariationalProgram(
      functional=Sampling(...),
      optimizer=...,
      cost_function=...,
      parameter_constraints=constraints,
  )
  ```
  ([PR #100](https://github.com/qilimanjaro-tech/qilisdk/pull/100))
- Rebuilt analog scheduling around a single, flexible `Schedule`/`Interpolator`: `LinearSchedule` is removed, coefficients can be defined as callables or time intervals with step/linear interpolation, max-time rescaling, shared parameter tracking, and updated visualization/backends.

  Centralized parameter management in `Parameterizable` so Hamiltonians, circuits, schedules, and gates all inherit consistent parameter getters/setters, constraint checking, and validation; variables add comparison helpers, caching, and math maps.

  ```python
  from qilisdk.analog import Schedule, X, Z
  from qilisdk.analog.schedule import Interpolation
  from qilisdk.core import Parameter

  T = 10.0
  schedule = Schedule(
      hamiltonians={"driver": X(0), "problem": Z(0)},
      coefficients={
          # Interval syntax expands to sampled points; callables can reference time directly.
          "driver": {(0, T): lambda t: 1 - t / T},
          "problem": {(0, T): lambda t: t / T},
      },
      dt=0.5,
      interpolation=Interpolation.LINEAR,
  )
  schedule.scale_max_time(Parameter("T_max", 8.0))
  schedule.draw()
  ```
  ([PR #100](https://github.com/qilimanjaro-tech/qilisdk/pull/100))
- Introduced the first version of the `CircuitTranspiler` alongside the `DecomposeMultiControlledGatesPass` that decomposes any multi-controlled single-qubit gate, enabling both CUDA and QuTiP backends to execute circuits containing such constructs. The pass is wired directly into both backends today while the full transpiler pipeline is staged for future expansion. ([PR #101](https://github.com/qilimanjaro-tech/qilisdk/pull/101))

## Bugfixes

- Fixed `Schedule.add_hamiltonian` so time-dependent coefficient functions populate every discrete time step.

  Added regression tests to cover function-driven schedules and validate that only parameters appear in the generated coefficients. ([PR #95](https://github.com/qilimanjaro-tech/qilisdk/pull/95))

## Improved Documentation

- Documentation refresh across the project:

  - README now links to the hosted docs and the SpeQtrum snippet walks through building a circuit, logging in, picking a device, and submitting a `Sampling` job.
  - Digital fundamentals gained a rendered circuit figure, QuTiP execution example for `HardwareEfficientAnsatz`, a clarified measurement note, and a new “build your own ansatz” walkthrough with code.
  - Analog fundamentals had their operator headings cleaned up, and the shared custom CSS now ships Plus Jakarta Sans, gradient headers, and dark-mode inline-code styling; the circuit diagram image is tracked under `_static/`.
  - The `time_evolution.ipynb` example notebook was stripped of bulky outputs/metadata to keep the repo lightweight.
  - Installation docs call out CUDA GPU requirements and defer hands-on content to a brand-new Quickstart guide (added to the index) that hosts the digital and analog walkthroughs plus backend-specific notes.
  - Backend fundamentals now highlight how to install optional extras and link back to the Installation guide for details.

  ([PR #97](https://github.com/qilimanjaro-tech/qilisdk/pull/97))
- Removed `main` branch from documentation. Sorted tags by descending order. (latest is first) ([PR #104](https://github.com/qilimanjaro-tech/qilisdk/pull/104))
- Docs publishing now points the root of the site to the latest release docs and keeps "main" as a clearly labeled development build, with the version picker reorganized into separate Releases and Development sections so visitors land on the most current tag while still finding the dev docs easily. ([PR #109](https://github.com/qilimanjaro-tech/qilisdk/pull/109))
- Fixed a display bug in which inline code blocks in headers were invisible. This was due to the previous rule only accounting for "a" elements in headers and not ".pre" span elements. The reason there was a ".pre" block in the header is because of a broken class link, which will be fixed along with others in a different PR. ([PR #114](https://github.com/qilimanjaro-tech/qilisdk/pull/114))
- Fixed a number of broken/missing API links in the docs and in general made the docs consistent with the API reference.

  Also:
   - Remove references to optimize() since it has since been moved into execute()
   - Fixed a broken output box
   - Fixed several lists that weren't displaying correctly
   - Removed an unused import from a code block in core.rst
   - Various other typos, such as missing "a"s before certain terms (keeping consistency with previous uses of said terms)
   - Wrapped some very long lines (as per the style throughout the rest of the files) ([PR #120](https://github.com/qilimanjaro-tech/qilisdk/pull/120))

## Misc

- [PR #104](https://github.com/qilimanjaro-tech/qilisdk/pull/104), [PR #106](https://github.com/qilimanjaro-tech/qilisdk/pull/106)


# qilisdk 0.1.6 (2025-10-31)

## Features

- Added ``job_name`` to speqtrum's ``submit`` method to allow the user to give a custom name to their job. ([PR #86](https://github.com/qilimanjaro-tech/qilisdk/pull/86))
- SpeQtrum jobs now retain their concrete result types from submission through retrieval, so every handle produced by `submit` returns the right `FunctionalResult` whether you are sampling, evolving in time, or orchestrating a variational loop. Waiting for a fresh job still takes a single call, but the typed detail that comes back no longer needs manual casting:

  ```python
  job_handle = speqtrum.submit(Sampling(circuit), device="cuda_state_vector")
  job = speqtrum.wait_for_job(job_handle)
  results = job.get_results()  # Your IDE will now know this is a SamplingResult
  ```

  The same strong typing applies when inspecting historical runs. Recreate a handle with the appropriate class method, pass it to `get_job`, and the returned `TypedJobDetail` exposes the precise payload you expect:

  ```python
  job_handle = JobHandle.sampling(1200853)
  job = speqtrum.get_job(job_handle)
  results = job.get_results()  # Your IDE will now know this is a SamplingResult
  ```

  Variational programs are the only scenario that needs an extra hint: because they wrap another functional, recreate the handle with the inner functional’s result type so the execution results can be validated against your expectations:

  ```python
  job_handle = JobHandle.variational_program(1200853, result_type=SamplingResult)
  job = speqtrum.get_job(job_handle)
  results = job.get_results()  # Your IDE will now know this is a VariationalProgramResult
  optimal = results.optimal_execution_results  # Your IDE will now know this is a SamplingResult
  ```

  Passing a bare integer job identifier to `wait_for_job` or `get_job` remains valid for quick checks and backwards-compatibility, but doing so skips the handle metadata and yields an untyped `JobDetail`, so you will need to inspect or cast the result manually. ([PR #87](https://github.com/qilimanjaro-tech/qilisdk/pull/87))

## Bugfixes

- Fixed the `HardwareEfficientAnsatz` so the first layer of single-qubit gates is not duplicated, restoring the expected gate and parameter counts. ([PR #90](https://github.com/qilimanjaro-tech/qilisdk/pull/90))
- Fixed the scheduler so numpy floats are accepted without errors. Fixed the QuTiP backend by aligning the schedule-to-backend mapping structure. ([PR #91](https://github.com/qilimanjaro-tech/qilisdk/pull/91))

## Improved Documentation

- Updating the documentation and README to correspond to the latest version of QiliSDK. ([PR #80](https://github.com/qilimanjaro-tech/qilisdk/pull/80))
- Added extra doc-strings, and fixed outdated doc-strings. ([PR #84](https://github.com/qilimanjaro-tech/qilisdk/pull/84))

## Misc

- [PR #88](https://github.com/qilimanjaro-tech/qilisdk/pull/88), [PR #92](https://github.com/qilimanjaro-tech/qilisdk/pull/92)


# qilisdk 0.1.5 (2025-10-17)

## Features

- This PR adds foundational support for Variables, Terms, Constraints, Models, and QUBO processing, along with corresponding unit tests and exception definitions.

  - Variables: 
    
      - in the variables module we provide classes and functions to define Spin, Binary, and Generic Variables. 
      ```python
      b = BinaryVariable("b")
      s = SpinVariable("s")
      v = Variable("v", domain=Domain.REAL, bounds=(-2, 2), encoding=BitWise, precision=1e-3)
      ```
      - We define three different ways to encode continuous variables into binary encoding:
          - **Bitwise**: encodes the continuous variable's domain into a bit wise binary string. 
              ```python
              v = Variable("v", domain=Domain.POSITIVE_INTEGER, bounds=(0, 7), encoding=Bitwise)
              v.to_binary()

              >>> v(0) + (2) * v(1) + (4) * v(2) 
              ```
          - **OneHot**: encodes the continuous variable's domain using one-hot encoding.
              ```python
              v = Variable("v", domain=Domain.POSITIVE_INTEGER, bounds=(0, 7), encoding=OneHot)
              v.to_binary()

              >>> v(1) + (2) * v(2) + (3) * v(3) + (4) * v(4) + (5) * v(5) + (6) * v(6) + (7) * v(7) 
              ```
              Note: `v(0)` doesn't appear in the expression because it has the coefficient `0`.
          - **DomainWall**: encodes the continuous variable's domain using domain wall encoding.
              ```python
              v = Variable("v", domain=Domain.POSITIVE_INTEGER, bounds=(0, 7), encoding=DomainWall)
              v.to_binary()

              >>> v(0) + v(1) + v(2) + v(3) + v(4) + v(5) + v(6)
              ```
      - using these variables we added the ability to construct:
          - Mathematical expressions:
           ```python
              x = Variable("x", domain=Domain.POSITIVE_INTEGER, bounds=(0, 7), encoding=Bitwise)
              y = Variable("y", domain=Domain.POSITIVE_INTEGER, bounds=(2, 10), encoding=Bitwise)
              term = 3 * x + 4 * y + x ** 2 + 5 * x * y
              print(term)

              >>> (3) * x + (4) * y + (x^2) + (5) * (x * y) 
          ```
          - Comparison terms: 
          ```python
              x = Variable("x", domain=Domain.POSITIVE_INTEGER, bounds=(0, 7), encoding=Bitwise)
              y = Variable("y", domain=Domain.POSITIVE_INTEGER, bounds=(2, 10), encoding=Bitwise)

              term1 = 3 * x + 4 * y 
              term2 = x**2 + 3
              comparison = EQ(term1, term2)
              print(comparison)

              >>> (3) * x + (4) * y + (-1.0) * (x^2)  == (3.0)             
          ```
          comparison terms can be: 
          | Comparison Term              | Code Representation     | Short-form Representation     |
          | :--------------------------- | :---------------------: | ----------------------------: |
          | Equal to                     |  ``Equal``              | ``EQ``                        |
          | Not Equal to                 |  ``NotEqual``           | ``NEQ``                       |
          | Greater than                 |  ``GreaterThan``        | ``GT``                        |
          | Greater than or equal to     |  ``GreaterThanOrEqual`` | ``GEQ``                       |
          | Less than                    |  ``LessThan``           | ``LT``                        |
          | Less than or equal to        |  ``LessThanOrEqual``    | ``LEQ``                       |

          Note: both the short-form and long-form representations are valid to use in the code. 

  - Models: 
      - This module provides tools to construct mathematical models and QUBO models. 
    
      Example of Constructing a model: 
      ```python
      from qilisdk.common.variables import BinaryVariable, LEQ
      from qilisdk.common.model import Model

      num_items = 4
      values = [1, 3, 5, 2]
      weights = [3, 2, 4, 5]
      max_weight = 6
      bin_vars = [BinaryVariable(f"b{i}") for i in range(num_items)]

      model = Model("Knapsack")

      objective = sum(values[i] * bin_vars[i] for i in range(num_items))
      model.set_objective(objective)

      constraint = LEQ(sum(weights[i] * bin_vars[i] for i in range(num_items)), max_weight)
      model.add_constraint("maximum weight", constraint)

      print(model)

      >>> Model name: Knapsack 
      >>> objective (obj): 
      >>>     minimize : 
      >>>     b0 + (3) * b1 + (5) * b2 + (2) * b3  
      >>> 
      >>> subject to the constraint/s: 
      >>>     maximum weight: (3) * b0 + (2) * b1 + (4) * b2 + (5) * b3  <= (6.0)  
      ```

      - QUBO (Quadratic Unconstrained Binary Optimization) models can be constructed from models directly:
      ```python
      qubo_model = model.to_qubo()
      print(qubo_model)

      Model name: QUBO_Knapsack 
      >>> objective (obj): 
      >>> 	 minimize : 
      >>> 	 b0 + (3) * b1 + (5) * b2 + (2) * b3  

      >>> subject to the constraint/s: 
      >>> 	 maximum weight: (-27.0) * b0 + (12.0) * (b0 * b1) + (24.0) * (b0 * b2) + (30.0) * (b0 * b3) + (6.0) * (b0 * maximum weight_slack(0)) + (12.0) * (b0 * maximum weight_slack(1)) + (18.0) * (b0 * maximum weight_slack(2)) + (-20.0) * b1 + (16.0) * (b1 * b2) + (20.0) * (b1 * b3) + (4.0) * (b1 * maximum weight_slack(0)) + (8.0) * (b1 * maximum weight_slack(1)) + (12.0) * (b1 * maximum weight_slack(2)) + (-32.0) * b2 + (40.0) * (b2 * b3) + (8.0) * (b2 * maximum weight_slack(0)) + (16.0) * (b2 * maximum weight_slack(1)) + (24.0) * (b2 * maximum weight_slack(2)) + (-35.0) * b3 + (10.0) * (b3 * maximum weight_slack(0)) + (20.0) * (b3 * maximum weight_slack(1)) + (30.0) * (b3 * maximum weight_slack(2)) + (-11.0) * maximum weight_slack(0) + (-20.0) * maximum weight_slack(1) + (-27.0) * maximum weight_slack(2) + (4.0) * (maximum weight_slack(0) * maximum weight_slack(1)) + (6.0) * (maximum weight_slack(0) * maximum weight_slack(2)) + (12.0) * (maximum weight_slack(1) * maximum weight_slack(2))  == (-36.0)  
      >>> 
      >>> With Lagrange Multiplier/s: 
      >>> 	 maximum weight : 100 
      ```

      Note: QUBO models can be directly translated into Ising Hamiltonians: 
      ```python
      qubo_model.to_hamiltonian()
      >>> 3305.5 - 1200.5 Z(0) - 801.5 Z(1) - 1602.5 Z(2) - 2001 Z(3) + 300 Z(0) Z(1) + 600 Z(0) Z(2) + 750 Z(0) Z(3) - 400 Z(4) + 150 Z(0) Z(4) - 800 Z(5) + 300 Z(0) Z(5) - 1200 Z(6) + 450 Z(0) Z(6) + 400 Z(1) Z(2) + 500 Z(1) Z(3) + 100 Z(1) Z(4) + 200 Z(1) Z(5) + 300 Z(1) Z(6) + 1000 Z(2) Z(3) + 200 Z(2) Z(4) + 400 Z(2) Z(5) + 600 Z(2) Z(6) + 250 Z(3) Z(4) + 500 Z(3) Z(5) + 750 Z(3) Z(6) + 100 Z(4) Z(5) + 150 Z(4) Z(6) + 300 Z(5) Z(6)
      ```

  ([PR #18](https://github.com/qilimanjaro-tech/qilisdk/pull/18))
- Replacing the callable cost function with the abstract model. The Abstract Model allows the user to write an objective function that is subjected to a set of constraints. Then this is used to evaluate the cost of a given sample. 


  Example: 
  ```python
  from qilisdk.common import SciPyOptimizer
  from qilisdk.common.model import QUBO, Model
  from qilisdk.common.variables import LEQ, BinaryVariable
  from qilisdk.digital.ansatz import HardwareEfficientAnsatz
  from qilisdk.digital.digital_result import DigitalResult
  from qilisdk.digital.vqe import VQE
  from qilisdk.extras import CudaBackend


  ## Define the model

  model = Model("Knapsack")

  values = [2, 3, 7]
  weights = [1, 3, 3]
  max_weight = 4
  b = [BinaryVariable(f"b{i}") for i in range(len(values))]

  obj = sum(b[i] * values[i] for i in range(len(values)))
  model.set_objective(obj, "obj")

  con = LEQ(sum(b[i] * weights[i] for i in range(len(weights))), max_weight)

  model.add_constraint("max_weight", con)

  ## Define the Ansatz:
  n_qubits = 3
  ansatz = HardwareEfficientAnsatz(
      n_qubits=n_qubits, layers=2, connectivity="Linear", structure="grouped", one_qubit_gate="U2", two_qubit_gate="CNOT"
  )

  ## Build the VQE object
  vqe = VQE(
      ansatz=ansatz,
      initial_params=[0 for _ in range(ansatz.nparameters)],
      model=model,
  )

  ## Define the Backend and the Optimizer
  backend = CudaBackend()
  optimizer = SciPyOptimizer(method="Powell")

  ## Execute the VQE to find the optimal parameters
  result = vqe.execute(backend, optimizer, nshots=1000)

  ## Sample the circuit using the optimal parameters
  circuit = ansatz.get_circuit(result.optimal_parameters)
  results = backend.execute(circuit)

  ## Print the probabilities
  print(results.get_probabilities())
  ```
  ([PR #42](https://github.com/qilimanjaro-tech/qilisdk/pull/42))
- The `VQEResult` object now reports, alongside the optimal cost, optimal parameters, and any intermediate data, the full statistics obtained by executing the ansatz with the optimal parameters on the backend. Two new fields are returned:

  * **`optimal_probabilities`** – the normalized probability of measuring each computational-basis bit-string when the circuit is executed with the optimizer’s best parameters (e.g., `'101': 0.248`, `'110': 0.243`, …).
  * **`optimal_samples`** – the corresponding raw counts collected from the shot-based execution that produced the probability distribution (e.g., `'101': 248`, `'110': 243`, …).

  ```
  VQEResult(
    Optimal Cost = -5.701,
    Optimal Parameters=[
   2.4765672929916778,
   1.3670931144817295,
   1.8739044290336593,
   1.9418187198696006,
   1.9415620118578056,
   1.3477569502527096,
   1.4586266908332153,
   2.399963229728653,
   1.0369721676199404,
   1.243262268356951,
   0.4583521910031868,
   0.8000040258451777,
   1.964761900107407,
   0.12234702880731152,
   0.7672651631073605,
   2.1237307626244775,
   0.9610328434183917,
   1.1962549279434016],
    Intermediate Results=[]
    Optimal Probabilities={
   '000': 0.007,
   '001': 0.234,
   '010': 0.237,
   '011': 0.001,
   '100': 0.026,
   '101': 0.248,
   '110': 0.243,
   '111': 0.004})
   Optimal Samples={
   '000': 7,
   '001': 234,
   '010': 237,
   '011': 1,
   '100': 26,
   '101': 248,
   '110': 243,
   '111': 4})
  ```
  ([PR #43](https://github.com/qilimanjaro-tech/qilisdk/pull/43))
- Introduced various improvements in serialization and deserialization of objects to YAML. Changed QaaSBackend's models and methods to comply with new QaaS API. ([PR #47](https://github.com/qilimanjaro-tech/qilisdk/pull/47))
- You can now pass a custom callable to both `list_devices` and `list_jobs`, enabling flexible client‑side filtering without touching the server API. Two new convenience helpers extend the job‑handling workflow: `get_job_details` fetches a complete record (payload, results, logs, and error information) for a given job ID, while `wait_for_job` blocks the caller until that job reaches a terminal state—`COMPLETED`, `ERROR`, or `CANCELLED`. In addition, the execution helpers (`execute`, `evolve`, `run_vqe`, and `run_time_evolution`) have been streamlined to return only the integer job identifier, making immediate responses lighter and encouraging explicit follow‑up calls when you actually need detailed data. ([PR #48](https://github.com/qilimanjaro-tech/qilisdk/pull/48))
- Adding a Qutip simulation backend for both analog and digital simulations. 

  Qutip backends can be created by simply running:

  ```python
  from qilisdk.extras.qutip import QutipBackend

  backend = QutipBackend()
  ```
  ([PR #49](https://github.com/qilimanjaro-tech/qilisdk/pull/49))
- Introducing **Functionals**, a unified abstraction for quantum work units. The library now includes two functional families: **`Sampling`**, which executes gate‑based circuits and returns shot counts, and **`TimeEvolution`**, which drives Hamiltonian schedules and yields evolved states or expectation values. All back‑ends have been consolidated into the `qilisdk.backends` module and are now Functional‑aware—each advertises the families it supports and executes them via `backend.execute(functional)`. Meanwhile, **QaaS** has been refactored into a standalone API client located in the `qilisdk.qaas` module, providing endpoints for submitting Functionals to remote devices, monitoring job status, and listing available jobs and hardware. ([PR #50](https://github.com/qilimanjaro-tech/qilisdk/pull/50))
- The QiliSDK settings system has been refactored to use Pydantic v2 and the `pydantic-settings` package, enabling centralized, validated configuration through environment variables. Each setting is defined in a structured `QiliSDKSettings` class, automatically loaded via a singleton `get_settings()` accessor. Environment variables follow a consistent `QILISDK_` prefix, and fields are now cleanly documented and type-safe. This change simplifies configuration management, eliminates scattered `os.environ` usage, and improves testability and documentation integration with AutoAPI. ([PR #55](https://github.com/qilimanjaro-tech/qilisdk/pull/55))
- The entire project now funnels its diagnostics through a single Loguru pipeline. On import, `qilisdk.__init__` invokes `_logging.configure_logging()`, which reads `logging_config.yaml` (or any file you point to) and installs sinks, colour schemes, and per-library filters before attaching an intercept handler that routes **all** standard-library loggers to Loguru. Back-end drivers and the synchronous QaaS client have been instrumented with rich, level-appropriate messages—`DEBUG` traces payloads and HTTP timings, `INFO` announces lifecycle events, `SUCCESS` confirms completed actions, while `WARNING` and `ERROR` expose anomalies and failures. Configuration is now entirely declarative and lives in one place, `_logging.py`; downstream projects that merely `import qilisdk` inherit the same configuration.  A new environment variable, **`QILISDK_LOGGING_CONFIG_PATH`**, has been added to `QiliSDKSettings`, letting users override the default YAML location without code changes. ([PR #58](https://github.com/qilimanjaro-tech/qilisdk/pull/58))
- Updating the structure of how variational algorithms are executed. We added a new `VariationalProgram` class that takes in a parameterized Functional, an Optimizer, and a model representing the cost function, then uses these elements to optimize the parameters of the functional. 

  Moreover, due to these changes the VQE class was removed and now all variational programs will be constructed and executed using VariationalProgram. Here is an example of optimizing a VQE to solve the knapsack problem: 


  ```python
  import numpy as np

  from qilisdk.backends import QutipBackend
  from qilisdk.common import BinaryVariable, LessThanOrEqual, Model, ObjectiveSense
  from qilisdk.digital import CNOT, U2, HardwareEfficientAnsatz
  from qilisdk.functionals import Sampling, VariationalProgram
  from qilisdk.optimizers import SciPyOptimizer

  values = [2, 3, 7]
  weights = [1, 3, 3]
  max_weight = 4
  binary_var = [BinaryVariable(f"b{i}") for i in range(len(values))]

  model = Model("Knapsack")

  model.set_objective(sum(binary_var[i] * values[i] for i in range(len(values))), sense=ObjectiveSense.MAXIMIZE)

  model.add_constraint(
      "max_weights", LessThanOrEqual(sum(binary_var[i] * weights[i] for i in range(len(weights))), max_weight)
  )


  n_qubits = 3
  ansatz = HardwareEfficientAnsatz(
      n_qubits=n_qubits, layers=3, connectivity="Linear", structure="grouped", one_qubit_gate=U2, two_qubit_gate=CNOT
  )
  circuit = ansatz.get_circuit([np.random.uniform(0, np.pi) for _ in range(ansatz.nparameters)])

  optimizer = SciPyOptimizer(method="Powell")

  backend = QutipBackend()
  result = backend.execute(VariationalProgram(functional=Sampling(circuit), optimizer=optimizer, cost_model=model))

  print(result)
  ```
  ([PR #62](https://github.com/qilimanjaro-tech/qilisdk/pull/62))
- Added a high-level `Circuit.draw(style: CircuitStyle = CircuitStyle(), filepath: str | None = None)` that renders the circuit via `MatplotlibCircuitRenderer.plot()` and optionally saves it (format inferred from the file extension). Crucially, passing the `style` parameter **bypasses all library defaults** for visuals—theme, colors, fonts (including the default PlusJakartaSans), DPI, spacing, and math/label formatting — without mutating global Matplotlib `rcParams`. This makes figures reproducible and sandboxed: the style you pass is the style you get, regardless of notebook or app settings. For example, `circuit.draw(style=CircuitStyle(theme=dark, fontsize=12, fontfname=None, fontfamily="DejaVu Sans"), filepath="circuit.svg")` forces a dark theme and DejaVu Sans font locally to this call. If `style` is omitted, the library’s default style is used. ([PR #63](https://github.com/qilimanjaro-tech/qilisdk/pull/63))
- You can now parameterize both ``Hamiltonian`` and ``Schedule`` objects using Parameter objects. This makes it easier to define flexible, variational quantum programs.

  **Parameterized Hamiltonians**

  You can insert symbolic parameters directly into Hamiltonian definitions, then set or update them later:

  ```python
  from qilisdk.common import Parameter
  from qilisdk.analog import Z, Y, X

  p = [Parameter(f"p({i})", 2) for i in range(2)]

  t = 2 * p[0]

  H = 2 * Z(1) + t * Y(0)
  H2 = 3 * X(0) + p[1] * Y(0)

  H3 = H + H2

  print(H3)
  # Output: 2 Z(1) + 6 Y(0) + 3 X(0)

  H3.set_parameters({"p(0)": 3})

  print(H3)
  # Output: 2 Z(1) + 8 Y(0) + 3 X(0)

  # get hamiltonian parameters
  H3.get_parameters()
  ```

  **Parameterized Schedules**
  You can also define schedules whose weights are parameterized functions of time.

  ```python
  import numpy as np
  from qilisdk.analog import Schedule
  from qilisdk.analog.hamiltonian import X, Z
  from qilisdk.common import Parameter

  val = [0.3, 0.7]
  p = [Parameter(f"p({i})", val[i]) for i in range(2)]

  dt = 0.1
  T = 10
  steps = np.linspace(0, T, int(T / dt))

  # Define two Hamiltonians
  h1 = X(0) + X(1) + X(2)
  h2 = Z(0) - 1 * Z(1) - 2 * Z(2) + 3 * Z(0) * Z(1)

  schedule = Schedule(T=T, dt=dt)


  def parameterized_schedule(t) -> float:
      if steps[t] < 2:
          return p[0] / 2 * (steps[t])
      if steps[t] < 4:
          return p[0]
      if steps[t] < 6:
          return p[0] + (p[1] - p[0]) / 2 * (steps[t] - 4)
      if steps[t] < 8:
          return p[1]
      return p[1] + (1 - p[1]) / 2 * (steps[t] - 8)


  schedule.add_hamiltonian("h1", h1, lambda t: 1 - steps[t] / T)
  schedule.add_hamiltonian("h2", h2, parameterized_schedule)

  # set parameters
  schedule.set_parameters({"p(0)": 0.2, "p(1)": 0.5})

  # get parameters
  print(schedule.get_parameters())
  ```

  **Mixing Hamiltonians and Schedules**

  You can freely combine parameterized ``Hamiltonians`` and parameterized ``Schedules``, making them ideal building blocks for Variational Programs.



  ```python
  import numpy as np
  from qilisdk.analog import Schedule
  from qilisdk.analog.hamiltonian import X, Z
  from qilisdk.common import Parameter

  val = [0.3, 0.7]
  p = [Parameter(f"p({i})", val[i]) for i in range(2)]
  h_p = [Parameter(f"h_p({i})", 0.5 * np.pi) for i in range(3)]

  dt = 0.1
  T = 10
  steps = np.linspace(0, T, int(T / dt))

  # Define two Hamiltonians
  h1 = X(0) + X(1) + X(2)
  h2 = sum(h_p[i] * Z(i) for i in range(3)) + 3 * Z(0) * Z(1)  # parameterized hamiltonian

  schedule = Schedule(T=T, dt=dt)


  def parameterized_schedule(t) -> float:
      if steps[t] < 2:
          return p[0] / 2 * (steps[t])
      if steps[t] < 4:
          return p[0]
      if steps[t] < 6:
          return p[0] + (p[1] - p[0]) / 2 * (steps[t] - 4)
      if steps[t] < 8:
          return p[1]
      return p[1] + (1 - p[1]) / 2 * (steps[t] - 8)


  schedule.add_hamiltonian("h1", h1, lambda t: 1 - steps[t] / T)
  schedule.add_hamiltonian("h2", h2, parameterized_schedule)

  # set parameters
  schedule.set_parameters({"p(0)": 0.2, "p(1)": 0.5})

  # get parameters
  print(schedule.get_parameters())
  ```
  **Cost Function Restructuring**

  We’ve refactored cost function handling into a dedicated cost function module.
  - Introduced a new ``ModelCostFunction`` class that allows you to create cost functions directly from abstract models.

  ```python
  from qilisdk.common import BinaryVariable, LEQ, Model, ObjectiveSense
  from qilisdk.cost_functions import ModelCostFunction

  values = [2, 3, 7]
  weights = [1, 3, 3]
  max_weight = 4
  binary_var = [BinaryVariable(f"b{i}") for i in range(len(values))]

  model = Model("Knapsack")

  model.set_objective(sum(binary_var[i] * values[i] for i in range(len(values))), sense=ObjectiveSense.MAXIMIZE)

  model.add_constraint("max_weights", LEQ(sum(binary_var[i] * weights[i] for i in range(len(weights))), max_weight))

  model_cost_function = ModelCostFunction(model)
  ```

  ([PR #64](https://github.com/qilimanjaro-tech/qilisdk/pull/64))
- Ansatz now **inherits** from Circuit.

  We refactored the hierarchy so that `Ansatz` is an abstract subclass of `Circuit` rather than a separate builder/factory. Concrete templates like `HardwareEfficientAnsatz` are therefore circuits themselves. This simplifies downstream code: anything that accepted a `Circuit` now accepts an ansatz instance directly, without an extra “build” or “get\_circuit” step. As part of this change, the circuit is constructed during initialization, configurable attributes were made private with read-only properties (`layers`, `connectivity`, `structure`, `one_qubit_gate`, `two_qubit_gate`), and parameter handling became deterministic: all single-qubit parameters default to `0.0`; The `structure` flag is now meaningful at build time: `grouped` schedules `U(all) → E(all)` per layer, while `interposed` applies `U(q) → E(all)` for each qubit within a layer. Measurement gates are no longer appended automatically; add them explicitly if needed. The `nparameters` computation remains available via the parent `Circuit`.

  **Example**

  ```python
  from qilisdk.digital import HardwareEfficientAnsatz, U3, CNOT

  ansatz = HardwareEfficientAnsatz(
      nqubits=4,
      layers=2,
      connectivity="linear",  # or "circular" / "full"
      structure="grouped",  # or "interposed"
      one_qubit_gate=U3,  # or U1 / U2
      two_qubit_gate=CNOT,  # or CZ
  )
  ansatz.draw()  # ansatz is a Circuit

  # add measurements explicitly if your workflow requires them
  ```
  ([PR #66](https://github.com/qilimanjaro-tech/qilisdk/pull/66))
- Adding Observable cost function that now could be used with VariationalPrograms. 

  You can construct an Observable cost function by using ``Hamiltonian``, ``PauliOperators``, or ``QuantumObjects``.

  The cost is the expected value of the observable given the final state after the simulation. 


  ```python
  from qilisdk.analog import Z, PauliZ
  from qilisdk.common import QuantumObject
  from qilisdk.cost_functions import ObservableCostFunction
  import numpy as np


  h = Z(0) + 2 * Z(1)
  cost_function = ObservableCostFunction(h)

  ## or

  cost_function = ObservableCostFunction(PauliZ(0))

  ## or

  cost_function = ObservableCostFunction(QuantumObject(np.array([[1, 0], [0, -1]])))
  ```

  Usage: 
  ```python
  from qilisdk.analog import Z
  from qilisdk.common import ket, tensor_prod
  from qilisdk.cost_functions import ObservableCostFunction
  from qilisdk.functionals import TimeEvolutionResult

  n = 2

  H = sum(Z(i) for i in range(n))

  ocf = ObservableCostFunction(H)

  te_results = TimeEvolutionResult(
      final_expected_values=np.array([[-0.9, 0]]),
      expected_values=None,
      final_state=tensor_prod([ket(1), ket(1)]),
      intermediate_states=None,
  )
  cost = ocf.compute_cost(te_results)
  # Output: -2
  ```
  ([PR #68](https://github.com/qilimanjaro-tech/qilisdk/pull/68))
- The core type has been renamed from `QuantumObject` to `QTensor` to better reflect its role as a quantum tensor and to clarify semantics across states and operators. Internally, the storage switches to CSR (`csr_matrix`) and the hot paths were rewritten to be sparse‑first: `ptrace` no longer densifies and instead (i) remaps COO indices for operators, and (ii) forms the reduced state via `M @ M†` directly for pure states, avoiding construction of full $N\times N$ density matrices. State constructors are faster and leaner: `ket`/`bra` compute the basis index in one pass rather than chaining Kronecker products. Expectation values avoid densification (`trace(Oρ)` via element‑wise multiply–sum), density‑matrix validation uses sparse eigenvalue checks (`eigsh`) with a small‑dimensional dense fallback, and `nqubits` is cached. Together these changes substantially reduce memory and improve runtime for large sparse workloads—most notably for partial traces, state preparation, and expectation values—while keeping the public surface largely intact (helpers `basis_state`, `ket`, `bra`, `tensor_prod`, `expect_val` now operate on `QTensor`). Minor behavior notes: `.data` is CSR; stricter power‑of‑two shape validation; `norm('tr')` returns `1.0` for valid density matrices and scalar norms return `|z|`; `expm` converts to CSC internally; `tensor_prod` rejects empty inputs; and `ket()` requires at least one qubit. Update code by replacing references to `QuantumObject` with `QTensor`. ([PR #69](https://github.com/qilimanjaro-tech/qilisdk/pull/69))
- Add your info here ([PR #71](https://github.com/qilimanjaro-tech/qilisdk/pull/71))
- Implemented Identity gate for circuits and added support in CudaBackend and QutipBackend. ([PR #75](https://github.com/qilimanjaro-tech/qilisdk/pull/75))
- Introduced the `ExperimentFunctional` and `ExperimentResult` classes, establishing a unified framework for defining and analyzing quantum characterization experiments in SpeQtrum.

  This update integrates two foundational single-qubit experiments — Rabi and T1.

  Example of execution:

  ```python
  import numpy as np
  from qilisdk.speqtrum import SpeQtrum
  from qilisdk.speqtrum.experiments import RabiExperiment

  # Authenticate with the SpeQtrum Quantum-as-a-Service (QaaS) platform
  SpeQtrum.login(apikey="...", username="...")

  # Create a SpeQtrum client instance for job submission
  client = SpeQtrum()

  # Define and submit a Rabi experiment on qubit 0,
  # sweeping the drive duration across a range of values
  job_id = client.submit(
      RabiExperiment(qubit=0, drive_duration_values=np.arange(...)),
      device_id=...,
  )

  # Wait for the remote job to complete and retrieve job details
  job_details = client.wait_for_job(job_id)

  # Access the processed RabiExperimentResult object
  results = job_details.result.rabi_experiment_result

  # Plot the experimental S21 response (amplitude vs. drive duration)
  results.plot()
  ```
  ([PR #76](https://github.com/qilimanjaro-tech/qilisdk/pull/76))
- Implemented schedule plotting with theme options consistent with those available for circuits, along with new schedule style classes to improve customization. A new `LinearSchedule` has been added, implementing linear interpolation between user-defined coefficients across the schedule. In addition, both `Schedule` and `LinearSchedule` now enforce that the total duration `T` must be divisible by the time step `dt`. ([PR #77](https://github.com/qilimanjaro-tech/qilisdk/pull/77))

## Bugfixes

- The `parse` method has been made far more forgiving of extra or missing spaces around coefficients and operators. Internally, all whitespace inside any parentheses—whether around a complex coefficient like `(2.5 + 3j)` or an operator index like `Y( 0 )`—is now stripped out, and runs of spaces elsewhere are collapsed to single spaces. A post‐processing regex also ensures there’s always exactly one space between a closing parenthesis and the next Pauli operator token. As a result, variants such as `(2.5 + 3j)Y(0)`, `(2.5+3j)   Y(0)`, and `(2.5 + 3j) Y(0)` will all parse correctly without altering any downstream logic. ([PR #45](https://github.com/qilimanjaro-tech/qilisdk/pull/45))
- Qutip backend dimension mismatch bug fix. This happened when executing time evolution with more than one qubit as the dimensions of the state and the observables did not match. for instance, for three qubits, the state had the dimension [1, 8] while the observables had [[2, 2, 2],[2, ,2, 2]]. the bug was solved by explicitly specifying the dimensions of all the Qobj objects when constructed. ([PR #53](https://github.com/qilimanjaro-tech/qilisdk/pull/53))
- Fixed an ndarray shape inconsistency when creating TimeEvolutionResult. ([PR #73](https://github.com/qilimanjaro-tech/qilisdk/pull/73))
- Fixed an issue where an exception was thrown if you tried to logout twice. ([PR #74](https://github.com/qilimanjaro-tech/qilisdk/pull/74))
- We moved the dt and T in the `Schedule` class back to being floats instead of integers. Added helpful methods to the hamiltonian class (`commutator`, `anitcommutator`, `vector_norm`, `frobenius_norm`, `trace`) ([PR #78](https://github.com/qilimanjaro-tech/qilisdk/pull/78))

## Improved Documentation

- Added initial Sphinx‐based documentation for QiliSDK, complete with a fully-configured `conf.py` that injects our source path, enables key extensions (Napoleon for Google-style docstrings, Graphviz, Viewcode, AutoAPI for live API reference, nbsphinx, sphinx\_design, and markdown includes), and applies the Sphinx Awesome Theme with custom light/dark logos, favicon, and CSS overrides.  The build now generates a polished HTML site (deployed at [https://qilimanjaro-tech.github.io/qilisdk/](https://qilimanjaro-tech.github.io/qilisdk/)) featuring module overviews, "Getting Started" guides, and deep dives into digital, analog, backend, and QaaS components, laying the groundwork for ongoing documentation enhancements. ([PR #51](https://github.com/qilimanjaro-tech/qilisdk/pull/51))
- Removed duplicate toctree from documentation's index page. ([PR #56](https://github.com/qilimanjaro-tech/qilisdk/pull/56))
- Updated the site's visual identity to match Qilimanjaro's brand guidelines. This release introduces the official light and dark logos, replaces the default theme palette with our red-purple-blue HSL brand colors, and adds a bespoke horizontal gradient used for headings. ([PR #57](https://github.com/qilimanjaro-tech/qilisdk/pull/57))
- Added support for multi-version documentation using `sphinx-multiversion`. ([PR #72](https://github.com/qilimanjaro-tech/qilisdk/pull/72))

## Misc

- [PR #44](https://github.com/qilimanjaro-tech/qilisdk/pull/44), [PR #46](https://github.com/qilimanjaro-tech/qilisdk/pull/46), [PR #48](https://github.com/qilimanjaro-tech/qilisdk/pull/48), [PR #59](https://github.com/qilimanjaro-tech/qilisdk/pull/59), [PR #61](https://github.com/qilimanjaro-tech/qilisdk/pull/61), [PR #65](https://github.com/qilimanjaro-tech/qilisdk/pull/65), [PR #81](https://github.com/qilimanjaro-tech/qilisdk/pull/81), [PR #83](https://github.com/qilimanjaro-tech/qilisdk/pull/83)


# Qilisdk 0.1.4 (2025-06-18)

### Bugfixes

- Removed manual installation of CUDA-Q for the tests and the code quality workflows. ([PR #40](https://github.com/qilimanjaro-tech/qilisdk/pull/40))


# Qilisdk 0.1.3 (2025-05-07)

### Bugfixes

- Made `pydantic` pass to be a mandatory requirement, and not only for qaas as before. Solving a problem with installation overseen in previous PRs.

  ([PR #29](https://github.com/qilimanjaro-tech/qilisdk/pull/29))

- Made several small changes to the `QuantumObject` class and logic. The two main changes are:
  - The first concerns the trace norm which was incorrectly implemented before.
  - The second concerns changing the modulus of 2 check for the Hilbert Space size, to a a pow(2) check.

  ([PR #30](https://github.com/qilimanjaro-tech/qilisdk/pull/30))

- Solved problems with ``Cudaq`` backend:
  - Updated ``Cudaq`` to version 0.10.0 to fix issues encountered in version 0.9.1
  - Migrated ``CudaBackend`` to use the new version of ``Cudaq``

  ([PR #31](https://github.com/qilimanjaro-tech/qilisdk/pull/31))

### Misc

- Transformed hardcoded `PUBLIC URL` into an environment variable lookup that defaults to the hardcoded value

  ([PR #32](https://github.com/qilimanjaro-tech/qilisdk/pull/32))


# Qilisdk 0.1.2 (2025-04-22)

### Misc

- Improved `QaaSBacked` functionality to include methods for executing digital and analog algorithms.

  [PR #27](https://github.com/qilimanjaro-tech/qilisdk/pull/27)


# Qilisdk 0.1.1 (2025-04-11)

### Misc

- Improved README documentation with comprehensive usage examples, and restructured module imports to expose core user-facing symbols for a more intuitive experience.

  [PR #25](https://github.com/qilimanjaro-tech/qilisdk/pull/25)


# Qilisdk 0.1.0 (2025-04-10)

### Features

- Introduces a new Circuit class for assembling quantum gates, along with a QiboBackend for simulating the constructed circuits:

  - **Added Circuit class**
    - Enables creation and composition of multiple quantum gates in a structured way.
    - Offers parameter management with methods like get_parameter_values() and set_parameter_values(), allowing dynamic adjustment of rotation angles or other gate parameters.

  - **Implemented common quantum gates**
    - Single-qubit rotations (RX, RY, RZ)
    - Parameterizable gates (U1, U2, U3)
    - Two-qubit control gates (CNOT, CZ)
    - Single-qubit standard gates (X, Y, Z, H, S, T)
    - Measurement gate (M) for reading out qubit states.

  - **Introduced QiboBackend**
    - Integrates with the Qibo framework to simulate circuits defined using the Circuit class.
    - Returns simulation results via a new DigitalResults class with a user-friendly __repr__ for quick inspection.

  Below is a usage example demonstrating circuit creation, parameter updates, and simulation with Qibo:
  ```python
  import numpy as np
  from qilisdk.digital import CNOT, RX, U3, Circuit, H, M, X

  # Create circuit
  circuit = Circuit(2)
  circuit.add(H(0))
  circuit.add(RX(0, theta=np.pi))
  circuit.add(CNOT(0, 1))

  # Get circuit's parameters
  circuit.get_parameter_values()  # returns [3.141592653589793]

  # Set circuit's parameters
  circuit.set_parameter_values([2 * np.pi])

  # Create QiboBackend and execute circuit
  backend = QiboBackend()
  results = backend.execute(circuit)

  # Print the results using the __repr__ method
  print(results)

  # Or access specific information using properties
  print(results.probabilities)
  ```

  ([PR #2](https://github.com/qilimanjaro-tech/qilisdk/pull/2))

- Introduces the `Hamiltonian` class as a central component for Pauli-based operator arithmetic, with a flyweight pattern for single-qubit operators. Internally stores terms as a dictionary mapping tuples of `PauliOperator` objects to complex coefficients.

  **Key Features**

  1. **Flyweight Pauli Operators**
     - `Z`, `X`, `Y`, `I` constructors backed by a cache to avoid repeated instantiation of identical operators.
     - Concrete classes `PauliZ`, `PauliX`, `PauliY`, and `PauliI` handle core matrix definitions and qubit association.

  2. **Dictionary-Based Storage**
     - Each Hamiltonian term is keyed by a tuple of `PauliOperator` objects (e.g. `(Z(0), Y(1))`) associated with a complex coefficient.
     - Uses `defaultdict(complex)` for coefficient accumulation.

  3. **Arithmetic Operations**
     - Addition, subtraction, multiplication, and division with other Hamiltonians, individual Pauli operators, or scalars (`int`, `float`, `complex`).
     - Merges like terms automatically (e.g., `(Z(0) + Z(0))` becomes `2*Z(0)`).
     - Distributes terms for Hamiltonian–Hamiltonian multiplication, applying a Pauli product table to compute phases and resulting operators on a per-qubit basis.

  4. **Simplification**
     - Removes terms below a configurable threshold (`_EPS`).
     - Aggregates any single-qubit identity operators `I(q)` into `I(0)` for a canonical form.

  5. **Iteration Protocol**
     - Exposes `__iter__` returning `(coefficient, list_of_operators)` pairs, facilitating term-by-term processing without a separate parsing function.

  6. **Equality Check**
     - Implements `__eq__` to compare Hamiltonians and detect pure scalar cases (`I(0) * c`).
     - Recognizes an effectively “zero” Hamiltonian and treats it consistently.

  7. **String Representation**
     - Renders numeric coefficients in a concise format (omitting unnecessary decimals).
     - Correctly handles purely real or imaginary parts, negative signs, and identity terms.
     - Arranges single identity terms `I(0)` to appear first.

  8. **Parse Method**
     - Implements a `@classmethod` named `parse` that reconstructs a Hamiltonian from its string representation.
     - Allows round-trip conversions (str(ham) → parse(...) → ham) for saving, logging, or user input.

  ### Code Example

  ```python
  from qilisdk.analog import Hamiltonian, X, Y, Z, I

  # Create a Hamiltonian using Pauli Operators
  H = (Z(0) + X(0)) * (Z(0) - X(0))

  # Access each term
  for coeff, ops in product:
      print("Coefficient:", coeff, "Operators:", ops)

  # Check equality
  assert H == -2j * Y(0), "Both expressions yield the same Hamiltonian."

  print(H)  # -2j Y(0)

  # Parse a string to Hamiltonian
  parsed_hamiltonian = Hamiltonian.parse("-2j Y(0)")

  # Check equality
  assert H == parsed_hamiltonian, "Hamiltonians are equal"
  ```

  This release provides a robust framework for Pauli-operator arithmetic, scalar integration, and canonical simplification, forming a foundation for higher-level quantum analog functionality.

  ([PR #3](https://github.com/qilimanjaro-tech/qilisdk/pull/3))

- Added the `Optimizer` abstract base class and its concrete subclass `SciPyOptimizer`. The `SciPyOptimizer` class wraps `scipy.optimize.minimize` to optimize cost functions while supporting extra keyword arguments such as Jacobian, bounds, etc. This implementation provides a structured way to perform optimization and access optimal parameters via the `optimal_parameters` property.

  ### Code Example

  ```python
  from optimizer import SciPyOptimizer


  # Define a simple cost function, e.g., a quadratic function with minimum at [1, 1, 1]
  def cost_function(params):
      return sum((p - 1) ** 2 for p in params)


  # Create an instance of the SciPyOptimizer using the BFGS method.
  optimizer = SciPyOptimizer(method="BFGS")

  # Optimize the cost function starting from an initial guess.
  initial_parameters = [0, 0, 0]
  result = optimizer.optimize(cost_function, initial_parameters)

  # Print the result and the optimal parameters stored in the instance.
  print("Optimization result:", result)
  print("Optimal Parameters:", optimizer.optimal_parameters)
  ```

  ([PR #4](https://github.com/qilimanjaro-tech/qilisdk/pull/4))

- This release introduces a **draft** version of the new `QaaSBackend` as part of the optional `qaas` module (install with `pip install qilisdk[qaas]`). The `QaaSBackend` enables users to interface with Qilimanjaro's cloud-based Quantum-as-a-Service (QaaS) platform via synchronous HTTP calls, providing a unified backend that supports both digital and analog workflows.

  In this update, the backend allows for secure login and logout operations using credentials sourced through method parameters or environment variables. The returned authenticated token is stored securily with `keyring`.

  `QaaSBackend` implements both `DigitalBackend` and `AnalogBackend` interfaces, paving the way for future extensions that support executing digital circuits and performing analog evolutions. It also offers functionalities such as list available devices. ([PR #5](https://github.com/qilimanjaro-tech/qilisdk/pull/5))

- Added the `Ansatz` abstract class and `HardwareEfficientAnsatz` implementation. Users can retrieve the underlying circuit for a given set of parameter values by calling the `get_circuit(parameters: list[float])` method.

  ([PR #10](https://github.com/qilimanjaro-tech/qilisdk/pull/10))

- Introduces a new backend for quantum circuit simulation leveraging CUDA. The backend supports multiple simulation methods:
    - `STATE_VECTOR` (automatically selects GPU if available, otherwise falls back to CPU)
    - `TENSOR_NETWORK`
    - `MATRIX_PRODUCT_STATE`

    The `CudaBackend` handles basic gates (X, Y, Z, H, S, T, RX, RY, RZ, U1, U2, U3), adjoint gates, controlled gates with one control qubit (we found a bug for more qubits, see https://github.com/NVIDIA/cuda-quantum/issues/2731), and measurement operations.

  **Example usage:**

  ```python
  from qilisdk.extras.cuda_backend import CudaBackend
  from qilisdk.digital import Circuit, H, M, DigitalSimulationMethod

  # Create a quantum circuit with one qubit.
  circuit = Circuit(nqubits=1)
  circuit.add(H(0))  # Apply a Hadamard gate.
  circuit.add(M(0))  # Measure the qubit.

  # Initialize the CudaBackend with the TENSOR_NETWORK simulation method.
  backend = CudaBackend(simulation_method=DigitalSimulationMethod.TENSOR_NETWORK)

  # Execute the circuit with 1000 shots and print the results.
  results = backend.execute(circuit, nshots=1000)
  print("Results:", results)
  ```

  ([PR #11](https://github.com/qilimanjaro-tech/qilisdk/pull/11))

- Implement utility functions `to_qasm2`, `to_qasm2_file`, `from_qasm2` and `from_qasm2_file` to serialize and deserialize a `Circuit` using Open QASM 2.0 grammar.


  ### Code Example

  ```python
  from qilisdk.digital.circuit import Circuit
  from qilisdk.digital.gates import CNOT, RX, H, M
  from qilisdk.utils.openqasm2 import from_qasm2, from_qasm2_file, to_qasm2, to_qasm2_file

  # Create a sample circuit.
  circuit = Circuit(3)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))
  circuit.add(RX(2, theta=3.1415))
  circuit.add(M(0, 1, 2))

  # Convert to QASM.
  qasm_code = to_qasm2(circuit)
  print("Generated QASM:")
  print(qasm_code)

  # Reconstruct the circuit from the QASM.
  reconstructed_circuit = from_qasm2(qasm_code)

  # Convert to QASM and save to file
  to_qasm2_file(circuit, "circuit.qasm")

  # Reconstruct the circuit from the QASM file.
  reconstructed_circuit = from_qasm2_file("circuit.qasm")
  ```

  ([PR #12](https://github.com/qilimanjaro-tech/qilisdk/pull/12))

- **Enhanced Gate Framework**

  This PR refactors the quantum gate hierarchy to provide a more modern and flexible framework. The following key improvements were introduced:

  1. **Adjoint Operation:**
      A new `Adjoint` class has been introduced to provide the Hermitian conjugate (adjoint) of any unitary gate. When you call the `adjoint()` method on a unitary gate, it returns an instance of `Adjoint` whose matrix is the conjugate transpose of the original gate's matrix. This operation is essential for many quantum algorithms that require reversing a gate's effect.

      *Example:*
      ```python
      x_adjoint = X(0).adjoint()
      print(x_adjoint.name)  # Output: X†
      print(x_adjoint.matrix)  # Displays the conjugate-transposed matrix of X
      ```

  2. **Exponential Operation:**
      The new `Exponential` class computes the matrix exponential of a unitary gate's matrix. This feature is particularly useful for simulating continuous time evolution in quantum systems.

      *Example:*
      ```python
      x_exponential = X(0).exponential()
      print(x_exponential.name)  # Output: e^X
      print(x_exponential.matrix)  # Displays the matrix exponential of X's matrix
      ```

  3. **Controlled Operation:**
      The refactored framework now includes a generic `Controlled` class that wraps around any unitary gate to add control qubits. When you invoke the `controlled()` method on a unitary gate, you get a new controlled gate instance that:
      - Checks for duplicate control qubits.
      - Ensures that the control qubits do not overlap with the target qubits of the underlying gate.
      - Preserves the type of the controlled gate using generics, providing better static type safety.

      *Example:*
      ```python
      # Creating an X gate and then its controlled version with control qubits 1 and 2.
      controlled_x = X(0).controlled(1, 2)
      print(controlled_x.name)  # Output: CCX
      print(controlled_x.matrix)  # Displays the controlled gate matrix computed from X's matrix
      ```

  4. **Dynamic Matrix Updates:**
      With the new framework, the `matrix` property of all modified operations (Adjoint, Exponential, Controlled) is always up-to-date. Whenever you update the parameters of a gate (via `set_parameters` or `set_parameter_values`), the underlying matrix is re-generated automatically. This ensures that any dependent modified gate also reflects the updated parameters.

      *Example:*
      ```python
      # Create an RX gate with an initial theta value.
      rx_gate = RX(0, theta=3.14)
      print("Initial RX matrix:")
      print(rx_gate.matrix)

      # Update the rotation parameter.
      rx_gate.set_parameter_values([1.57])
      print("Updated RX matrix:")
      print(rx_gate.matrix)

      # If you create a controlled version, its matrix will update as well:
      controlled_rx = RX(0, theta=3.14).controlled(1)
      print("Controlled-RX matrix:")
      print(controlled_rx.matrix)

      # Update the rotation parameter.
      controlled_rx.set_parameter_values([1.57])
      print("Updated Controlled-RX matrix:")
      print(controlled_rx.matrix)
      ```

  5. **Generic and Type-Safe Enhancements:**
      The new design leverages Python generics (with a type variable, e.g., `TUnitary`) to ensure that operations such as `adjoint`, `exponential`, and `controlled` correctly tie the modified gate to its underlying unitary type. This enhancement allows static type checkers to catch mismatches early and provides a cleaner, more robust API.

  6. **Unified Method Signatures for Gate Modifications:**
      The `Unitary` class now provides convenience methods for creating these modified gates:
      - `controlled(*control_qubits: int) -> Controlled[Self]`
      - `adjoint() -> Adjoint[Self]`
      - `exponential() -> Exponential[Self]`

      These methods allow you to easily derive new gate instances from existing ones while keeping the underlying type information intact.

  7. **Unified and Immutable Parameter Handling:**
      The new `Unitary` class now accepts a `parameters` dictionary during initialization and provides a read-only property that returns these values. The properties `parameter_names` and `parameter_values` are computed from the underlying parameters rather than being stored separately.

      This makes it simpler to update and validate parameter values:
      ```python
      rx_gate = RX(0, theta=3.14)
      print(rx_gate.parameters)  # Output: {'theta': 3.14}
      rx_gate.set_parameter_values([1.57])
      ```

  **Impact:**
  These features collectively enhance the modularity and expressiveness of our quantum gate framework. Users can now effortlessly generate new gate variants (controlled, adjoint, and exponential) with robust type safety and clear, intuitive API calls, laying a solid foundation for advanced quantum circuit design.

  ([PR #14](https://github.com/qilimanjaro-tech/qilisdk/pull/14))

- This release introduces the new `TimeEvolution` analog algorithm along with supporting classes that empower users to simulate time-dependent quantum systems with greater flexibility and precision. The update brings a schedule-based approach that allows for dynamic interpolation between different Hamiltonians over time, making it easier to model complex evolution scenarios. New classes such as `Schedule` and `TimeEvolution` simplify the process of defining the evolution parameters, specifying initial states, and monitoring observables. For instance, the following code example demonstrates how to set up a one-qubit system with two Hamiltonians—gradually transitioning from one to the other using a linear schedule—and execute the simulation on a CUDA backend for enhanced performance:

  ```python
  T = 10
  dt = 0.1
  steps = np.linspace(0, T, int(T / dt))

  nqubits = 1

  H1 = sum(X(i) for i in range(nqubits))
  H2 = sum(Z(i) for i in range(nqubits))

  schedule = Schedule(
      T,
      dt,
      hamiltonians={"h1": H1, "h2": H2},
      schedule={
          t: {
              "h1": 1 - steps[t] / T,
              "h2": steps[t] / T,
          }
          for t in range(len(steps))
      },
  )

  state = tensor([(ket(0) + ket(1)).unit() for _ in range(nqubits)]).unit()
  dm = (state @ state.dag()).unit()

  time_evolution = TimeEvolution(
      backend=CudaBackend(),
      schedule=schedule,
      initial_state=state,
      observables=[Z(0), X(0), Y(0), Z(nqubits - 1), X(nqubits - 1), Y(nqubits - 1)],
  )

  results = time_evolution.evolve(store_intermediate_results=True)
  ```

  ([PR #16](https://github.com/qilimanjaro-tech/qilisdk/pull/16))

- This release introduces a new Variational Quantum Eigensolver (VQE) algorithm designed to approximate the ground state energy of quantum systems via a hybrid quantum–classical approach. The VQE algorithm now provides users with a structured and detailed output that includes the estimated ground state energy (optimal cost) and the corresponding optimal ansatz parameters. In addition, users can optionally enable the recording of intermediate optimization results—each stored as an instance of `OptimizerResult`—to facilitate detailed analysis and debugging of the optimization process. Notable enhancements in this release include:
  - A new `VQE` class that integrates seamlessly with user-defined ansatzes, backends, and cost functions, and produces comprehensive results encapsulated in a `VQEResult`.
  - A detailed `VQEResult` output that contains both the final optimal values and, if requested, a list of intermediate results (each as an `OptimizerResult` instance) showcasing the progression of the optimization.
  - Enhanced optimizer functionality via an updated `SciPyOptimizer`, which now supports a `store_intermediate_results` flag to record intermediate steps as part of its return structure.

  Below is an example demonstrating how to use the new VQE implementation:

  ```python
  import numpy as np
  from qilisdk.common import algorithm
  from qilisdk.common.optimizer import SciPyOptimizer
  from qilisdk.digital.vqe import VQE
  from qilisdk.digital.ansatz import HardwareEfficientAnsatz
  from qilisdk.digital.digital_result import DigitalResult
  from qilisdk.extras.cuda_backend.cuda_backend import CudaBackend

  # Define the problem parameters.
  n_items = 4  # Number of items in the optimization problem.
  max_weight_perc = 0.6  # Maximum allowed weight percentage.
  # Randomly generate weights for each item.
  weights = [np.random.randint(1, 5) for _ in range(n_items)]
  # Randomly generate values for each item.
  values = [np.random.randint(1, 10) for _ in range(n_items)]
  # Compute the maximum allowed weight as a fraction of the total weight.
  max_w = int(max_weight_perc * sum(weights))

  # Initialize a hardware-efficient ansatz.
  # 'n_qubits' is set to the number of items for this example.
  nqubits = n_items
  ansatz = HardwareEfficientAnsatz(
      n_qubits=nqubits, connectivity="Full", layers=1, one_qubit_gate="U3", two_qubit_gate="CNOT"
  )

  # Set up the backend, for instance using a CUDA backend for hardware acceleration.
  backend = CudaBackend()

  # LM is defined as the total sum of values and used within the cost function.
  LM = sum(values)


  def cost_function(x: DigitalResult) -> float:
      """
      Compute the cost based on the most probable measurement outcomes.
      Each outcome is evaluated by:
        - Calculating a penalty (H_a) if the total weight exceeds the maximum allowed weight.
        - Calculating a reward (H_b) for the selected items, given as a negative cost.
      The final cost is computed as the weighted sum (by the probability of each outcome) of these contributions.
      """
      # Get the most probable measurement outcomes.
      most_probable = x.get_probabilities()

      final_cost = 0
      for n in range(len(most_probable)):
          # Convert the measurement bitstring into a list of integers.
          x_n = [int(i) for i in list(most_probable[n][0])]
          # Calculate the total weight for this outcome.
          t = sum(weights[i] * x_n[i] for i in range(n_items))
          # Penalty if the total weight exceeds the allowed maximum.
          H_a = (t - max_w) if t > max_w else 0
          # Reward (negative cost) based on the values for selected items.
          H_b = -sum(values[i] * x_n[i] for i in range(n_items))
          # Final cost is accumulated using the probability of the outcome.
          final_cost = three_most_probable[n][1] * (LM * H_a + H_b)

      return final_cost


  # Set up the SciPy optimizer using the "Powell" method and define parameter bounds.
  optimizer = SciPyOptimizer(method="Powell", bounds=[(0, np.pi) for _ in range(ansatz.nparameters)])

  # Create the VQE algorithm instance with an initial guess for the parameters.
  algorithm = VQE(ansatz, [0.5 for _ in range(ansatz.nparameters)], cost_function)

  # Execute the VQE algorithm using the specified backend and optimizer.
  # The flag store_intermediate_results is set to True to capture each optimization step.
  results = algorithm.execute(backend, optimizer, store_intermediate_results=True)

  # Display the optimization results.
  print("Optimal Cost:", results.optimal_cost)
  print("Optimal Parameters:", results.optimal_parameters)
  print("Intermediate Optimization Results:")
  for intermediate in results.intermediate_results:
      print("Cost:", intermediate.cost)
  ```

  ([PR #21](https://github.com/qilimanjaro-tech/qilisdk/pull/21))

- Added `serialize()`, `serialize_to()`, `deserialize()`, `deserialize_from()` functions to enable a unified method for serializing and deserializing classes to and from YAML memory strings and files.

  ```python
  from qilisdk.utils import serialize, deserialize, serialize_to, deserialize_from
  from qilisdk.digital import Circuit, H, CNOT, M

  circuit = Circuit(2)
  circuit.add(H(0))
  circuit.add(CNOT(0, 1))
  circuit.add(M(0, 1))

  # Serialize Circuit to a memory string and deserialize from it.
  yaml_string = serialize(circuit)
  deserialized_circuit = deserialize(yaml_string)

  # Specify the class for deserialization using the `cls` parameter.
  deserialized_circuit = deserialize(yaml_string, cls=Circuit)

  # Serialize to and deserialize from a file.
  serialize_to(circuit, "circuit.yml")
  deserialized_circuit = deserialize_from("circuit.yml", cls=Circuit)
  ```

  ([PR #22](https://github.com/qilimanjaro-tech/qilisdk/pull/22))

### Misc

- Drafted initial directory structure and configuration:

  - **Module Separation**
    Separated modules into `common`, `analog`, `digital`, `utils`, and `extras`, with the last one reserved for optional features.

  - **Dynamic Dependency Detection**
    Implemented a custom mechanism that checks which dependencies are installed. If a dependency required for an optional feature is missing, a stub is generated that raises an exception when used.

  - **Local Testing with Tox**
    Configured Tox to run tests locally. To install Tox, run:
    ```bash
    uv tool install tox --with tox-uv
    ```
    Then, execute all tests using:
    ```bash
    tox -p
    ```
    To run tests for a specific environment use the `-e` option. For example, in order to run tests for the core features in Python 3.12 you should run:
    ```
    tox -p -e py312-core
    ```
    You can find all declared environments in `pyproject.toml`.

  - **GitHub Actions Workflows**
    - **Publish**: Deploys the package to PyPI
    - **Code Quality**: Performs linting, formatting, and type checking
    - **Tests**: Runs tests with pytest
    - **Tests with Tox**: Runs tests with Tox (included for performance comparison)

  - **Changelog Management**
    Configured Towncrier to manage and maintain the project changelog.

  [PR #1](https://github.com/qilimanjaro-tech/qilisdk/pull/1)