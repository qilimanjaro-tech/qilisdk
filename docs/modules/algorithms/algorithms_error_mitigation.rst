Error Mitigation
-----------------

Error mitigation reduces the effect of noise on the results of a noisy device without the qubit overhead of error
correction, by executing extra circuits and post-processing their results classically. QiliSDK provides three
mitigation algorithms, each wrapping a primitive functional. As with any algorithm, they run on any backend supporting
that functional, and they are executed with :meth:`~qilisdk.backends.backend.Backend.execute`.

All three return a :class:`~qilisdk.algorithms.modified_result.ModifiedResult`, which is used exactly like the
:class:`~qilisdk.functionals.functional_result.FunctionalResult` of the wrapped functional, but holds the
mitigated values. It has two
extra getters: :meth:`~qilisdk.algorithms.modified_result.ModifiedResult.get_original_results` returns the unmitigated result of every circuit executed on the backend,
and :meth:`~qilisdk.algorithms.modified_result.ModifiedResult.get_metadata` the details specific to each algorithm.

- :class:`~qilisdk.algorithms.error_mitigation.ZeroNoiseExtrapolation` mitigates expectation values and samples by
  amplifying the noise and extrapolating back to zero noise.
- :class:`~qilisdk.algorithms.error_mitigation.ProbabilisticErrorCancellation` mitigates expectation values and samples
  by cancelling a known Pauli noise model.
- :class:`~qilisdk.algorithms.error_mitigation.ReadoutMitigation` corrects sampled probabilities for known readout
  assignment errors.

Zero-Noise Extrapolation
^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~qilisdk.algorithms.error_mitigation.ZeroNoiseExtrapolation` folds every unitary gate ``G`` of a
:class:`~qilisdk.functionals.digital_propagation.DigitalPropagation` into ``G (G^-1 G)^k``. This leaves the ideal circuit
unchanged but multiplies its noise by the scale factor ``2k + 1``. The expectation values and bitstring probabilities
measured at each scale factor are then extrapolated to zero noise. Odd integer scale factors fold every gate equally;
fractional ones fold only some of the gates, so they assume every gate is about as noisy as the others.

Extrapolated probabilities can be slightly negative, so they are replaced by the nearest probability distribution, and
the mitigated samples are its probabilities rounded to the number of shots. Extrapolation amplifies shot noise, so
mitigating samples needs more shots than the unmitigated circuit would.

**Parameters**

- **functional** (:class:`~qilisdk.functionals.digital_propagation.DigitalPropagation`): The circuit to mitigate.
- **scale_factors** (list[float], optional): Noise scale factors to execute at, each at least 1. Defaults to
  ``(1, 3, 5)``.
- **extrapolation** (str, optional): ``"richardson"`` (a polynomial through every point, the default), ``"linear"``
  (a least-squares line) or ``"exponential"`` (a decay towards zero, which suits depolarizing noise). Probabilities
  decay towards a uniform distribution rather than zero, so ``"exponential"`` extrapolates them linearly instead.

**Returns**

- :class:`~qilisdk.algorithms.modified_result.ModifiedResult`, with the extrapolated expectation values and
  samples. Its
  original results are the executions at each scale factor, and its metadata holds the ``scale_factors`` they
  realised.

.. code-block:: python

    from qilisdk.algorithms import ZeroNoiseExtrapolation
    from qilisdk.analog import Z
    from qilisdk.backends import QiliSim
    from qilisdk.digital import CNOT, Circuit, H
    from qilisdk.functionals import DigitalPropagation
    from qilisdk.noise import Depolarizing, NoiseModel
    from qilisdk.readout import Readout

    # A Bell state, whose ideal <Z0 Z1> is 1, on a backend with noise
    circuit = Circuit(2)
    circuit.add([H(0), CNOT(0, 1)])
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.02))
    backend = QiliSim(noise_model=noise_model)
    functional = DigitalPropagation(circuit)
    readout = Readout().with_expectation([Z(0) * Z(1)])

    mitigated = backend.execute(ZeroNoiseExtrapolation(functional, scale_factors=[1, 3, 5]), readout)

    print(mitigated.get_original_results()[0].get_expectation_values())  # about [0.95]
    print(mitigated.get_expectation_values())                            # about [0.98]

Probabilistic Error Cancellation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~qilisdk.algorithms.error_mitigation.ProbabilisticErrorCancellation` inverts the noise of a
:class:`~qilisdk.noise.noise_model.NoiseModel`. The inverse of the noise after each gate is written as
a combination of Pauli corrections with quasi-probabilities, some of them negative. Circuits with sampled corrections
are executed, and their expectation values and bitstring probabilities are recombined into an unbiased estimate of the
noiseless values. The cost is a sampling overhead ``gamma``: reaching a given precision needs about ``gamma**2`` times
more samples than without mitigation, and ``gamma`` grows exponentially with the number of noisy gates. As with
zero-noise extrapolation, the mitigated probabilities are replaced by the nearest probability distribution. Every
distinct sampled circuit is executed with the full number of shots of the readout.

Only :class:`~qilisdk.noise.pauli_channel.PauliChannel` noise (including depolarizing, bit-flip and phase-flip noise)
can be cancelled; other noise types are ignored with a warning. The estimate is unbiased only if the noise model matches
the noise of the backend.

Both this algorithm and readout mitigation use the noise model they are given or, if none is given, the noise model of
the backend they are executed on. If neither has one, executing them raises an error.

**Parameters**

- **functional** (:class:`~qilisdk.functionals.digital_propagation.DigitalPropagation`): The circuit to mitigate.
- **noise_model** (:class:`~qilisdk.noise.noise_model.NoiseModel`, optional): The noise to cancel. Defaults to the
  noise model of the backend.
- **num_circuits** (int, optional): Number of circuits sampled. Defaults to 1000.
- **seed** (int, optional): Seed for sampling the circuits.

**Returns**

- :class:`~qilisdk.algorithms.modified_result.ModifiedResult`, with the mitigated expectation values and
  samples. Its original results are the executions of each distinct sampled circuit, and its metadata holds the
  ``standard_errors`` of the expectation values, the ``probability_standard_errors`` of each bitstring (including
  shot noise), the
  ``sampling_overhead``, the ``num_circuits`` and the ``noise_model`` that was cancelled.

.. code-block:: python

    from qilisdk.algorithms import ProbabilisticErrorCancellation
    from qilisdk.analog import Z
    from qilisdk.backends import QiliSim
    from qilisdk.digital import CNOT, Circuit, H
    from qilisdk.functionals import DigitalPropagation
    from qilisdk.noise import Depolarizing, NoiseModel
    from qilisdk.readout import Readout

    # A Bell state, whose ideal <Z0 Z1> is 1, on a backend with noise
    circuit = Circuit(2)
    circuit.add([H(0), CNOT(0, 1)])
    noise_model = NoiseModel()
    noise_model.add(Depolarizing(probability=0.02))
    backend = QiliSim(noise_model=noise_model)
    functional = DigitalPropagation(circuit)
    readout = Readout().with_expectation([Z(0) * Z(1)])

    # Cancel the noise model of the backend, or pass one as the second argument
    mitigated = backend.execute(ProbabilisticErrorCancellation(functional, num_circuits=1000, seed=7), readout)

    print(mitigated.get_original_results()[0].get_expectation_values())  # about [0.95]
    print(mitigated.get_expectation_values())                            # about [1.0]
    print(mitigated.get_metadata()["standard_errors"])                   # about [0.01]

Readout Mitigation
^^^^^^^^^^^^^^^^^^

:class:`~qilisdk.algorithms.error_mitigation.ReadoutMitigation` inverts the readout assignment errors in the
sampled probabilities of the wrapped functional, and returns the nearest probability distribution. The assignment
errors of each measured qubit are taken from the :class:`~qilisdk.noise.readout_assignment.ReadoutAssignment` noise of
the noise model, global or per qubit.

**Parameters**

- **functional** (:class:`~qilisdk.functionals.digital_propagation.DigitalPropagation` or
  :class:`~qilisdk.functionals.analog_evolution.AnalogEvolution`): The functional to mitigate.
- **noise_model** (:class:`~qilisdk.noise.noise_model.NoiseModel`, optional): The readout noise to correct. Defaults to
  the noise model of the backend.

**Returns**

- :class:`~qilisdk.algorithms.modified_result.ModifiedResult`, with the corrected probabilities, and the
  corrected samples as those probabilities rounded to the same number of shots. Any other readout is returned
  unchanged. Its original result is the uncorrected execution, and its metadata holds the ``assignment_matrices`` of
  the measured qubits and the ``noise_model`` they were built from.

.. code-block:: python

    from qilisdk.algorithms import ReadoutMitigation
    from qilisdk.backends import QiliSim
    from qilisdk.digital import CNOT, Circuit, H
    from qilisdk.functionals import DigitalPropagation
    from qilisdk.noise import NoiseModel, ReadoutAssignment
    from qilisdk.readout import Readout

    # A Bell state, whose ideal samples are half "00" and half "11", read out with assignment errors
    circuit = Circuit(2)
    circuit.add([H(0), CNOT(0, 1)])
    noise_model = NoiseModel()
    noise_model.add(ReadoutAssignment(p01=0.05, p10=0.1))
    backend = QiliSim(noise_model=noise_model)
    functional = DigitalPropagation(circuit)
    readout = Readout().with_sampling(nshots=10_000)

    mitigated = backend.execute(ReadoutMitigation(functional), readout)

    print(mitigated.get_original_results()[0].get_samples())  # about {"00": 4500, "01": 680, "10": 680, "11": 4140}
    print(mitigated.get_samples())                            # about {"00": 5000, "11": 5000}
