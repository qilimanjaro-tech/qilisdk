Overview
==============

The :mod:`qilisdk.noise` module contains classes that represent different types of noise in quantum systems.
These noise models can be integrated into quantum simulations to account for real-world imperfections and
decoherence effects. A :class:`~qilisdk.noise.noise_model.NoiseModel` can contain various types of noise, 
each of which is then applied during simulation.

.. table::
   :align: left
   :widths: auto

   ========================================================================== ============================ 
   Backend                                                                    Noise Models Supported
   ========================================================================== ============================
   :class:`~qilisdk.backends.qilisim.QiliSim`                                 ✔                                
   -------------------------------------------------------------------------- ----------------------------
   :class:`~qilisdk.backends.cudaq_backend.CudaqBackend`                        ✔                                
   -------------------------------------------------------------------------- ---------------------------- 
   :class:`~qilisdk.backends.qutip_backend.QutipBackend`                      ✕ 
   ========================================================================== ============================ 


Usage
-----------

Noise passes are added to a :class:`~qilisdk.noise.noise_model.NoiseModel`, which should then be included when creating a backend. 
For example, to create a simple circuit and then simulate it with a CUDA backend containing a bit-flip noise model:

.. code-block:: python

    from qilisdk.noise import NoiseModel, BitFlip
    from qilisdk.digital import X, Circuit
    from qilisdk.functionals import DigitalPropagation
    from qilisdk.readout import Readout
    from qilisdk.backends import CudaqBackend

    # Define the random circuit and functional
    c = Circuit(nqubits=2)
    c.add(X(0))
    c.add(X(1))
    functional = DigitalPropagation(c)

    # Apply bit-flip noise with 50% probability to X gates on qubit 1
    nm = NoiseModel()
    nm.add(BitFlip(probability=0.5), gate=X, qubits=[1])

    # Execute with CUDA backend
    backend_cuda = CudaqBackend(noise_model=nm)
    res = backend_cuda.execute(functional, readout=Readout().with_sampling(nshots=1000))
    print(res)

Visualizing the Error Budget
----------------------------

To see which noise in a model matters most, use :meth:`.draw()<qilisdk.noise.noise_model.NoiseModel.draw>`. It draws a
stacked bar of how much fidelity is regained by removing each noise from the model:

.. code-block:: python

    from qilisdk.digital import CNOT
    from qilisdk.noise import BitFlip, Depolarizing, NoiseModel, ReadoutAssignment

    nm = NoiseModel()
    nm.add(Depolarizing(probability=0.01))
    nm.add(BitFlip(probability=0.03), gate=CNOT, qubits=[1])
    nm.add(ReadoutAssignment(p01=0.02, p10=0.04))
    nm.draw(seed=42)

By default the fidelities are averaged over a few small random circuits, whose size and number are set with ``nqubits``,
``ngates`` and ``ncircuits``. To evaluate the noise on a circuit of your own, pass it as ``circuit``. The circuits are
simulated exactly with :class:`~qilisdk.backends.qilisim.QiliSim`, once for each noise in the model, so this is intended
for small circuits. Pass ``filepath`` to save the chart instead of showing it, and a
:class:`~qilisdk.utils.visualization.style.NoiseModelStyle` to customize its appearance.

The percentages are shares of the bar, while its axis gives the fidelity regained. Noises interact, so the height of the
whole bar is not exactly the fidelity lost to all of them. The subtitle gives the fidelity under the full model.

A noise only contributes if the circuits trigger it, so noise attached to a gate or qubit that your own circuit does not
use will show no contribution.

Summary of Noise Types
----------------------

Some of the noise passes available in QiliSDK can be used for both digital circuits 
and analog schedules, while others are specific to one or the other:

.. table::
   :align: left
   :widths: auto

   ========================================================================== ==================== ======================
   Noise Type                                                                 Digital Propagation  Analog Evolution
   ========================================================================== ==================== ======================
   :class:`~qilisdk.noise.representations.KrausChannel`                       ✔                                
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.representations.LindbladGenerator`                                       ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.pauli_channel.PauliChannel`                         ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.bit_flip.BitFlip`                                   ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.phase_flip.PhaseFlip`                               ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.depolarizing.Depolarizing`                          ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.amplitude_damping.AmplitudeDamping`                 ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.dephasing.Dephasing`                                ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.gaussian_perturbation.GaussianPerturbation`         ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.offset_perturbation.OffsetPerturbation`             ✔                    ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.readout_assignment.ReadoutAssignment`               ✔
   -------------------------------------------------------------------------- -------------------- ----------------------
   :class:`~qilisdk.noise.environment_noise.EnvironmentNoise`                 ✔                    ✔
   ========================================================================== ==================== ======================


Things to note
------------------

- Global noise acts on all qubits for all gates, including controls.
- Gate noise applies to all qubits that a gate acts on, so if you put noise on a CNOT, it will apply to both the controls and the targets.
- Noise applied to a specific qubit will only ever target that qubit, even if the gate applying the noise acts on multiple qubits.
- :class:`~qilisdk.noise.environment_noise.EnvironmentNoise` adds non-Markovian noise, from hidden environment qubits coupled to the system, and is only supported by :class:`~qilisdk.backends.qilisim.QiliSim`. See :doc:`noise_non_markovian`.