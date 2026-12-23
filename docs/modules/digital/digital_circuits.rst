Circuits
--------

Quantum circuits can be built using the :class:`~qilisdk.digital.circuit.Circuit` class. You can sequentially add gates to define the circuit:

**Initialization**

.. code-block:: python

    from qilisdk.digital import Circuit

    # Create a 3-qubit circuit
    circuit = Circuit(nqubits=3)

**Adding Gates**

.. code-block:: python

  from qilisdk.digital import H, CNOT

  circuit.add(H(0))  # Hadamard on qubit 0
  circuit.add(CNOT(0, 1))  # CNOT: control 0 → target 2
  circuit.draw()

You can also add or insert multiple gates at once:

.. code-block:: python

  from qilisdk.digital import X, RX
  import numpy as np

  circuit.add([X(0), RX(1, theta=np.pi / 2)])
  circuit.insert([H(2), CNOT(2, 1)], index=1)
  circuit.insert(X(0), 0)

Circuits can be appended or prepended, and the ``+`` operator mirrors those behaviors:

.. code-block:: python

  left = Circuit(2)
  left.add(H(0))

  right = Circuit(2)
  right.add(CNOT(0, 1))

  left.append(right)
  # Equivalent: left = left + right

  extra = X(1)
  # Equivalent to left.insert(extra, index=0)
  left = extra + left
 
**Generating Random Circuits**

You can also initialize a random circuit with a specified number of gates using the :meth:`~qilisdk.digital.circuit.Circuit.random` method:

.. code-block:: python

    from qilisdk.digital import Circuit, X, H, CNOT
    c = Circuit.random(
        nqubits=3,
        single_qubit_gates=[X, H],
        two_qubit_gates=[CNOT],
        ngates=10,
        seed=42,
    )
    circuit.draw()

**Preparing a State**

The :meth:`~qilisdk.digital.circuit.Circuit.from_state` method builds a circuit that prepares a given ket, starting from the all-zero state:

.. code-block:: python

    from qilisdk.core import QTensor
    from qilisdk.digital import Circuit

    state = QTensor.random(3, seed=42)
    circuit = Circuit.from_state(state)
    circuit.draw()

The circuit only uses ``RY``, ``RZ`` and ``CNOT`` gates, following the uniformly controlled rotation construction of `Möttönen et al. <https://arxiv.org/abs/quant-ph/0407010>`_. A general ``n``-qubit state needs at most ``2**(n+1) - 4`` CNOTs, while simpler states such as basis states, uniform superpositions or states with real amplitudes need fewer gates. The state is prepared up to a global phase, and an unnormalized ket is normalized with a warning.

.. _classical_registers:

Classical Registers
^^^^^^^^^^^^^^^^^^^

Measurements store their outcomes in classical bits, which are grouped into named registers. A measurement that is not
told where to store its outcomes uses the circuit's ``default`` register, which has one bit per qubit, and stores each
outcome in the bit with the same index as the qubit. To store them anywhere else, create a
:class:`~qilisdk.digital.classical_register.ClassicalRegister` and measure ``onto`` it:

.. code-block:: python

    from qilisdk.backends import QiliSim
    from qilisdk.digital import CNOT, Circuit, ClassicalRegister, H, M, X
    from qilisdk.functionals import DigitalPropagation
    from qilisdk.readout import Readout

    syndrome = ClassicalRegister(nbits=2, name="syndrome")
    flag = ClassicalRegister(nbits=1, name="flag")

    circuit = Circuit(nqubits=3)
    circuit.add([H(0), CNOT(0, 1), X(2)])

    # Store qubits 0 and 1 in the two bits of the syndrome, and qubit 2 in the flag
    circuit.add(M(0, 1, onto=syndrome))
    circuit.add(M(2, onto=flag))

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.get_samples())
    print(result.get_samples(register="syndrome"))
    print(result.get_samples(register=syndrome[1]))
    print(result.get_classical_registers())

**Output**

::

    {'00 1': 500, '11 1': 500}
    {'00': 500, '11': 500}
    {'0': 500, '1': 500}
    (ClassicalRegister(nbits=2, name='syndrome'), ClassicalRegister(nbits=1, name='flag'))

The samples are the registers written by the final block of measurements, separated by spaces, in the order in which the
circuit first uses them, which is also the order of ``get_classical_registers``. Give ``get_samples`` a register, its name
or one of its bits to only get that one. If several measurements write to the same bit, the last one wins, and a bit that
none of them writes to is shown as ``_``, like an unmeasured qubit, or left out with ``expand_samples=False``. A circuit
with no final measurements reads every qubit into the ``default`` register at the end. A circuit that only uses the
``default`` register therefore gives plain bitstrings, with one character per qubit.

A measurement takes one bit per measured qubit, in the same order. Index a register to choose its bits, which may come
from different registers:

.. code-block:: python

    circuit = Circuit(nqubits=3)
    circuit.add(M(0, onto=syndrome[1]))
    circuit.add(M(1, 2, onto=[syndrome[0], flag[0]]))

A register joins a circuit the first time a measurement stores into it, or a :ref:`condition <classically_conditioned_gates>`
reads it. ``circuit.classical_registers`` lists the
registers of a circuit, and ``circuit.get_classical_register`` retrieves one by name, or one of its bits:

.. code-block:: python

    circuit.add(M(0, 1, onto=circuit.get_classical_register("syndrome")))
    circuit.add(M(2, onto=circuit.get_classical_register("syndrome", index=0)))

Two registers with the same name and size are the same register, also when they come from different circuits that are
joined together. A circuit can't have two registers with the same name but different sizes, so this raises an error.

The ``default`` register is the exception, since it grows when a measurement needs more bits. This matters for circuits
transpiled onto a larger device. They keep the registers of the original circuit, so their samples have the same bits in
the same order even if the measurements moved to other qubits, until a measurement of another qubit is added.

Measurements in the middle of a circuit are reported as intermediate results, as usual, and do not appear in the final
samples, even if they store into another register. Each result is sampled separately, so the counts of a qubit measured
twice can differ slightly. Here only qubit 1 is measured at the end, so only bit 1 is read:

.. code-block:: python

    circuit = Circuit(nqubits=2)
    circuit.add([H(0), M(0), CNOT(0, 1), M(1)])

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.get_samples())
    print(result.intermediate_results[0].get_samples())

**Output**

::

    {'_0': 485, '_1': 515}
    {'0_': 500, '1_': 500}

Any gate after a measurement makes it a mid-circuit one, even if the gate acts on other qubits, but a barrier does not.
The transpiler never moves gates across a measurement, so this stays the same. However, if all of the gates between two
measurements cancel out then there is nothing left to separate them, and they become a single block.

By default a measurement collapses the state of the qubits it measures, so the rest of the circuit acts on the
post-measurement state. ``M(0, collapse=False)`` still records the outcome as an intermediate result, but leaves the
state untouched, which is cheaper to simulate. Here the two Hadamards cancel because the measurement between them does
not collapse:

.. code-block:: python

    circuit = Circuit(nqubits=1)
    circuit.add([H(0), M(0, collapse=False), H(0), M(0)])

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.get_samples())

**Output**

::

    {'0': 1000}

Only the statevector methods of QiliSim can collapse the state mid-circuit. The stabilizer and MPS methods ignore it
with a warning, and the other backends do not support mid-circuit measurements.

The state after a collapse is mixed, so QiliSim continues with a density matrix, which is also what a state tomography
readout returns. It takes far more memory than a state vector, and QiliSim raises an error if it can't fit in the memory
of the machine. To simulate larger circuits, set a :class:`~qilisdk.backends.backend_config.MonteCarloConfig` to sample
the collapse with a number of state vectors instead:

.. code-block:: python

    from qilisdk.backends import ExecutionConfig, MonteCarloConfig

    circuit = Circuit(nqubits=16)
    circuit.add([H(0), M(0), H(0), M(0)])

    backend = QiliSim(execution_config=ExecutionConfig(monte_carlo=MonteCarloConfig(trajectories=100)))
    result = backend.execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000, expand_samples=False))
    print(result.get_samples())

**Output**

::

    {'0': 510, '1': 490}

When a circuit measures a qubit onto anything other than its own bit of the ``default`` register, its drawing gives each
classical bit its own double-lined wire below the qubits, labelled with the name of its register, and every measurement
its own column with an arrow down to its bit. ``circuit.draw(force_classical_registers=True)`` draws them for any circuit.

.. _classically_conditioned_gates:

Classically Conditioned Gates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A gate can depend on what was measured earlier in the circuit. ``gate.conditioned_on(bit)`` only applies the gate when the
bit holds 1, and ``gate.conditioned_on(register, value)`` only when the whole register holds ``value``. This resets a
qubit by measuring it and flipping it back whenever the outcome was 1, so it always ends in 0:

.. code-block:: python

    flag = ClassicalRegister(nbits=1, name="flag")
    circuit = Circuit(nqubits=1)
    circuit.add([H(0), M(0, onto=flag)])
    circuit.add(X(0).conditioned_on(flag[0]))
    circuit.add(M(0))

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.intermediate_results[0].get_samples())
    print(result.get_samples())

**Output**

::

    {'0': 485, '1': 515}
    {'0': 1000}

A register is read as a binary number with bit 0 as its most significant bit, which is how it is written in the samples,
so ``X(0).conditioned_on(register, value=2)`` applies when the samples of a register of two bits would read ``10``. A
bit that no measurement has stored into yet holds 0. Any gate can be conditioned except a measurement, a barrier, a
reset or a gate that is already conditioned, and the transpiler conditions every gate that it decomposes a conditioned gate into.

The value a condition reads is the reported one, so a readout error also changes which gates are applied. A condition
can't read a bit last written by a measurement with ``collapse=False``, since the state then does not match any single
outcome. Only the statevector methods of QiliSim support conditioned gates, with or without a
:class:`~qilisdk.backends.backend_config.MonteCarloConfig`, and the other methods and backends raise an error, as does
exporting them to OpenQASM or QIR. Without a ``MonteCarloConfig``, QiliSim keeps a density matrix for every value of the
bits that are still to be read, so each measured bit that a later condition reads can double the memory it needs.

In a drawing, a double line runs down from a conditioned gate to each bit it reads, ending in a filled dot if the bit
must be 1 and a hollow one if it must be 0.

.. _resetting_qubits:

Resetting Qubits
^^^^^^^^^^^^^^^^

:class:`~qilisdk.digital.gates.Reset` returns qubits to :math:`|0\rangle` whatever state they are in, so that they can be
used again later in the circuit. Unlike the measurement and conditioned gate above, it needs no classical register and
adds no intermediate results:

.. code-block:: python

    from qilisdk.digital import CNOT, Reset

    circuit = Circuit(nqubits=2)
    circuit.add([H(0), CNOT(0, 1)])
    circuit.add(Reset(0))
    circuit.add(M(0, 1))

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.get_samples())

**Output**

::

    {'00': 493, '01': 507}

Resetting a qubit that is entangled with others leaves those in a mixed state, as it does here to qubit 1. QiliSim
therefore continues with a density matrix, unless a :class:`~qilisdk.backends.backend_config.MonteCarloConfig` is set to
sample the reset with state vectors instead. Only the statevector methods of QiliSim support resets, and the other methods
and backends raise an error. Resets can be exported to and imported from OpenQASM, but not QIR.

Parameterized Circuits
^^^^^^^^^^^^^^^^^^^^^^

Circuits can include parameterized gates. Adding them is similar to regular gates:

.. code-block:: python

    from qilisdk.digital import Circuit, RX
    import numpy as np

    circuit = Circuit(1)
    circuit.add(RX(0, theta=np.pi))

You can retrieve the current parameter using:

.. code-block:: python

    print("Initial Parameters:", circuit.get_parameters())


**Output:**

::

    Initial Parameters: {'RX(0)_theta_0': 3.141592653589793}


You can also retrieve a list containing only the current parameter values:

.. code-block:: python

    print("Initial parameter values:", circuit.get_parameter_values())


**Output:**

::

    Initial parameter values: [3.141592653589793]


To update parameters by their keys:

.. code-block:: python

    circuit.set_parameters({"RX(0)_theta_0": 2 * np.pi})

To update all parameters with new values:

.. code-block:: python

    circuit.set_parameter_values([2 * np.pi])

.. warning::

    The order of parameters in the list passed to ``set_parameter_values`` must match the order in which the gates were added to the circuit.

Visualization
^^^^^^^^^^^^^^^

Use :meth:`~qilisdk.digital.circuit.Circuit.draw` to render a circuit with Matplotlib. 
By default, the renderer applies the library's built-in styling (including the bundled default font if available). 
You can **bypass all defaults** by passing a custom :class:`~qilisdk.utils.visualization.style.CircuitStyle`, which 
confines styling to the specific call without modifying global Matplotlib settings.

.. code-block:: python

    from qilisdk.digital import Circuit, H, CNOT

    circuit = Circuit(3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 2))

    # Render in a window
    circuit.draw()


**Output**

.. figure:: /_static/circuit.png
    :alt: Example digital circuit rendered with Circuit.draw
    :align: center

    Example circuit produced by ``circuit.draw()``.

The plot can also be saved to a file by providing a filepath to the draw method:

.. code-block:: python

    # Save as SVG (use .png, .pdf, etc. as needed)
    circuit.draw(filepath="my_circuit.svg")

By default, long circuits are wrapped onto multiple rows, to customize this behavior you can use the ``fold`` parameter in the :class:`~qilisdk.utils.visualization.style.CircuitStyle`:

.. code-block:: python

    from qilisdk.digital import Circuit, X
    from qilisdk.utils.visualization import CircuitStyle

    circuit = Circuit(3)
    for _ in range(30):
        circuit.add(X(0))

    # Start a new row every 10 layers, and leave more room between the rows
    circuit.draw(style=CircuitStyle(fold=10, row_separation=1.5))

Custom styling with :class:`~qilisdk.utils.visualization.style.CircuitStyle`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create a style object to control theme, fonts, spacing, DPI, labels, and more. Passing this object to :meth:`~qilisdk.digital.circuit.Circuit.draw` overrides the library defaults for this call.
You can also change if the order of the draw follows the order they are added in or if it compacts the layers as much as possible by changing the parameter **layout** to *"normal"* (default) or *"compact"* respectively.

.. code-block:: python

    from qilisdk.digital import Circuit, H, CNOT
    from qilisdk.utils.visualization import CircuitStyle, light, dark

    circuit = Circuit(3)
    circuit.add(H(0))
    circuit.add(CNOT(0, 2))

    # Example 1: dark theme, larger text, higher DPI
    style_dark = CircuitStyle(
        theme=dark,
        dpi=200,
        fontsize=12,
        title="Teleportation (fragment)",
    )
    circuit.draw(style=style_dark)

    # Example 2: use a system font family and bypass the bundled font
    style_font = CircuitStyle(
        theme=light,
        fontfname=None,                         # do not force a specific TTF file
        fontfamily=["DejaVu Sans", "Arial"],    # fallback list
        fontsize=11,
    )
    circuit.draw(style=style_font, filepath="circuit_custom_font.png")

    # Example 3: adjust layout spacing
    compact = CircuitStyle(
        theme=dark,
        wire_sep=0.45,      # vertical distance between wires (inches)
        layer_sep=0.45,     # horizontal distance between layers (inches)
        gate_margin=0.10,   # side margin inside each layer cell (inches)
        label_pad=0.08,     # left padding for wire labels (inches)
        layout="compact",   # compresses the circuit whenever possible
        title="Compact layout",
    )
    circuit.draw(style=compact)

.. note::

    ``CircuitStyle`` fields map directly to the renderer's layout and font configuration. In particular, you can switch fonts in two ways:
    (1) provide a specific font file via ``fontfname="/path/to/MyFont.ttf"``; or
    (2) set ``fontfname=None`` and choose a family list with ``fontfamily=[...]`` to use system-resolved fonts. Both approaches only affect the current draw call.


Parameter Utilities
^^^^^^^^^^^^^^^^^^^^^^^^

Circuits collect the symbolic parameters contributed by each gate. Beyond the
quick examples above, you can query names, current values, and bounds, or
update them selectively:

.. code-block:: python

    import numpy as np

    from qilisdk.core.variables import Parameter
    from qilisdk.digital import Circuit, RX, RZ

    circuit = Circuit(nqubits=2)
    theta = Parameter("theta", value=np.pi / 4, bounds=(0.0, np.pi))

    circuit.add(RX(0, theta=theta))
    circuit.add(RZ(1, phi=np.pi / 2))

    print(circuit.get_parameter_names())   # ['RX(0)_theta_0', 'RZ(1)_phi_1']
    print(circuit.get_parameters())        # {'RX(0)_theta_0': 0.785..., 'RZ(1)_phi_1': 1.570...}
    print(circuit.get_parameter_bounds())  # {'RX(0)_theta_0': (0.0, 3.1415...), 'RZ(1)_phi_1': (None, None)}

    circuit.set_parameter_bounds({"RX(0)_theta_0": (0.1, np.pi / 2)})
    circuit.set_parameters({"RX(0)_theta_0": np.pi / 3})
    circuit.set_parameter_values([np.pi / 3, np.pi / 2])

These helpers make it straightforward to plug the circuit into classical
optimization loops while keeping parameter metadata synchronized.

.. note::

   Parameterized gates and circuits expose parameter information through
   ``get_parameter_names``, ``get_parameters``, ``get_parameter_values``, and
   the matching ``set_*`` methods.