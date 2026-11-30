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

.. _classical_registers:

Classical Registers
^^^^^^^^^^^^^^^^^^^

A circuit can also hold a register of classical bits, set with the ``nbits`` argument. A measurement stores its outcomes in
that register when it is given the bits to store them ``onto``, one bit per measured qubit:

.. code-block:: python

    from qilisdk.backends import QiliSim
    from qilisdk.digital import CNOT, Circuit, H, M, X
    from qilisdk.functionals import DigitalPropagation
    from qilisdk.readout import Readout

    # Three qubits and a register of two classical bits
    circuit = Circuit(nqubits=3, nbits=2)
    circuit.add([H(0), CNOT(0, 1), X(2)])

    # Measure qubits 0 and 1 as usual, and store the outcome of qubit 2 in bit 0
    circuit.add(M(0, 1))
    circuit.add(M(2, onto=0))

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.get_samples())

**Output**

::

    {'001|10': 505, '111|10': 495}

Once a measurement stores into the register, every sample shows the measured qubits, a ``|`` separator and then the
classical bits, starting from bit 0. A qubit measured onto a bit still appears in the qubit part of the sample, and a bit
that no measurement writes to reads ``0``. Circuits that never measure onto a bit return their samples exactly as before,
even if they declare a register.

Measuring several qubits at once takes one bit per qubit, in the same order, so ``M(0, 2, onto=[1, 0])`` stores qubit 0
in bit 1 and qubit 2 in bit 0. A bit outside the register raises a :class:`~qilisdk.digital.exceptions.BitOutOfRangeError`.

Measurements onto bits can also be made in the middle of a circuit, and every bit keeps the outcome of its own shot. Here
the ``CNOT`` copies whatever the first measurement found, so the bit always agrees with both final qubits:

.. code-block:: python

    circuit = Circuit(nqubits=2, nbits=1)
    circuit.add([H(0), M(0, onto=0), CNOT(0, 1), M(0, 1)])

    result = QiliSim().execute(DigitalPropagation(circuit), Readout().with_sampling(nshots=1000))
    print(result.get_samples())

**Output**

::

    {'00|0': 522, '11|1': 478}

.. note::

    QiliSim simulates circuits that measure onto bits shot by shot, so every measurement in them, stored or not,
    collapses each shot onto its own outcome. This works with every simulation method that can sample, but only with
    sampling readouts, and no intermediate results are returned. The other backends only support measurements onto bits
    at the end of the circuit, after every other gate, and raise a ``NotImplementedError`` otherwise.

When drawn, each classical bit gets its own double-lined wire below the qubits, and every measurement onto a bit gets its
own column with an arrow down to that bit.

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