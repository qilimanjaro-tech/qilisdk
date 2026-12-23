Shor's Algorithm
---------------------

The :class:`~qilisdk.algorithms.shors_algorithm.ShorsAlgorithm` functional factors an integer. It picks random bases,
measures their period with the :meth:`~qilisdk.digital.circuit.Circuit.period_finding` circuit, and turns the period into
factors, trying another base whenever one does not work. See the
:doc:`Shor's algorithm tutorial </tutorials/applications/application_shors>` for how each step works.

**Parameters**

- **to_factor** (int): The composite number to factor, at least 4.
- **max_attempts** (int, optional): The maximum number of random bases to try. Defaults to 10.
- **seed** (int, optional): Seed for the choice of bases. Set the seed of the backend too for fully reproducible runs.

**Returns**

- :class:`~qilisdk.algorithms.shors_algorithm_result.ShorsAlgorithmResult`: The two ``factors``, with the ``base`` and
  ``period`` that led to them. The result of every circuit executed on the backend is available through
  ``get_original_results()``.

**Usage Example**

.. code-block:: python

    from qilisdk.algorithms import ShorsAlgorithm
    from qilisdk.backends import QiliSim
    from qilisdk.readout import Readout

    result = QiliSim().execute(ShorsAlgorithm(15), Readout().with_sampling(nshots=100))
    print(result.factors)  # (3, 5)

.. note::

   The readout must include sampling, as the period is read from the measured samples.

The circuit uses ``3 * n`` qubits for an ``n``-bit number, so only small numbers can be factored in simulation.
