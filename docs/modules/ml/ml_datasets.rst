Datasets
--------

The :mod:`~qilisdk.ml.datasets` module provides a family of equation-based generators for various
datasets that are commonly used in machine-learning research. 
Every generator derives from :class:`~qilisdk.ml.datasets.dataset.Dataset` and exposes a common
:meth:`~qilisdk.ml.datasets.dataset.Dataset.generate` method:

.. code-block:: python

    from qilisdk.ml.datasets import NARMA

    dataset = NARMA(order=10, seed=0)
    sample = dataset.generate(1000)
    inputs, targets = sample

The returned :class:`~qilisdk.ml.datasets.dataset.DatasetSample` is an ``(inputs, targets)`` pair.

You can also visualize the generated datasets using the `.draw()` method of each generator:

.. code-block:: python

    from qilisdk.ml.datasets import NARMA

    dataset = NARMA(order=10, seed=0)
    sample = dataset.generate(1000)
    dataset.draw(sample, style="1d")

Available generators
====================

- :class:`~qilisdk.ml.datasets.narma.NARMA` --- Nonlinear Auto-Regressive Moving Average system identification.
- :class:`~qilisdk.ml.datasets.mackey_glass.MackeyGlass` --- Mackey--Glass chaotic delay differential equation.
- :class:`~qilisdk.ml.datasets.lorenz.Lorenz` --- Lorenz attractor.
- :class:`~qilisdk.ml.datasets.santa_fe_laser.SantaFeLaser` --- Santa Fe laser intensity (Lorenz--Haken equations).
- :class:`~qilisdk.ml.datasets.henon.HenonMap` --- Hénon map.
- :class:`~qilisdk.ml.datasets.logistic_map.LogisticMap` --- Logistic map.
- :class:`~qilisdk.ml.datasets.circle.Circle` --- Circle classification.

NARMA
=====

The Nonlinear Auto-Regressive Moving Average (:class:`~qilisdk.ml.datasets.narma.NARMA`) benchmark is a
system-identification task. A random input stream :math:`u(t) \sim \mathcal{U}(0, 0.5)` drives an order-:math:`n`
nonlinear recurrence whose output :math:`y(t)` must be predicted from :math:`u`:

.. math::

    y(t+1) = \alpha\, y(t)
             + \beta\, y(t) \sum_{i=0}^{n-1} y(t-i)
             + \gamma\, u(t-n+1)\, u(t)
             + \delta.

The default coefficients :math:`(\alpha, \beta, \gamma, \delta) = (0.3, 0.05, 1.5, 0.1)` correspond to the ubiquitous
``NARMA10`` task (``order=10``). Unlike the other generators, ``inputs`` are the random drive :math:`u` and ``targets``
are the system response :math:`y`; both are shaped ``(npoints, 1)``. Because the drive is random, a ``seed`` can be specified to ensure reproducibility.

.. code-block:: python

    from qilisdk.ml.datasets import NARMA

    inputs, targets = NARMA(order=10, input_range=(0.0, 0.5), seed=42).generate(2000)
    print(inputs.shape, targets.shape)

MackeyGlass
===========

The :class:`~qilisdk.ml.datasets.mackey_glass.MackeyGlass` system is a nonlinear delay differential equation that
produces a chaotic attractor:

.. math::

    \frac{dx}{dt} = \beta\, \frac{x(t - \tau)}{1 + x(t - \tau)^{n}}
                    - \gamma\, x(t).

With the standard parameters :math:`\beta = 0.2`, :math:`\gamma = 0.1`, :math:`n = 10`, the behaviour is set by the
delay :math:`\tau`: the series is periodic for small :math:`\tau`, mildly chaotic at :math:`\tau = 17`, and increasingly
chaotic beyond. The equation is integrated with a fixed-step RK4 scheme at resolution ``dt`` and sub-sampled every
``sample_every`` steps.

.. code-block:: python

    from qilisdk.ml.datasets import MackeyGlass

    inputs, targets = MackeyGlass(tau=17.0).generate(2000)
    print(inputs.shape, targets.shape)

Lorenz
======

The :class:`~qilisdk.ml.datasets.lorenz.Lorenz` attractor is a three-dimensional chaotic dynamical system:

.. math::

    \dot{x} = \sigma (y - x), \quad
    \dot{y} = x (\rho - z) - y, \quad
    \dot{z} = x y - \beta z.

The trajectory is integrated with RK4 and sub-sampled, yielding a ``horizon``-step-ahead prediction task over the
three-dimensional state, so ``inputs`` and ``targets`` are both shaped ``(npoints, 3)``.

.. code-block:: python

    from qilisdk.ml.datasets import Lorenz

    inputs, targets = Lorenz(sigma=10.0, rho=28.0).generate(2000)
    print(inputs.shape, targets.shape)

SantaFeLaser
============

The original *Santa Fe Time Series Competition* Data Set A is a recording of the chaotic intensity pulsations of a
far-infrared :math:`\mathrm{NH_3}` laser. Rather than shipping the recording,
:class:`~qilisdk.ml.datasets.santa_fe_laser.SantaFeLaser` reproduces the same qualitative dynamics from first
principles using the single-mode **Lorenz--Haken** laser equations:

.. math::

    \dot{E} = \sigma (P - E), \quad
    \dot{P} = E (\rho - N) - P, \quad
    \dot{N} = E P - \beta N,

where :math:`E` is the field amplitude, :math:`P` the polarization and :math:`N` the population inversion. The measured
quantity is the laser **intensity** :math:`I \propto E^2`, which is non-negative and reproduces the behaviour of the
Santa Fe recording. Both ``inputs`` and ``targets`` are shaped ``(npoints, 1)``.

.. code-block:: python

    from qilisdk.ml.datasets import SantaFeLaser

    inputs, targets = SantaFeLaser().generate(2000)
    print(inputs.min() >= 0.0)

HenonMap
========

The :class:`~qilisdk.ml.datasets.henon.HenonMap` is a two-dimensional discrete chaotic system:

.. math::

    x_{n+1} = 1 - a\, x_n^2 + y_n, \qquad
    y_{n+1} = b\, x_n,

which is chaotic for the parameters :math:`a = 1.4`, :math:`b = 0.3`. :meth:`generate` returns a ``horizon``-step-ahead
prediction task over the two-dimensional state, so ``inputs`` and ``targets`` are both shaped ``(npoints, 2)``.

.. code-block:: python

    from qilisdk.ml.datasets import HenonMap

    inputs, targets = HenonMap(a=1.4, b=0.3).generate(2000)
    print(inputs.shape, targets.shape)

LogisticMap
===========

The :class:`~qilisdk.ml.datasets.logistic_map.LogisticMap` is a simple one-dimensional chaotic system:

.. math::

    x_{n+1} = r\, x_n (1 - x_n),

which becomes chaotic as the growth rate :math:`r` approaches 4 (the default :math:`r = 3.9` sits well inside the
chaotic regime). :meth:`generate` returns a ``horizon``-step-ahead prediction task, so ``inputs`` and ``targets`` are
shaped ``(npoints, 1)``.

.. code-block:: python

    from qilisdk.ml.datasets import LogisticMap

    inputs, targets = LogisticMap(r=3.9, horizon=1).generate(2000)
    print(inputs.shape, targets.shape)

Circle
======

The :class:`~qilisdk.ml.datasets.circle.Circle` dataset is a two-dimensional binary classification task. Points
:math:`(x, y)` are sampled uniformly from the unit square and labelled ``1`` if they lie inside a circle of radius
:math:`r` centred at :math:`(0.5, 0.5)`, and ``0`` otherwise. The default radius :math:`r = 1 / \sqrt{2\pi}` makes
the circle cover half of the square, so the two classes are balanced. A ``margin`` leaves an empty band around the
boundary, making the classes easier to separate. ``inputs`` are the points, shaped ``(npoints, 2)``, and ``targets``
are the labels, shaped ``(npoints, 1)``. When drawn, the points are coloured by class.

The sampling square :math:`[a, b]^2` is set by ``bounds=(a, b)``, and ``center`` places the circle anywhere, e.g.
``Circle(center=(0.8, 0.8), radius=0.05)`` gives a small offset circle in the unit square. By default the circle sits
at the centre of the square with radius :math:`(b - a) / \sqrt{2\pi}`, which keeps the classes balanced.

.. code-block:: python

    from qilisdk.ml.datasets import Circle

    dataset = Circle(margin=0.05, seed=0)
    sample = dataset.generate(2000)
    dataset.draw(sample)

    offset = Circle(bounds=(0.0, 2.0), center=(1.4, 0.6), radius=0.4, seed=0)
    offset.draw(offset.generate(2000))
