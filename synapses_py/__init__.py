"""Synapses is a lightweight library for neural networks in pure Python.

The public API consists of four classes:

- `ActivationFunction` - activation functions assignable to neurons.
- `NeuralNetwork` - create, train, query, serialize and draw networks.
- `DataPreprocessor` - encode and decode datapoints.
- `Statistics` - evaluation metrics.

Networks are mutable: `NeuralNetwork.fit` updates the network in place.

Basic usage:

```python
from synapses_py import NeuralNetwork

layers = [4, 6, 5, 3]
network = NeuralNetwork(layers)
prediction = network.prediction([1.0, 0.5625, 0.511111, 0.47619])

network.fit(0.5, [1.0, 0.5625, 0.511111, 0.47619], [0.0, 1.0, 0.0])
json_data = network.toJson()
svg = network.toSvg()
```
"""

from synapses_py.library import (
    ActivationFunction,
    DataPreprocessor,
    NeuralNetwork,
    Statistics,
)

__all__ = [
    'ActivationFunction',
    'DataPreprocessor',
    'NeuralNetwork',
    'Statistics',
]
