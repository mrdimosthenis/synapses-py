# Synapses

A plug-and-play library for **neural networks** written in **Python**!

API documentation: <https://mrdimosthenis.github.io/synapses-py/>

```python
# run
pip install synapses_pypi==8.0.0rc1
# in the directory of your project
```

## Neural Network

### Create a neural network

Import the library, create a `NeuralNetwork` and provide the size of each
_layer_.

```python
from synapses_py import NeuralNetwork, ActivationFunction, DataPreprocessor, Statistics

layers = [4, 6, 5, 3]
neuralNetwork = NeuralNetwork(layers)
```

`neuralNetwork` has 4 layers. The first layer has 4 input nodes and the last
layer has 3 output nodes. There are 2 hidden layers with 6 and 5 neurons
respectively.

A reproducible network can be created by providing a seed:

```python
seededNetwork = NeuralNetwork(layers, seed=1000)
```

A network can also be created from its JSON representation:

```python
loadedNetwork = NeuralNetwork(json)
```

### Get a prediction

```python
inputValues = [1.0, 0.5625, 0.511111, 0.47619]
prediction = neuralNetwork.prediction(inputValues)
```

`prediction` should be something like `[ 0.8296, 0.6996, 0.4541 ]`.

Note that the lengths of `inputValues` and `prediction` equal to the sizes of the
input and output layers respectively.

### Fit network

```python
learningRate = 0.5
expectedOutput = [0.0, 1.0, 0.0]

neuralNetwork.fit(
    learningRate,
    inputValues,
    expectedOutput
)
```

`fit` adjusts the weights of `neuralNetwork` to a single observation in place.

To train a neural network, fit with multiple datapoints, for example:

```python
dataset = [
    ([0.0, 0.0], [0.0]),
    ([0.0, 1.0], [1.0]),
    ([1.0, 0.0], [1.0]),
    ([1.0, 1.0], [0.0])
]

for epoch in range(1000):
    for inputValues, expectedOutput in dataset:
        neuralNetwork.fit(
            learningRate,
            inputValues,
            expectedOutput
        )
```

### Create a customized neural network

The _activation function_ of the neurons created with `NeuralNetwork(layers)` is
a sigmoid one. If you want to customize the _activation functions_ and the
_weight distribution_, pass them to the constructor.

```python
from random import random

def activationF(layerIndex):
    if layerIndex == 0:
        return ActivationFunction.sigmoid
    elif layerIndex == 1:
        return ActivationFunction.identity
    elif layerIndex == 2:
        return ActivationFunction.leakyReLU
    else:
        return ActivationFunction.tanh

def weightInitF(_layerIndex):
    return 1.0 - 2.0 * random()

customizedNetwork = NeuralNetwork(
    layers,
    activationF,
    weightInitF
)
```

## Visualization

Call `toSvg` to take a brief look at its _svg drawing_.

![Network Drawing](https://github.com/mrdimosthenis/synapses-py/blob/master/network-drawing.png?raw=true)

The color of each neuron depends on its _activation function_
while the transparency of the synapses depends on their _weight_.

```python
svg = customizedNetwork.toSvg()
```

## Save and load a neural network

JSON instances are **compatible** across platforms!
We can generate, train and save a neural network in Python
and then load and make predictions in JavaScript!

### toJson

Call `toJson` on a neural network and get a string representation of it.
Use it as you like. Save `json` in the file system or insert into a database
table.

```python
json = customizedNetwork.toJson()
```

### ofJson

```python
loadedNetwork = NeuralNetwork(json)
```

`NeuralNetwork(json)` turns a json string into a neural network.

## Encoding and decoding

_One hot encoding_ is a process that turns discrete attributes into a list of
_0.0_ and _1.0_.
_Minmax normalization_ scales continuous attributes into values between _0.0_
and _1.0_.
You can use `DataPreprocessor` for datapoint encoding and decoding.

The first parameter of the `DataPreprocessor` constructor is a list of tuples
_(attributeName, discreteOrNot)_.

```python
setosaDatapoint = {
    "petal_length": "1.5",
    "petal_width": "0.1",
    "sepal_length": "4.9",
    "sepal_width": "3.1",
    "species": "setosa"
}

versicolorDatapoint = {
    "petal_length": "3.8",
    "petal_width": "1.1",
    "sepal_length": "5.5",
    "sepal_width": "2.4",
    "species": "versicolor"
}

virginicaDatapoint = {
    "petal_length": "6.0",
    "petal_width": "2.2",
    "sepal_length": "5.0",
    "sepal_width": "1.5",
    "species": "virginica"
}

datasetList = [
    setosaDatapoint,
    versicolorDatapoint,
    virginicaDatapoint
]

dataPreprocessor = DataPreprocessor(
    [("petal_length", False),
     ("petal_width", False),
     ("sepal_length", False),
     ("sepal_width", False),
     ("species", True)],
    iter(datasetList)
)

encodedDatapoints = map(
    dataPreprocessor.encodedDatapoint,
    datasetList
)
```

`encodedDatapoints` equals to:

```json
[ [ 0.0     , 0.0     , 0.0     , 1.0     , 0.0, 0.0, 1.0 ],
  [ 0.511111, 0.476190, 1.0     , 0.562500, 0.0, 1.0, 0.0 ],
  [ 1.0     , 1.0     , 0.166667, 0.0     , 1.0, 0.0, 0.0 ] ]
```

Save and load the preprocessor by calling `dataPreprocessor.toJson()` and
`DataPreprocessor(json)`.

## Evaluation

To evaluate a neural network, you can call
`Statistics.rootMeanSquareError` and provide the expected and predicted values.

```python
expectedWithOutputValuesList = [
    ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 1.0], [0.0, 1.0, 1.0])
]

rmse = Statistics.rootMeanSquareError(
    iter(expectedWithOutputValuesList)
)
```
