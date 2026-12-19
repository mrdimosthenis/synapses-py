import random
import unittest
from pathlib import Path

from helpers import assert_lists_close
from synapses_py import ActivationFunction, NeuralNetwork

RESOURCES = Path(__file__).resolve().parents[2] / "resources"


class TestCustomizedNetworkTest(unittest.TestCase):

    def setUp(self):
        layers = [4, 6, 5, 3]

        def activation_f(layer_index: int) -> ActivationFunction:
            if layer_index == 0:
                return ActivationFunction.sigmoid
            elif layer_index == 1:
                return ActivationFunction.identity
            elif layer_index == 2:
                return ActivationFunction.leakyReLU
            else:
                return ActivationFunction.tanh

        rnd = random.Random(1000)

        def weight_init_f(_layer_index: int) -> float:
            return 1.0 - 2.0 * rnd.random()

        self.just_created_network = NeuralNetwork.customizedInit(
            layers,
            activation_f,
            weight_init_f
        )
        self.network_json = (RESOURCES / "network.json").read_text()
        self.network_svg = (RESOURCES / "drawing.svg").read_text()
        self.network = NeuralNetwork.ofJson(self.network_json)
        self.input_values = [1.0, 0.5625, 0.511111, 0.47619]
        self.expected_output = [0.4, 0.05, 0.2]
        self.prediction = NeuralNetwork.prediction(
            self.network,
            self.input_values
        )

    def test_neural_network_of_to_json(self):
        just_created_json = NeuralNetwork.toJson(self.just_created_network)
        net_json = NeuralNetwork.ofJson(just_created_json)
        self.assertEqual(
            just_created_json,
            NeuralNetwork.toJson(net_json)
        )

    def test_neural_network_prediction(self):
        assert_lists_close(
            self,
            [-0.013959435951885571, -0.16770539176070537, 0.6127887629040738],
            self.prediction
        )

    def test_neural_network_normal_errors(self):
        assert_lists_close(
            self,
            [
                0.14495700304044301,
                0.11960218732357267,
                -0.020697751199962006,
                0.16262549411136246
            ],
            NeuralNetwork.errors(
                self.network,
                0.01,
                self.input_values,
                self.expected_output
            )
        )

    def test_neural_network_zero_errors(self):
        assert_lists_close(
            self,
            [0.0, 0.0, 0.0, 0.0],
            NeuralNetwork.errors(
                self.network,
                0.01,
                self.input_values,
                self.prediction
            )
        )

    def test_fit_neural_network_prediction(self):
        fit_network = NeuralNetwork.fit(
            self.network,
            0.01,
            self.input_values,
            self.expected_output
        )
        assert_lists_close(
            self,
            [
                0.042739578764603055,
                -0.1512597400936579,
                0.5632363212359351
            ],
            NeuralNetwork.prediction(fit_network, self.input_values)
        )

    def test_neural_network_of_to_svg(self):
        self.assertEqual(
            self.network_svg,
            NeuralNetwork.toSvg(self.network)
        )


if __name__ == '__main__':
    unittest.main()
