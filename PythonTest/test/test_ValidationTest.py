import unittest

from synapses_py import NeuralNetwork


class TestValidation(unittest.TestCase):

    def setUp(self):
        self.network = NeuralNetwork.initWithSeed(1000, [2, 3, 1])

    def test_prediction_rejects_mismatched_input_size(self):
        with self.assertRaises(ValueError):
            NeuralNetwork.prediction(self.network, [0.2])

    def test_errors_rejects_mismatched_input_size(self):
        with self.assertRaises(ValueError):
            NeuralNetwork.errors(self.network, 0.1, [0.2], [0.9])

    def test_errors_rejects_mismatched_expected_output_size(self):
        with self.assertRaises(ValueError):
            NeuralNetwork.errors(self.network, 0.1, [0.2, 0.6], [0.9, 0.1])

    def test_fit_rejects_mismatched_input_size(self):
        with self.assertRaises(ValueError):
            NeuralNetwork.fit(self.network, 0.1, [0.2], [0.9])

    def test_fit_rejects_mismatched_expected_output_size(self):
        with self.assertRaises(ValueError):
            NeuralNetwork.fit(self.network, 0.1, [0.2, 0.6], [0.9, 0.1])


if __name__ == '__main__':
    unittest.main()
