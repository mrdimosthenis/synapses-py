import unittest

from synapses_py import NeuralNetwork


class TestValidation(unittest.TestCase):

    def setUp(self):
        self.network = NeuralNetwork([2, 3, 1], 1000)

    def test_prediction_rejects_mismatched_input_size(self):
        with self.assertRaises(ValueError):
            self.network.prediction([0.2])

    def test_errors_rejects_mismatched_input_size(self):
        with self.assertRaises(ValueError):
            self.network.errors(0.1, [0.2], [0.9])

    def test_errors_rejects_mismatched_expected_output_size(self):
        with self.assertRaises(ValueError):
            self.network.errors(0.1, [0.2, 0.6], [0.9, 0.1])

    def test_fit_rejects_mismatched_input_size(self):
        with self.assertRaises(ValueError):
            self.network.fit(0.1, [0.2], [0.9])

    def test_fit_rejects_mismatched_expected_output_size(self):
        with self.assertRaises(ValueError):
            self.network.fit(0.1, [0.2, 0.6], [0.9, 0.1])


if __name__ == '__main__':
    unittest.main()
