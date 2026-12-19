import unittest

from helpers import assert_close
from synapses_py import Statistics


class TestStatistics(unittest.TestCase):

    def test_root_mean_square_error(self):
        expected_with_output_values = [
            ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [0.0, 1.0, 1.0])
        ]
        assert_close(
            self,
            0.7071067811865476,
            Statistics.rootMeanSquareError(
                iter(expected_with_output_values)
            )
        )


if __name__ == '__main__':
    unittest.main()
