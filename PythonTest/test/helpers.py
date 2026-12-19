def assert_close(test_case, expected, actual, tolerance=1e-9):
    delta = max(tolerance, abs(expected) * tolerance)
    test_case.assertAlmostEqual(expected, actual, delta=delta)


def assert_lists_close(test_case, expected, actual, tolerance=1e-9):
    test_case.assertEqual(len(expected), len(actual))
    for expected_value, actual_value in zip(expected, actual):
        assert_close(test_case, expected_value, actual_value, tolerance)
