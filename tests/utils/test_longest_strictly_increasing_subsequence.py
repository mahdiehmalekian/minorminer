# Copyright 2026 D-Wave
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""Tests for longest_strictly_increasing_subsequence."""

import itertools
import random
import unittest

from minorminer.utils import longest_strictly_increasing_subsequence as lsis


def _brute_force_length(sequence):
    """Length of a longest strictly-increasing subsequence, by exhaustive
    search. Exponential -- for validating the fast implementation on SMALL
    inputs only."""
    n = len(sequence)
    for r in range(n, 0, -1):
        for combo in itertools.combinations(range(n), r):
            if all(
                sequence[combo[i]] < sequence[combo[i + 1]]
                for i in range(len(combo) - 1)
            ):
                return r
    return 0


class TestLongestStrictlyIncreasingSubsequence(unittest.TestCase):
    """Behavior and edge cases of the returned (subsequence, indices) pair."""

    def _assert_valid_result(self, sequence, subsequence, indices):
        """Every result must satisfy the function's contract, independent of
        WHICH longest subsequence was chosen:
          * subsequence is strictly increasing,
          * indices maps each output position to a source index that reproduces
            the value (sequence[indices[i]] == subsequence[i]),
          * those source indices are themselves strictly increasing (the pick
            preserves original left-to-right order),
          * the index map has exactly one entry per output position.
        """
        # strictly increasing values
        for a, b in zip(subsequence, subsequence[1:]):
            self.assertLess(a, b)
        # index map shape: keys are exactly 0..len-1
        self.assertEqual(set(indices), set(range(len(subsequence))))
        # index map reproduces the values
        for i, val in enumerate(subsequence):
            self.assertEqual(sequence[indices[i]], val)
        # source indices strictly increasing -> order-preserving subsequence
        src = [indices[i] for i in range(len(subsequence))]
        for a, b in zip(src, src[1:]):
            self.assertLess(a, b)

    def test_empty(self):
        sub, idx = lsis([])
        self.assertEqual(sub, [])
        self.assertEqual(idx, {})

    def test_single_element(self):
        sub, idx = lsis([42])
        self.assertEqual(sub, [42])
        self.assertEqual(idx, {0: 0})

    def test_all_equal_gives_length_one(self):
        # strictness: equal values do NOT extend the subsequence
        sub, idx = lsis([7, 7, 7, 7])
        self.assertEqual(len(sub), 1)
        self._assert_valid_result([7, 7, 7, 7], sub, idx)

    def test_strictly_increasing_input_is_whole(self):
        seq = [1, 2, 3, 4, 5]
        sub, idx = lsis(seq)
        self.assertEqual(sub, seq)
        self.assertEqual([idx[i] for i in range(len(sub))], [0, 1, 2, 3, 4])

    def test_strictly_decreasing_gives_length_one(self):
        seq = [5, 4, 3, 2, 1]
        sub, idx = lsis(seq)
        self.assertEqual(len(sub), 1)
        self._assert_valid_result(seq, sub, idx)

    def test_known_example(self):
        # classic example; several length-4 answers exist, so assert the LENGTH
        # and validity rather than a specific pick
        seq = [3, 1, 4, 1, 5, 9, 2, 6]
        sub, idx = lsis(seq)
        self.assertEqual(len(sub), 4)
        self._assert_valid_result(seq, sub, idx)

    def test_duplicates_interleaved(self):
        seq = [2, 2, 3, 1, 3, 3, 4]
        sub, idx = lsis(seq)
        self.assertEqual(len(sub), _brute_force_length(seq))
        self._assert_valid_result(seq, sub, idx)

    def test_negatives_and_floats(self):
        seq = [-3.0, -3.0, 0.5, -1.2, 0.5, 2.7]
        sub, idx = lsis(seq)
        self.assertEqual(len(sub), _brute_force_length(seq))
        self._assert_valid_result(seq, sub, idx)

    def test_tuple_elements_lexicographic(self):
        # tuples are comparable lexicographically
        seq = [(0, 5), (0, 5), (1, 1), (1, 2), (0, 9)]
        sub, idx = lsis(seq)
        self.assertEqual(len(sub), _brute_force_length(seq))
        self._assert_valid_result(seq, sub, idx)

    def test_does_not_mutate_input(self):
        seq = [3, 1, 4, 1, 5]
        before = list(seq)
        lsis(seq)
        self.assertEqual(seq, before)

    def test_deterministic_same_input_same_output(self):
        seq = [5, 1, 5, 2, 5, 3, 5, 4]
        r1 = lsis(seq)
        r2 = lsis(seq)
        self.assertEqual(r1, r2)

    def test_incomparable_elements_raise(self):
        # mixing incomparable types must surface as TypeError (documented)
        with self.assertRaises(TypeError):
            lsis([1, "a", 2])


class TestAgainstBruteForce(unittest.TestCase):
    """Randomized cross-check: the fast result must always match the exhaustive
    reference on length and satisfy the full contract, across many small inputs
    (including heavy-duplicate regimes that exercise the strictness rule)."""

    def test_random_small_inputs(self):
        rng = random.Random(20260721)
        for _ in range(3000):
            length = rng.randint(0, 9)
            # small value range -> lots of ties, stressing strictness
            seq = [rng.randint(0, 5) for _ in range(length)]
            sub, idx = lsis(seq)
            self.assertEqual(
                len(sub), _brute_force_length(seq), msg=f"length mismatch for {seq}"
            )
            for a, b in zip(sub, sub[1:]):
                self.assertLess(a, b, msg=f"not strictly increasing for {seq}")
            self.assertEqual(set(idx), set(range(len(sub))))
            src = [idx[i] for i in range(len(sub))]
            for i, s in enumerate(src):
                self.assertEqual(seq[s], sub[i], msg=f"index map wrong for {seq}")
            for a, b in zip(src, src[1:]):
                self.assertLess(a, b, msg=f"indices not increasing for {seq}")

    def test_large_input_length_matches_reference(self):
        # a larger input, checked for length + validity (brute force would be
        # too slow here, so use a simpler O(n^2) DP as the reference length)
        rng = random.Random(1)
        seq = [rng.randint(0, 50) for _ in range(500)]

        # O(n^2) strict-LIS length DP as an independent reference
        dp = [1] * len(seq)
        for i in range(len(seq)):
            for j in range(i):
                if seq[j] < seq[i] and dp[j] + 1 > dp[i]:
                    dp[i] = dp[j] + 1
        ref_len = max(dp) if seq else 0

        sub, idx = lsis(seq)
        self.assertEqual(len(sub), ref_len)
        for a, b in zip(sub, sub[1:]):
            self.assertLess(a, b)
        src = [idx[i] for i in range(len(sub))]
        for i, s in enumerate(src):
            self.assertEqual(seq[s], sub[i])
        for a, b in zip(src, src[1:]):
            self.assertLess(a, b)
