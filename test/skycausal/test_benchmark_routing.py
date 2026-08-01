import unittest

from experiment.skycausal.benchmark_routing import terminal_capped_makespan


class TerminalCappedMakespanTest(unittest.TestCase):
    def test_completed_episode_uses_observed_makespan(self):
        self.assertEqual(
            terminal_capped_makespan(
                done=True,
                summary={"completed_makespan": 231},
                steps=233,
                episode_cap=500,
            ),
            231,
        )

    def test_failed_episode_uses_cap_instead_of_early_timeline(self):
        self.assertEqual(
            terminal_capped_makespan(
                done=False,
                summary={"full_makespan": 17},
                steps=19,
                episode_cap=500,
            ),
            500,
        )


if __name__ == "__main__":
    unittest.main()
