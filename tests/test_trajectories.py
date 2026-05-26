from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meta_landing.trajectories import paper_style_tasks, task_lookup, tasks_by_split
from meta_landing.paper_config import PAPER_PARAMS


class PlatformTaskTests(unittest.TestCase):
    def test_paper_style_task_counts(self):
        self.assertEqual(len(tasks_by_split("train")), 8)
        self.assertEqual(len(tasks_by_split("test")), 4)

    def test_all_tasks_are_finite_and_sampled(self):
        for task in paper_style_tasks():
            samples = task.sample(hz=10)
            self.assertEqual(len(samples), 201)
            for _, position, velocity in samples:
                for value in (*position, *velocity):
                    self.assertTrue(abs(value) < 100.0)

    def test_unseen_test_task_is_lookupable(self):
        task = task_lookup("test_sine_shifted")
        self.assertEqual(task.split, "test")
        self.assertEqual(task.family, "sine")

    def test_tasks_stay_inside_paper_workspace_xy(self):
        half_x = PAPER_PARAMS.workspace_size[0] / 2.0
        half_y = PAPER_PARAMS.workspace_size[1] / 2.0
        for task in paper_style_tasks():
            for _, position, _ in task.sample(hz=10):
                self.assertLessEqual(abs(position[0]), half_x)
                self.assertLessEqual(abs(position[1]), half_y)


if __name__ == "__main__":
    unittest.main()
