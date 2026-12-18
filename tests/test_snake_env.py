import os
import sys
import unittest

import numpy as np

# The project's folder, so `env` imports when tests are run from this directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.snake_env import SnakeEnv


class SnakeEnvTest(unittest.TestCase):
    def make_env(self, start_position=(5, 5), start_direction_index=1):
        return SnakeEnv(
            size=(10, 10),
            custom=True,
            start_position=start_position,
            start_direction_index=start_direction_index,
            food_position=(1, 1),
        )

    def test_reset_and_step_return_dm_env_timesteps(self):
        env = self.make_env()

        time_step = env.reset()

        self.assertTrue(time_step.first())
        self.assertIsNone(time_step.reward)
        env.observation_spec.validate(time_step.observation)
        env.action_spec.validate(np.int32(1))

        time_step = env.step(1)

        self.assertTrue(time_step.mid())
        self.assertEqual(time_step.reward, 0.0)
        self.assertEqual(time_step.discount, 1.0)
        env.observation_spec.validate(time_step.observation)

    def test_collision_returns_termination_timestep(self):
        env = self.make_env(start_position=(1, 2), start_direction_index=0)
        env.reset()

        time_step = env.step(0)

        self.assertTrue(time_step.last())
        self.assertEqual(time_step.reward, -1.0)
        self.assertEqual(time_step.discount, 0.0)
        self.assertTrue(np.any(time_step.observation == 255))


if __name__ == '__main__':
    unittest.main()
