import dm_env
import numpy as np
from dm_env import specs

from .core.world import World
from .utils.renderer import Renderer
from settings.constants import SIZE


'''
    Configurable single snake environment.
    Parameters:
        - SIZE: size of the world
        - OBSERVATION_MODE: return a raw observation (block ids) or RGB observation
        - OBS_ZOOM: zoom the observation (only for RGB mode, FIXME)
'''


class SnakeEnv:
    def __init__(self, size=SIZE, render_zoom=20, custom=False, start_position=None, start_direction_index=None,
                 food_position=None):
        # for custom init
        self.custom = custom
        self.start_position = start_position
        self.start_direction_index = start_direction_index
        self.food_position = food_position
        #  Set size of the game world
        self.SIZE = size
        # Create world
        self.world = World(self.SIZE, self.custom, self.start_position, self.start_direction_index, self.food_position)
        # Init current step for future usage
        self.current_step = 0
        # Init alive flag
        self.alive = True
        self.observation_spec = specs.BoundedArray(
            shape=self.SIZE,
            dtype=np.float64,
            minimum=0,
            maximum=255,
            name='observation',
        )
        self.action_spec = specs.DiscreteArray(
            num_values=len(self.world.DIRECTIONS),
            name='action',
        )
        #  Set renderer
        self.RENDER_ZOOM = render_zoom
        self.renderer = None

    def reset(self):
        self.world = World(
            self.SIZE,
            self.custom,
            self.start_position,
            self.start_direction_index,
            self.food_position,
        )
        self.current_step = 0
        self.alive = True
        return dm_env.restart(self.world.get_observation())

    def step(self, action):
        # Perform the action
        reward, done, _ = self.world.move_snake(action)
        observation = self.world.get_observation()
        if done:
            return dm_env.termination(reward, observation)
        return dm_env.transition(reward, observation)

    def render(self, mode='human', close=False):
        """
        Render environment depending on the mode
        @param mode: str
        @param close: bool
        @return: np.array
        """
        if not close:
            # Renderer lazy loading
            if self.renderer is None:
                self.renderer = Renderer(size=self.SIZE, zoom_factor=self.RENDER_ZOOM)
            return self.renderer.render(self.world.get_observation(), mode=mode, close=False)

    def close(self):
        """
        Close rendering
        """
        if self.renderer:
            self.renderer.close()
            self.renderer = None
