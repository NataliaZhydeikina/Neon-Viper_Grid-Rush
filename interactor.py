import random
import time

from env.snake_env import SnakeEnv


def interact():
    """
    Human interaction with the environment: the arrow keys steer the snake, in the game's window
    """
    # Here, not at the top: only the game needs pygame
    import pygame

    env = SnakeEnv()
    time_step = env.reset()
    r = 0
    action = random.randrange(4)
    delay_time = 0.2
    # The arrow keys' actions: the direction indexes of settings/constants.py
    keys = {pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3}

    env.render(mode='human')
    while not time_step.last():
        # Wait for the next move, taking the arrow keys pressed in the game's window
        end = time.monotonic() + delay_time
        while time.monotonic() < end:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return r
                if event.type == pygame.KEYDOWN and event.key in keys:
                    action = keys[event.key]
            time.sleep(0.01)
        time_step = env.step(action)
        env.render(mode='human')
        if time_step.reward:
            r += time_step.reward
            # Speeding up snake after eating food
            delay_time -= 1/6 * delay_time
    env.close()
    return r


if __name__ == '__main__':
    interact()
