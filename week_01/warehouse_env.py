from minigrid.minigrid_env import MiniGridEnv
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Wall, Goal, Key, Door


class WarehouseEnv(MiniGridEnv):

    def __init__(self, config, render_mode="rgb_array"):

        # Store the environment specification.
        self.config = config

        mission_space = MissionSpace(
            mission_func=lambda: self.config["mission"]
        )

        # Reuse MiniGrid's action, observation and reward logic.
        super().__init__(
            mission_space=mission_space,
            width=config["width"],
            height=config["height"],
            max_steps=config["max_steps"],
            render_mode=render_mode,
            see_through_walls=False
        )

    def _gen_grid(self, width, height):

        # Create an empty grid.
        self.grid = Grid(width, height)

        # Add boundary walls around the warehouse.
        self.grid.wall_rect(0, 0, width, height)

        # Add internal obstacles.
        for x, y in self.config["walls"]:
            self.put_obj(Wall(), x, y)

        # Place the keys.
        for key in self.config["keys"]:
            x, y = key["position"]
            self.put_obj(
                Key(key["color"]), x, y
            )

        # Place the doors with their initial lock states.
        for door in self.config["doors"]:
            x, y = door["position"]
            self.put_obj(
                Door(
                    color=door["color"],
                    is_locked=door["locked"]
                ),
                x, y
            )

        # Place the destination.
        goal_x, goal_y = self.config["goal"]
        self.put_obj(Goal(), goal_x, goal_y)

        # Set the robot's starting position and direction.
        self.agent_pos = tuple(
            self.config["agent"]["position"]
        )

        self.agent_dir = self.config["agent"]["direction"]

        # Set the task instruction.
        self.mission = self.config["mission"]