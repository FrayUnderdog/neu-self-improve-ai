import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from schema import EnvironmentConfig


load_dotenv()


SYSTEM_PROMPT = """
You are an Environment Designer inspired by SPADE.

Your task is to generate increasingly complex warehouse
robot navigation environments using the MiniGrid library.

Environment rules:
1. The grid width and height must be between 5 and 11.
2. Boundary walls are automatically created.
3. All objects must be inside the boundary walls.
4. Objects cannot overlap with each other.
5. The agent direction must be 0, 1, 2 or 3.
6. The robot can turn, move forward, pick up a key
   and unlock a door of the matching color.
7. Use at most one yellow key and one locked yellow door.
8. If a locked door is required, the key must be
   reachable before unlocking the door.
9. The goal must be reachable within 100 actions.
10. Set max_steps to 100.
11. Set mission to:
    Reach the destination in the warehouse.

Difficulty guidelines:
- Increase the shortest valid solution length.
- Introduce meaningful obstacles and detours.
- Introduce mandatory key-door dependencies when required.
- Do not create an impossible environment.
- Do not merely increase grid size.

Generate a new environment specification and a useful hint.
The hint must be separate from the mission.
"""


class EnvironmentDesigner:

    def __init__(self):
        self.client = OpenAI(
            timeout=60.0,
            max_retries=1
        )

        self.model = os.getenv(
            "OPENAI_MODEL", "gpt-5-mini"
        )

    def generate(
        self,
        level,
        memory,
        min_steps,
        require_door,
        feedback=""
    ):

        # Include recent environments and evaluation results.
        context = {
            "target_level": level,
            "minimum_solution_steps": min_steps,
            "require_locked_door": require_door,
            "recent_environments": memory[-2:],
            "previous_error": feedback
        }

        user_prompt = (
            "Generate a new environment using this context.\n"
            "If require_locked_door is true, reaching the goal "
            "must require unlocking the door. Otherwise, "
            "do not include any keys or doors.\n"
            + json.dumps(context, indent=2)
        )

        # Request a structured environment specification.
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            text_format=EnvironmentConfig,
            store=False
        )

        config = response.output_parsed

        if config is None:
            raise ValueError("No valid environment generated.")

        # Convert the Pydantic object to a Python dictionary.
        return config.model_dump()