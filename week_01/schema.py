from pydantic import BaseModel


class AgentConfig(BaseModel):
    position: list[int]
    direction: int


class KeyConfig(BaseModel):
    position: list[int]
    color: str


class DoorConfig(BaseModel):
    position: list[int]
    color: str
    locked: bool


class EnvironmentConfig(BaseModel):
    name: str
    width: int
    height: int
    max_steps: int

    agent: AgentConfig
    goal: list[int]

    walls: list[list[int]]
    keys: list[KeyConfig]
    doors: list[DoorConfig]

    mission: str
    hint: str