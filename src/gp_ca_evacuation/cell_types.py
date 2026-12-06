from enum import IntEnum


class CellType(IntEnum):
    FREE = 0
    WALL = 1
    OBSTACLE = 2
    EXIT = 3
    PERSON = 4
