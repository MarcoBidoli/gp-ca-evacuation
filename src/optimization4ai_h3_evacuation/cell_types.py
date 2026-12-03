from enum import IntEnum


class CellType(IntEnum):
    FREE = 0
    WALL = 1
    OBSTACLE = 2
    EXIT = 3
    PERSON = 4


LEGEND = {cell_type.name: cell_type.value for cell_type in CellType}
