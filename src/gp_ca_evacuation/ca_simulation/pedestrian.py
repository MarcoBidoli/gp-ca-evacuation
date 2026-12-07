from dataclasses import dataclass


@dataclass
class Pedestrian:
	id: int
	position: tuple[int, int]
	waiting_time: int = 0
	evacuated: bool = False
