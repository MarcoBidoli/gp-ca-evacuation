from dataclasses import dataclass, field


@dataclass
class Pedestrian:
	id: int
	position: tuple[int, int]
	evacuated: bool = False
	path: list[tuple[int, int]] = field(init=False)

	def __post_init__(self) -> None:
		self.path = [self.position]

	def record_position(self) -> None:
		if not self.evacuated:
			self.path.append(self.position)
