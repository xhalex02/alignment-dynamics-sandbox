import copy
from typing import Any, List, Optional


class TemporalBuffer:
    """관찰 스냅샷을 시간 순서로 저장하고 Undo/Redo를 제공합니다."""

    def __init__(self) -> None:
        self._history: List[Any] = []
        self._pointer: int = -1

    def push_snapshot(self, state: Any) -> None:
        """새 스냅샷을 저장하고, 이후의 버려진 Redo 분기를 제거합니다."""
        self._history = self._history[: self._pointer + 1]
        self._history.append(copy.deepcopy(state))
        self._pointer += 1

    def undo(self) -> Optional[Any]:
        """하나 이전 스냅샷으로 이동합니다."""
        if not self.can_undo:
            return None
        self._pointer -= 1
        return copy.deepcopy(self._history[self._pointer])

    def redo(self) -> Optional[Any]:
        """Undo로 되돌린 스냅샷을 다시 적용합니다."""
        if not self.can_redo:
            return None
        self._pointer += 1
        return copy.deepcopy(self._history[self._pointer])

    @property
    def can_undo(self) -> bool:
        """현재 위치보다 이전 스냅샷이 있는지 확인합니다."""
        return self._pointer > 0

    @property
    def can_redo(self) -> bool:
        """현재 위치 뒤에 Redo 가능한 스냅샷이 있는지 확인합니다."""
        return self._pointer >= 0 and self._pointer < len(self._history) - 1

    def current(self) -> Optional[Any]:
        """현재 포인터가 가리키는 스냅샷을 복사해 반환합니다."""
        if self._pointer < 0:
            return None
        return copy.deepcopy(self._history[self._pointer])

    def clear(self) -> None:
        """모든 스냅샷과 포인터를 초기화합니다."""
        self._history.clear()
        self._pointer = -1

    def __len__(self) -> int:
        return len(self._history)
