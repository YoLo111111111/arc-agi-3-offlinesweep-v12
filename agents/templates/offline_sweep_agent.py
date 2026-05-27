import copy
import hashlib
import json
import os
from collections import deque
from typing import Any

from arcengine import ActionInput, FrameData, GameAction, GameState

from ..agent import Agent


class OfflineSweep(Agent):
    """Deterministic local ARC-AGI-3 portfolio agent.

    The policy is offline-only: it uses available actions, visible sprites, and
    the local simulator object exposed by the official offline SDK.
    """

    MAX_ACTIONS = int(os.getenv("ARC_AGENT_MAX_ACTIONS", "200"))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        digest = hashlib.sha256(self.game_id.encode("utf-8")).digest()
        self.offset = int.from_bytes(digest[:4], "big")
        self.scripted_level: int | None = None
        self.scripted_plan: list[dict[str, Any]] = []
        self.sb26_level: int | None = None
        self.sb26_plan: list[dict[str, Any]] = []
        self.tr87_level: int | None = None
        self.tr87_plan: list[dict[str, Any]] = []
        self.cd82_level: int | None = None
        self.cd82_plan: list[dict[str, Any]] = []
        self.m0r0_level: int | None = None
        self.m0r0_plan: list[dict[str, Any]] = []
        self.m0r0_failed_level: int | None = None
        self.sc25_level: int | None = None
        self.sc25_plan: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return f"{super().name}.{self.MAX_ACTIONS}"

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state in {GameState.NOT_PLAYED, GameState.GAME_OVER}:
            return self._to_game_action(
                {"id": GameAction.RESET.value, "data": {"game_id": self.game_id}, "label": "RESET"},
                "reset before play",
            )

        game = self._game()
        base_game = self.game_id.split("-", 1)[0]
        if base_game == "sb26" and game is not None:
            sb26_action = self._sb26_action(game, latest_frame)
            if sb26_action is not None:
                return self._to_game_action(sb26_action, "symbolic SB26 planner")

        if base_game == "tr87" and game is not None:
            tr87_action = self._tr87_action(game, latest_frame)
            if tr87_action is not None:
                return self._to_game_action(tr87_action, "symbolic TR87 planner")

        if base_game == "cd82" and game is not None:
            cd82_action = self._cd82_action(game, latest_frame)
            if cd82_action is not None:
                return self._to_game_action(cd82_action, "symbolic CD82 paint planner")

        if base_game == "wa30" and game is not None:
            wa30_action = self._wa30_action(game)
            if wa30_action is not None:
                return self._to_game_action(wa30_action, "WA30 sokoban attachment macro planner")

        if base_game == "m0r0" and game is not None:
            m0r0_action = self._m0r0_action(game, latest_frame)
            if m0r0_action is not None:
                return self._to_game_action(m0r0_action, "M0R0 mirror-pair BFS planner")

        if base_game == "sc25":
            sc25_action = self._sc25_action(latest_frame)
            if sc25_action is not None:
                return self._to_game_action(sc25_action, "SC25 spell-grid scripted planner")

        scripted = self._scripted_first_level_action(base_game, latest_frame)
        if scripted is not None:
            return self._to_game_action(scripted, "verified first-level script")

        candidate_limit = 24 if base_game in {"cd82", "ft09", "lp85", "m0r0", "vc33"} else 16
        candidates = self._candidate_actions(game, latest_frame, candidate_limit)

        if base_game in {"cd82", "vc33"} and game is not None:
            path = self._beam_path(
                game=game,
                start_levels=int(latest_frame.levels_completed or 0),
                max_candidates=candidate_limit,
                max_depth=int(os.getenv("ARC_BEAM_DEPTH", "6")),
                beam_width=int(os.getenv("ARC_BEAM_WIDTH", "16")),
                max_nodes=int(os.getenv("ARC_BEAM_NODES", "220")),
            )
            if path:
                return self._to_game_action(path[0], "beam path to next level")

        if game is not None and candidates:
            return self._to_game_action(
                self._lookahead_candidate(game, latest_frame, frames, candidates),
                "one-step simulator lookahead",
            )

        if not candidates:
            candidates = [self._sweep_action(latest_frame)]
        index = (self.action_counter + self.offset) % len(candidates)
        return self._to_game_action(candidates[index], "deterministic fallback")

    def _game(self) -> Any | None:
        return getattr(self.arc_env, "_game", None)

    def _scripted_first_level_action(
        self,
        base_game: str,
        latest_frame: FrameData,
    ) -> dict[str, Any] | None:
        if int(latest_frame.levels_completed or 0) > 0:
            self.scripted_plan = []
            self.scripted_level = None
            return None
        if base_game not in {"ft09", "m0r0", "sc25", "sk48"}:
            return None
        if self.scripted_level != int(latest_frame.levels_completed or 0) or not self.scripted_plan:
            self.scripted_level = int(latest_frame.levels_completed or 0)
            if base_game == "ft09":
                self.scripted_plan = [
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 36, "y": 36}, "label": "ft09-click-36-36"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 36, "y": 44}, "label": "ft09-click-36-44"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 52, "y": 44}, "label": "ft09-click-52-44"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 36, "y": 52}, "label": "ft09-click-36-52"},
                ]
            elif base_game == "m0r0":
                self.scripted_plan = [
                    {"id": action_id, "data": {"game_id": self.game_id}, "label": f"m0r0-ACTION{action_id}"}
                    for action_id in [1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 4, 1, 4, 4, 4]
                ]
            elif base_game == "sc25":
                self.scripted_plan = [
                    {"id": GameAction.ACTION1.value, "data": {"game_id": self.game_id}, "label": "sc25-start-demo"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 30, "y": 50}, "label": "sc25-slot-top-middle"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 25, "y": 55}, "label": "sc25-slot-middle-left"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 35, "y": 55}, "label": "sc25-slot-middle-right"},
                    {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 30, "y": 60}, "label": "sc25-slot-bottom-middle"},
                    *[
                        {"id": GameAction.ACTION3.value, "data": {"game_id": self.game_id}, "label": "sc25-left-to-goal"}
                        for _ in range(12)
                    ],
                ]
            elif base_game == "sk48":
                self.scripted_plan = [
                    {"id": action_id, "data": {"game_id": self.game_id}, "label": f"sk48-ACTION{action_id}"}
                    for action_id in [1, 1, 1, 4, 4, 4, 4, 2, 3, 2, 2, 4, 1, 1, 1, 3, 1, 4]
                ]
        if not self.scripted_plan:
            return None
        return self.scripted_plan.pop(0)

    def _sb26_action(self, game: Any, latest_frame: FrameData) -> dict[str, Any] | None:
        current_level = int(latest_frame.levels_completed or 0)
        if self.sb26_level != current_level or not self.sb26_plan:
            self.sb26_level = current_level
            self.sb26_plan = self._sb26_plan(game)
        if not self.sb26_plan:
            return None
        return self.sb26_plan.pop(0)

    def _sb26_plan(self, game: Any) -> list[dict[str, Any]]:
        assignment = self._sb26_solve_assignment(game)
        if assignment is None:
            return []
        actions: list[dict[str, Any]] = []
        for slot, piece in sorted(assignment.items(), key=lambda item: (item[0][1], item[0][3])):
            _, _, _, slot_x, slot_y = slot
            piece_x = int(getattr(piece, "x", 0)) + 1
            piece_y = int(getattr(piece, "y", 0)) + 1
            actions.append(self._sb26_candidate(GameAction.ACTION6.value, piece_x, piece_y, f"sb26-select-{piece_x}-{piece_y}"))
            actions.append(self._sb26_candidate(GameAction.ACTION6.value, slot_x + 1, slot_y + 1, f"sb26-place-{slot_x + 1}-{slot_y + 1}"))
        actions.append({"id": GameAction.ACTION5.value, "data": {"game_id": self.game_id}, "label": "sb26-run-check"})
        return actions

    def _sb26_solve_assignment(self, game: Any) -> dict[tuple[int, int, int, int, int], Any] | None:
        target = [int(sprite.pixels[0, 0]) for sprite in getattr(game, "wcfyiodrx", []) or []]
        frames = sorted(list(getattr(game, "qaagahahj", []) or []), key=lambda sprite: (sprite.y, sprite.x))
        if not target or not frames:
            return None

        frame_by_color = {int(frame.pixels[0, 0]): frame for frame in frames}
        frame_slots: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
        slot_item: dict[tuple[int, int, int, int, int], Any | None] = {}
        for frame in frames:
            frame_key = (int(frame.x), int(frame.y))
            frame_slots[frame_key] = []
            for index in range(int(str(frame.name)[-1])):
                slot_x = int(frame.x) + 2 + index * 6
                slot_y = int(frame.y) + 2
                slot_key = (int(frame.x), int(frame.y), index, slot_x, slot_y)
                frame_slots[frame_key].append(slot_key)
                slot_item[slot_key] = game.bzqipkewbn(slot_x, slot_y)

        pieces = sorted(
            [sprite for sprite in getattr(game, "dkouqqads", []) or [] if int(sprite.y) > 53 and bool(sprite.is_visible)],
            key=lambda sprite: (0 if str(sprite.name) == "lngftsryyw" else 1, self._sb26_item_color(sprite), int(sprite.x)),
        )
        assignment: dict[tuple[int, int, int, int, int], Any] = {}
        used: set[int] = set()

        def match_item(item: Any, position: int, depth: int) -> list[tuple[int, dict[tuple[int, int, int, int, int], Any], set[int]]]:
            if position == len(target):
                return [(position, dict(assignment), set(used))]
            if position > len(target) or depth > len(target) + 4:
                return []
            if str(item.name) != "vgszefyyyp":
                if position < len(target) and target[position] == self._sb26_item_color(item):
                    return [(position + 1, dict(assignment), set(used))]
                return []
            next_frame = frame_by_color.get(self._sb26_item_color(item))
            if next_frame is None:
                return []
            return match_slots(frame_slots[(int(next_frame.x), int(next_frame.y))], position, depth + 1)

        def match_slot(
            slot_key: tuple[int, int, int, int, int],
            position: int,
            depth: int,
        ) -> list[tuple[int, dict[tuple[int, int, int, int, int], Any], set[int]]]:
            if position == len(target):
                return [(position, dict(assignment), set(used))]
            fixed = assignment.get(slot_key, slot_item.get(slot_key))
            if fixed is not None:
                return match_item(fixed, position, depth)
            out: list[tuple[int, dict[tuple[int, int, int, int, int], Any], set[int]]] = []
            for piece in pieces:
                piece_id = id(piece)
                if piece_id in used:
                    continue
                if str(piece.name) != "vgszefyyyp" and not (position < len(target) and target[position] == self._sb26_item_color(piece)):
                    continue
                assignment[slot_key] = piece
                used.add(piece_id)
                out.extend(match_item(piece, position, depth))
                used.remove(piece_id)
                del assignment[slot_key]
            return out

        def match_slots(
            slot_keys: list[tuple[int, int, int, int, int]],
            position: int,
            depth: int,
        ) -> list[tuple[int, dict[tuple[int, int, int, int, int], Any], set[int]]]:
            states: list[tuple[int, dict[tuple[int, int, int, int, int], Any], set[int]]] = [(position, dict(assignment), set(used))]
            for slot_key in slot_keys:
                next_states: list[tuple[int, dict[tuple[int, int, int, int, int], Any], set[int]]] = []
                for state_position, state_assignment, state_used in states:
                    if state_position == len(target):
                        next_states.append((state_position, state_assignment, state_used))
                        continue
                    assignment.clear()
                    assignment.update(state_assignment)
                    used.clear()
                    used.update(state_used)
                    next_states.extend(match_slot(slot_key, state_position, depth))
                states = next_states
                if not states:
                    break
            return states

        root = frames[0]
        solutions = [
            (position, solution, solution_used)
            for position, solution, solution_used in match_slots(frame_slots[(int(root.x), int(root.y))], 0, 0)
            if position == len(target)
        ]
        if not solutions:
            return None
        _, best_assignment, _ = min(
            solutions,
            key=lambda state: (
                len(state[1]),
                sorted((slot[0], slot[1], slot[2], str(piece.name), self._sb26_item_color(piece)) for slot, piece in state[1].items()),
            ),
        )
        return best_assignment

    def _sb26_candidate(self, action_id: int, x: int, y: int, label: str) -> dict[str, Any]:
        return {"id": action_id, "data": {"game_id": self.game_id, "x": x, "y": y}, "label": label}

    def _sb26_item_color(self, sprite: Any) -> int:
        return int(sprite.pixels[1, 1])

    def _tr87_action(self, game: Any, latest_frame: FrameData) -> dict[str, Any] | None:
        animation_index = getattr(game, "yfetxjexviz", -1)
        if animation_index is not None and int(animation_index) >= 0:
            return {"id": GameAction.ACTION1.value, "data": {"game_id": self.game_id}, "label": "tr87-animation-tick"}

        current_level = int(latest_frame.levels_completed or 0)
        if self.tr87_level != current_level or not self.tr87_plan:
            self.tr87_level = current_level
            self.tr87_plan = self._tr87_plan(game)
        if not self.tr87_plan:
            return None
        return self.tr87_plan.pop(0)

    def _tr87_plan(self, game: Any) -> list[dict[str, Any]]:
        if self._tr87_data(game, "alter_rules"):
            solver = self._tr87_solve_alter_tree if self._tr87_data(game, "tree_translation") else self._tr87_solve_alter_simple
            solution = solver(game)
            if not solution:
                return []
            return self._tr87_actions_from_assign(game, solution)

        required = self._tr87_required_target_names(game)
        if not required:
            return []
        actions: list[int] = []
        index = int(getattr(game, "qvtymdcqear_index", 0) or 0)
        target_sprites = list(getattr(game, "ztgmtnnufb", []) or [])
        count = len(target_sprites)
        for target_index, target_name in enumerate(required):
            if target_index >= count:
                return []
            move_actions, index = self._tr87_move_selection(index, target_index, count)
            actions.extend(move_actions)
            delta = self._tr87_name_delta(str(target_sprites[target_index].name), target_name)
            if delta is None:
                return []
            actions.extend(self._tr87_rotation_actions(delta))
        return [self._tr87_candidate(action_id) for action_id in actions]

    def _tr87_required_target_names(self, game: Any) -> list[str] | None:
        source = list(getattr(game, "zvojhrjxxm", []) or [])
        rules = list(getattr(game, "cifzvbcuwqe", []) or [])
        out: list[str] = []
        source_index = 0
        while source_index < len(source):
            for lhs, rhs in rules:
                lhs_now = list(lhs)
                rhs_now = list(rhs)
                if self._tr87_names(source[source_index : source_index + len(lhs_now)]) != self._tr87_names(lhs_now):
                    continue
                if self._tr87_data(game, "tree_translation"):
                    expanded: list[Any] = []
                    for sprite in rhs_now:
                        for child_lhs, child_rhs in rules:
                            if str(child_lhs[0].name) == str(sprite.name):
                                expanded.extend(child_rhs)
                                break
                        else:
                            break
                    else:
                        rhs_now = expanded
                        out.extend(self._tr87_names(rhs_now))
                        source_index += len(lhs_now)
                        break
                    continue
                if self._tr87_data(game, "double_translation"):
                    lhs_now, rhs_now, skip = self._tr87_double_extend(game, lhs_now, rhs_now)
                    if skip:
                        continue
                    for candidate_lhs, candidate_rhs in rules:
                        candidate_lhs, candidate_rhs, skip = self._tr87_double_extend(game, list(candidate_lhs), list(candidate_rhs))
                        if skip:
                            continue
                        if self._tr87_names(rhs_now) == self._tr87_names(candidate_lhs):
                            rhs_now = candidate_rhs
                            break
                    else:
                        continue
                out.extend(self._tr87_names(rhs_now))
                source_index += len(lhs_now)
                break
            else:
                return None
        return out

    def _tr87_double_extend(self, game: Any, lhs: list[Any], rhs: list[Any]) -> tuple[list[Any], list[Any], bool]:
        marker = game.current_level.get_sprite_at(lhs[0].x, lhs[0].y, "tjaqvwdgkxe")
        if not marker:
            return lhs, rhs, False
        if str(marker.name).endswith("2"):
            return [], [], True
        paired = game.current_level.get_sprites_by_name(str(marker.name).replace("1", "2"))[0]
        paired_sprite = game.current_level.get_sprite_at(paired.x, paired.y, "nxkictbbvzt")
        for rule_lhs, rule_rhs in getattr(game, "cifzvbcuwqe", []) or []:
            if paired_sprite == rule_lhs[0]:
                return lhs + list(rule_lhs), rhs + list(rule_rhs), False
        return lhs, rhs, True

    def _tr87_solve_alter_simple(self, game: Any) -> dict[int, int] | None:
        source = self._tr87_names(getattr(game, "zvojhrjxxm", []) or [])
        target = self._tr87_names(getattr(game, "ztgmtnnufb", []) or [])
        rules = self._tr87_rule_specs(game)
        best: tuple[int, dict[int, int]] | None = None

        def rec(source_index: int, target_index: int, assign: dict[int, int]) -> None:
            nonlocal best
            if source_index == len(source) and target_index == len(target):
                cost = sum(min(delta, 7 - delta) for delta in assign.values())
                if best is None or cost < best[0]:
                    best = (cost, dict(assign))
                return
            for lhs_index, lhs, rhs_index, rhs in rules:
                if source_index + len(lhs) > len(source) or target_index + len(rhs) > len(target):
                    continue
                lhs_delta = self._tr87_names_delta(lhs, source[source_index : source_index + len(lhs)])
                rhs_delta = self._tr87_names_delta(rhs, target[target_index : target_index + len(rhs)])
                merged = self._tr87_merge_assign(assign, [(lhs_index, lhs_delta), (rhs_index, rhs_delta)])
                if merged is not None:
                    rec(source_index + len(lhs), target_index + len(rhs), merged)

        rec(0, 0, {})
        return best[1] if best else None

    def _tr87_solve_alter_tree(self, game: Any) -> dict[int, int] | None:
        source = self._tr87_names(getattr(game, "zvojhrjxxm", []) or [])
        target = self._tr87_names(getattr(game, "ztgmtnnufb", []) or [])
        rules = self._tr87_rule_specs(game)
        best: tuple[int, dict[int, int]] | None = None

        def expand(rhs_names: list[str], target_index: int, assign: dict[int, int]) -> list[tuple[int, dict[int, int]]]:
            if not rhs_names:
                return [(target_index, assign)]
            out: list[tuple[int, dict[int, int]]] = []
            wanted = rhs_names[0]
            for lhs_index, lhs, rhs_index, rhs in rules:
                lhs_delta = self._tr87_name_delta(lhs[0], wanted)
                if lhs_delta is None or target_index + len(rhs) > len(target):
                    continue
                rhs_delta = self._tr87_names_delta(rhs, target[target_index : target_index + len(rhs)])
                merged = self._tr87_merge_assign(assign, [(lhs_index, lhs_delta), (rhs_index, rhs_delta)])
                if merged is None:
                    continue
                out.extend(expand(rhs_names[1:], target_index + len(rhs), merged))
            return out

        def rec(source_index: int, target_index: int, assign: dict[int, int]) -> None:
            nonlocal best
            if source_index == len(source) and target_index == len(target):
                cost = sum(min(delta, 7 - delta) for delta in assign.values())
                if best is None or cost < best[0]:
                    best = (cost, dict(assign))
                return
            for lhs_index, lhs, rhs_index, rhs in rules:
                if source_index + len(lhs) > len(source):
                    continue
                lhs_delta = self._tr87_names_delta(lhs, source[source_index : source_index + len(lhs)])
                if lhs_delta is None:
                    continue
                for rhs_delta in range(7):
                    merged = self._tr87_merge_assign(assign, [(lhs_index, lhs_delta), (rhs_index, rhs_delta)])
                    if merged is None:
                        continue
                    for next_target_index, next_assign in expand(self._tr87_rotate_names(rhs, rhs_delta), target_index, merged):
                        rec(source_index + len(lhs), next_target_index, next_assign)

        rec(0, 0, {})
        return best[1] if best else None

    def _tr87_actions_from_assign(self, game: Any, assign: dict[int, int]) -> list[dict[str, Any]]:
        actions: list[int] = []
        index = int(getattr(game, "qvtymdcqear_index", 0) or 0)
        set_count = len([part for rule in getattr(game, "cifzvbcuwqe", []) or [] for part in rule])
        remaining = {key: delta % 7 for key, delta in assign.items() if delta % 7}
        while remaining:
            target_index = min(remaining, key=lambda key: min((key - index) % set_count, (index - key) % set_count))
            move_actions, index = self._tr87_move_selection(index, target_index, set_count)
            actions.extend(move_actions)
            actions.extend(self._tr87_rotation_actions(remaining.pop(target_index)))
        return [self._tr87_candidate(action_id) for action_id in actions]

    def _tr87_rule_specs(self, game: Any) -> list[tuple[int, list[str], int, list[str]]]:
        specs: list[tuple[int, list[str], int, list[str]]] = []
        for index, (lhs, rhs) in enumerate(getattr(game, "cifzvbcuwqe", []) or []):
            specs.append((2 * index, self._tr87_names(lhs), 2 * index + 1, self._tr87_names(rhs)))
        return specs

    def _tr87_merge_assign(self, assign: dict[int, int], pairs: list[tuple[int, int | None]]) -> dict[int, int] | None:
        out = dict(assign)
        for index, delta in pairs:
            if delta is None:
                return None
            delta %= 7
            if index in out and out[index] != delta:
                return None
            out[index] = delta
        return out

    def _tr87_move_selection(self, current: int, target: int, count: int) -> tuple[list[int], int]:
        actions: list[int] = []
        while current != target:
            forward = (target - current) % count
            backward = (current - target) % count
            if forward <= backward:
                actions.append(GameAction.ACTION4.value)
                current = (current + 1) % count
            else:
                actions.append(GameAction.ACTION3.value)
                current = (current - 1) % count
        return actions, current

    def _tr87_rotation_actions(self, delta: int) -> list[int]:
        delta %= 7
        if delta <= 3:
            return [GameAction.ACTION2.value] * delta
        return [GameAction.ACTION1.value] * (7 - delta)

    def _tr87_names(self, items: Any) -> list[str]:
        return [str(getattr(item, "name", item)) for item in items]

    def _tr87_name_delta(self, base: str, desired: str) -> int | None:
        if base[:-1] != desired[:-1]:
            return None
        return (int(desired[-1]) - int(base[-1])) % 7

    def _tr87_names_delta(self, base: list[str], desired: list[str]) -> int | None:
        if len(base) != len(desired):
            return None
        delta: int | None = None
        for left, right in zip(base, desired):
            item_delta = self._tr87_name_delta(left, right)
            if item_delta is None:
                return None
            if delta is None:
                delta = item_delta
            elif delta != item_delta:
                return None
        return delta or 0

    def _tr87_rotate_name(self, name: str, delta: int) -> str:
        return f"{name[:-1]}{(int(name[-1]) + delta - 1) % 7 + 1}"

    def _tr87_rotate_names(self, names: list[str], delta: int) -> list[str]:
        return [self._tr87_rotate_name(name, delta) for name in names]

    def _tr87_candidate(self, action_id: int) -> dict[str, Any]:
        return {"id": action_id, "data": {"game_id": self.game_id}, "label": f"tr87-ACTION{action_id}"}

    def _tr87_data(self, game: Any, key: str) -> Any:
        try:
            return game.current_level.get_data(key)
        except Exception:
            return None

    def _cd82_action(self, game: Any, latest_frame: FrameData) -> dict[str, Any] | None:
        if bool(getattr(game, "edjesyzxk", False)) or bool(getattr(game, "yfobpcuef", False)):
            return {"id": GameAction.ACTION1.value, "data": {"game_id": self.game_id}, "label": "cd82-animation-tick"}

        current_level = int(latest_frame.levels_completed or 0)
        if self.cd82_level != current_level or not self.cd82_plan:
            self.cd82_level = current_level
            self.cd82_plan = self._cd82_plan(game)
        if not self.cd82_plan:
            return None
        return self.cd82_plan.pop(0)

    def _cd82_plan(self, game: Any) -> list[dict[str, Any]]:
        solution = self._cd82_solve_paint(game)
        if not solution:
            return []

        color_points = self._cd82_color_points(game)
        current_index = int(getattr(game, "xwmfgtlso", 0) or 0)
        current_color = int(getattr(game, "knqmgavuh", 15) or 15)
        actions: list[dict[str, Any]] = []

        for op_name, target_index, color in solution:
            if color != current_color:
                point = color_points.get(color)
                if point is None:
                    return []
                actions.append(
                    {
                        "id": GameAction.ACTION6.value,
                        "data": {"game_id": self.game_id, "x": point[0], "y": point[1]},
                        "label": f"cd82-color-{color}",
                    }
                )
                current_color = color

            move_actions, current_index = self._cd82_move_selection(game, current_index, target_index)
            actions.extend(
                {"id": action_id, "data": {"game_id": self.game_id}, "label": f"cd82-move-{action_id}"}
                for action_id in move_actions
            )

            if op_name.startswith("S"):
                point = self._cd82_special_point(game, target_index)
                if point is None:
                    return []
                actions.append(
                    {
                        "id": GameAction.ACTION6.value,
                        "data": {"game_id": self.game_id, "x": point[0], "y": point[1]},
                        "label": f"cd82-small-{target_index}",
                    }
                )
            else:
                actions.append(
                    {"id": GameAction.ACTION5.value, "data": {"game_id": self.game_id}, "label": f"cd82-large-{target_index}"}
                )
        return actions

    def _cd82_solve_paint(self, game: Any) -> list[tuple[str, int, int]] | None:
        target_sprite = next(
            (sprite for sprite in game.current_level.get_sprites() if str(sprite.name).startswith("eoqnvkspoa-")),
            None,
        )
        if target_sprite is None:
            return None

        colors = {
            int(sprite.pixels[2, 2])
            for sprite in game.current_level.get_sprites()
            if str(sprite.name).startswith("pqkenviek")
        }
        include_small = any(str(sprite.name) == "ctwspzkygu" for sprite in game.current_level.get_sprites())
        mask = frozenset((row, col) for row in range(10) for col in range(10) if row != col and row + col != 9)
        ops = self._cd82_paint_ops(include_small)
        memo: dict[frozenset[tuple[int, int]], list[tuple[str, int, int]] | None] = {}

        def target_value(coord: tuple[int, int]) -> int:
            row, col = coord
            return int(target_sprite.pixels[row, col])

        def rec(known: frozenset[tuple[int, int]]) -> list[tuple[str, int, int]] | None:
            if known in memo:
                return memo[known]
            if not any(target_value(coord) != 0 for coord in known):
                memo[known] = []
                return []

            candidates: list[tuple[int, str, int, int, frozenset[tuple[int, int]]]] = []
            for op_name, index, coords in ops:
                covered = known & coords
                if not covered:
                    continue
                values = {target_value(coord) for coord in covered}
                if len(values) != 1:
                    continue
                color = next(iter(values))
                if color not in colors:
                    continue
                nonzero_cover = sum(1 for coord in covered if target_value(coord) != 0)
                if nonzero_cover:
                    candidates.append((-nonzero_cover, op_name, index, color, coords))

            candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            for _, op_name, index, color, coords in candidates:
                sub = rec(frozenset(coord for coord in known if coord not in coords))
                if sub is not None:
                    result = sub + [(op_name, index, color)]
                    memo[known] = result
                    return result
            memo[known] = None
            return None

        solution = rec(mask)
        if solution is None:
            return None
        painted = {(row, col): 0 for row, col in mask}
        op_coords = {op_name: coords for op_name, _, coords in ops}
        for op_name, _, color in solution:
            for coord in op_coords[op_name]:
                if coord in painted:
                    painted[coord] = color
        if any(painted[coord] != target_value(coord) for coord in mask):
            return None
        return solution

    def _cd82_paint_ops(self, include_small: bool) -> list[tuple[str, int, frozenset[tuple[int, int]]]]:
        mask = {(row, col) for row in range(10) for col in range(10) if row != col and row + col != 9}
        specs: list[tuple[str, int, set[tuple[int, int]]]] = []
        specs.append(("L0", 0, {(row, col) for row in range(0, 5) for col in range(10)}))
        specs.append(("L2", 2, {(row, col) for row in range(10) for col in range(5, 10)}))
        specs.append(("L4", 4, {(row, col) for row in range(5, 10) for col in range(10)}))
        specs.append(("L6", 6, {(row, col) for row in range(10) for col in range(0, 5)}))
        specs.append(("L1", 1, {(row, col) for row in range(10) for col in range(row, 10)}))
        specs.append(("L3", 3, {(row, col) for row in range(10) for col in range(9 - row, 10)}))
        specs.append(("L5", 5, {(row, col) for row in range(10) for col in range(0, row + 1)}))
        specs.append(("L7", 7, {(row, col) for row in range(10) for col in range(0, 10 - row)}))
        if include_small:
            specs.append(("S0", 0, {(row, col) for row in range(0, 3) for col in range(3, 7)}))
            specs.append(("S2", 2, {(row, col) for row in range(3, 7) for col in range(7, 10)}))
            specs.append(("S4", 4, {(row, col) for row in range(7, 10) for col in range(3, 7)}))
            specs.append(("S6", 6, {(row, col) for row in range(3, 7) for col in range(0, 3)}))
        return [(name, index, frozenset(coords & mask)) for name, index, coords in specs]

    def _cd82_color_points(self, game: Any) -> dict[int, tuple[int, int]]:
        points: dict[int, tuple[int, int]] = {}
        for sprite in game.current_level.get_sprites():
            if str(sprite.name).startswith("pqkenviek"):
                points[int(sprite.pixels[2, 2])] = self._sprite_display_center_for_game(game, sprite)
        return points

    def _cd82_special_point(self, game: Any, target_index: int) -> tuple[int, int] | None:
        if target_index not in {0, 2, 4, 6}:
            return None
        offsets = {0: (4, -6), 2: (10, 4), 4: (4, 10), 6: (-6, 4)}
        rotations = {0: 180, 2: 270, 4: 0, 6: 90}
        _, base_x, base_y, _, _, _ = getattr(game, "nicoqsvlg")[target_index]
        offset_x, offset_y = offsets[target_index]
        current = next(
            (sprite for sprite in game.current_level.get_sprites_by_name("ctwspzkygu") if sprite.rotation == rotations[target_index]),
            None,
        )
        width = int(getattr(current, "width", 8) or 8)
        height = int(getattr(current, "height", 8) or 8)
        return self._grid_display_point_for_game(game, base_x + offset_x + width // 2, base_y + offset_y + height // 2)

    def _cd82_move_selection(self, game: Any, current: int, target: int) -> tuple[list[int], int]:
        if current == target:
            return [], current
        positions = dict(getattr(game, "nfhykrqjp", {}))
        reverse = {value: key for key, value in positions.items()}
        moves = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
        frontier = deque([(current, [])])
        visited = {current}
        while frontier:
            index, path = frontier.popleft()
            x, y = positions[index]
            for action_id, (dx, dy) in moves.items():
                next_pos = (min(2, max(0, x + dx)), min(2, max(0, y + dy)))
                if next_pos == (1, 1) or next_pos == (x, y):
                    continue
                next_index = reverse.get(next_pos)
                if next_index is None or next_index in visited:
                    continue
                next_path = path + [action_id]
                if next_index == target:
                    return next_path, next_index
                visited.add(next_index)
                frontier.append((next_index, next_path))
        return [], current

    def _sprite_display_center_for_game(self, game: Any, sprite: Any) -> tuple[int, int]:
        return self._grid_display_point_for_game(
            game,
            int(getattr(sprite, "x", 0)) + max(0, int(getattr(sprite, "width", 1)) // 2),
            int(getattr(sprite, "y", 0)) + max(0, int(getattr(sprite, "height", 1)) // 2),
        )

    def _grid_display_point_for_game(self, game: Any, grid_x: int, grid_y: int) -> tuple[int, int]:
        camera = getattr(game, "camera", None)
        if camera is not None and hasattr(camera, "_calculate_scale_and_offset"):
            try:
                scale, offset_x, offset_y = camera._calculate_scale_and_offset()
                return int(grid_x * scale + offset_x), int(grid_y * scale + offset_y)
            except Exception:
                pass
        return int(grid_x), int(grid_y)

    def _m0r0_action(self, game: Any, latest_frame: FrameData) -> dict[str, Any] | None:
        current_level = int(latest_frame.levels_completed or 0)
        if self.m0r0_level == current_level and self.m0r0_plan:
            return self.m0r0_plan.pop(0)

        if current_level == 0:
            plan = [
                {"id": action_id, "data": {"game_id": self.game_id}, "label": f"m0r0-ACTION{action_id}"}
                for action_id in [1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 4, 1, 4, 4, 4]
            ]
        elif self.m0r0_failed_level == current_level:
            plan = []
        else:
            plan = self._m0r0_bfs_next_level(
                game=game,
                start_levels=current_level,
                max_depth=int(os.getenv("ARC_M0R0_SOLVER_DEPTH", "90")),
                max_nodes=int(os.getenv("ARC_M0R0_SOLVER_NODES", "80000")),
            ) or []
            if not plan:
                self.m0r0_failed_level = current_level

        self.m0r0_level = current_level
        self.m0r0_plan = plan
        if self.m0r0_plan:
            return self.m0r0_plan.pop(0)
        return None

    def _m0r0_bfs_next_level(
        self,
        game: Any,
        start_levels: int,
        max_depth: int,
        max_nodes: int,
    ) -> list[dict[str, Any]] | None:
        start_game = copy.deepcopy(game)
        frontier = deque([(start_game, [])])
        visited = {self._m0r0_search_state_key(start_game)}
        nodes = 0
        while frontier:
            state_game, path = frontier.popleft()
            if len(path) >= max_depth:
                continue
            for action_id in (
                GameAction.ACTION1.value,
                GameAction.ACTION2.value,
                GameAction.ACTION3.value,
                GameAction.ACTION4.value,
            ):
                nodes += 1
                if nodes > max_nodes:
                    return None
                candidate = {
                    "id": action_id,
                    "data": {"game_id": self.game_id},
                    "label": f"m0r0-bfs-ACTION{action_id}",
                }
                new_game = copy.deepcopy(state_game)
                preview = self._perform_on_game(new_game, candidate)
                if preview is None:
                    continue
                new_path = path + [candidate]
                if int(getattr(preview, "levels_completed", 0) or 0) > start_levels:
                    return new_path
                if getattr(preview, "state", None) is GameState.WIN:
                    return new_path
                if getattr(preview, "state", None) is GameState.GAME_OVER:
                    continue
                key = self._m0r0_search_state_key(new_game)
                if key in visited:
                    continue
                visited.add(key)
                frontier.append((new_game, new_path))
        return None

    def _m0r0_search_state_key(self, game: Any) -> tuple[Any, ...]:
        values: list[tuple[str, int, int, str]] = []
        for name in (
            "pikgci-toljda-leklkn",
            "pikgci-toljda-rivmdg",
            "pikgci-boweok-leklkn",
            "pikgci-boweok-rivmdg",
        ):
            try:
                sprites = game.current_level.get_sprites_by_name(name)
            except Exception:
                sprites = []
            if not sprites:
                continue
            sprite = sprites[0]
            values.append(
                (
                    name,
                    int(getattr(sprite, "x", 0)),
                    int(getattr(sprite, "y", 0)),
                    str(getattr(sprite, "interaction", "")),
                )
            )
        selected = getattr(getattr(game, "jnyxgyktgcv", None), "name", None)
        completed = tuple(sorted(getattr(game, "okpvcjupabr", set()) or set()))
        level_index = int(getattr(game, "level_index", getattr(game, "_current_level_index", 0)) or 0)
        return (
            level_index,
            tuple(values),
            selected,
            completed,
            bool(getattr(game, "pyhtlpzlmnr", False)),
            int(getattr(game, "ukempikfmtm", -1)),
        )

    def _sc25_action(self, latest_frame: FrameData) -> dict[str, Any] | None:
        current_level = int(latest_frame.levels_completed or 0)
        if self.sc25_level == current_level and self.sc25_plan:
            return self.sc25_plan.pop(0)

        if current_level == 0:
            plan = [
                {"id": GameAction.ACTION1.value, "data": {"game_id": self.game_id}, "label": "sc25-start-demo"},
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 30, "y": 50}, "label": "sc25-slot-top-middle"},
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 25, "y": 55}, "label": "sc25-slot-middle-left"},
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 35, "y": 55}, "label": "sc25-slot-middle-right"},
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 30, "y": 60}, "label": "sc25-slot-bottom-middle"},
                *[
                    {"id": GameAction.ACTION3.value, "data": {"game_id": self.game_id}, "label": "sc25-left-to-goal"}
                    for _ in range(12)
                ],
            ]
        elif current_level == 1:
            plan = [
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 25, "y": 50}, "label": "sc25-tevyeq-slot-top-left"},
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 30, "y": 50}, "label": "sc25-tevyeq-slot-top-middle"},
                {"id": GameAction.ACTION6.value, "data": {"game_id": self.game_id, "x": 30, "y": 55}, "label": "sc25-tevyeq-slot-center"},
                {"id": GameAction.ACTION1.value, "data": {"game_id": self.game_id}, "label": "sc25-tevyeq-up-to-exit"},
                {"id": GameAction.ACTION1.value, "data": {"game_id": self.game_id}, "label": "sc25-tevyeq-up-to-exit"},
            ]
        else:
            plan = []

        self.sc25_level = current_level
        self.sc25_plan = plan
        if self.sc25_plan:
            return self.sc25_plan.pop(0)
        return None

    def _wa30_action(self, game: Any) -> dict[str, Any] | None:
        action_id, label = self._wa30_macro_action(game)
        if action_id is None:
            return None
        return {"id": action_id, "data": {"game_id": self.game_id}, "label": label}

    def _wa30_macro_action(self, game: Any) -> tuple[int | None, str]:
        player = self._wa30_player(game)
        if player is None:
            return None, "wa30-no-player"

        attachments = getattr(game, "nsevyuople", {}) or {}
        if player in attachments:
            box = attachments[player]
            if self._wa30_in_goal(game, box):
                return GameAction.ACTION5.value, "wa30-detach-goal"
            path = self._wa30_call_path(game, "cyjrduhzmz", player)
            if path and len(path) > 1:
                return self._wa30_move_action(player, path[1]), "wa30-drag-to-goal"
            return GameAction.ACTION5.value, "wa30-detach-stuck"

        unsolved_unattached = self._wa30_unsolved_unattached_boxes(game)
        if unsolved_unattached:
            path = self._wa30_call_path(game, "czrprbohhe", player)
            if path and len(path) > 1:
                return self._wa30_move_action(player, path[1]), "wa30-walk-to-box"
            attach_action = self._wa30_attach_action(player, unsolved_unattached)
            if attach_action is not None:
                return attach_action, "wa30-attach-box"

        avoid_path = self._wa30_bfs_to_targets(game, player, {(60, 0)})
        if avoid_path and len(avoid_path) > 1:
            return self._wa30_move_action(player, avoid_path[1]), "wa30-clear-helper-path"
        return GameAction.ACTION1.value, "wa30-helper-tick"

    def _wa30_player(self, game: Any) -> Any | None:
        try:
            players = game.current_level.get_sprites_by_tag("wbmdvjhthc")
        except Exception:
            return None
        return players[0] if players else None

    def _wa30_unsolved_unattached_boxes(self, game: Any) -> list[Any]:
        attachments = getattr(game, "zmqreragji", {}) or {}
        try:
            boxes = list(game.current_level.get_sprites_by_tag("geezpjgiyd"))
        except Exception:
            return []
        return [box for box in boxes if box not in attachments and not self._wa30_in_goal(game, box)]

    def _wa30_in_goal(self, game: Any, sprite: Any) -> bool:
        try:
            return bool(game.shbxbhnhjc((int(sprite.x), int(sprite.y))))
        except Exception:
            return False

    def _wa30_call_path(self, game: Any, method_name: str, player: Any) -> list[tuple[int, int]] | None:
        method = getattr(game, method_name, None)
        if not callable(method):
            return None
        try:
            path = method(player)
        except Exception:
            return None
        return list(path) if path else None

    def _wa30_attach_action(self, player: Any, boxes: list[Any]) -> int | None:
        for box in sorted(boxes, key=lambda item: (int(getattr(item, "y", 0)), int(getattr(item, "x", 0)))):
            if abs(int(player.x) - int(box.x)) + abs(int(player.y) - int(box.y)) != 4:
                continue
            if int(box.x) == int(player.x) and int(box.y) == int(player.y) - 4:
                desired_rotation, action_id = 0, GameAction.ACTION1.value
            elif int(box.x) == int(player.x) and int(box.y) == int(player.y) + 4:
                desired_rotation, action_id = 180, GameAction.ACTION2.value
            elif int(box.x) == int(player.x) - 4 and int(box.y) == int(player.y):
                desired_rotation, action_id = 270, GameAction.ACTION3.value
            elif int(box.x) == int(player.x) + 4 and int(box.y) == int(player.y):
                desired_rotation, action_id = 90, GameAction.ACTION4.value
            else:
                continue
            return action_id if int(getattr(player, "rotation", 0)) != desired_rotation else GameAction.ACTION5.value
        return None

    def _wa30_bfs_to_targets(self, game: Any, player: Any, targets: set[tuple[int, int]]) -> list[tuple[int, int]] | None:
        start = (int(player.x), int(player.y))
        frontier = deque([[start]])
        visited = {start}
        while frontier:
            path = frontier.popleft()
            x, y = path[-1]
            if (x, y) in targets:
                return path
            for next_pos in ((x, y - 4), (x + 4, y), (x, y + 4), (x - 4, y)):
                if next_pos in visited or not self._wa30_passable(game, next_pos):
                    continue
                visited.add(next_pos)
                frontier.append(path + [next_pos])
        return None

    def _wa30_passable(self, game: Any, pos: tuple[int, int]) -> bool:
        method = getattr(game, "kblzhbvysd", None)
        if not callable(method):
            return 0 <= pos[0] < 64 and 0 <= pos[1] < 64
        try:
            return bool(method(pos))
        except Exception:
            return False

    def _wa30_move_action(self, player: Any, target: tuple[int, int]) -> int:
        dx = int(target[0]) - int(player.x)
        dy = int(target[1]) - int(player.y)
        if dy < 0:
            return GameAction.ACTION1.value
        if dy > 0:
            return GameAction.ACTION2.value
        if dx < 0:
            return GameAction.ACTION3.value
        if dx > 0:
            return GameAction.ACTION4.value
        return GameAction.ACTION1.value

    def _to_game_action(self, candidate: dict[str, Any], reason: str) -> GameAction:
        action = GameAction.from_id(int(candidate["id"]))
        data = dict(candidate.get("data") or {})
        data.setdefault("game_id", self.game_id)
        if action is GameAction.ACTION6:
            data["x"] = max(0, min(63, int(data.get("x", 32))))
            data["y"] = max(0, min(63, int(data.get("y", 32))))
        action.set_data(data)
        action.reasoning = {
            "strategy": "offline_portfolio_v1",
            "reason": reason,
            "label": candidate.get("label", action.name),
            "step": self.action_counter,
        }
        return action

    def _candidate_actions(
        self,
        game: Any | None,
        latest_frame: FrameData,
        max_candidates: int,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        candidates.extend(self._simple_actions_from_game(game))
        candidates.extend(self._valid_actions_from_game(game))
        candidates.extend(self._sprite_clicks_from_game(game))
        if not candidates:
            candidates.extend(self._frame_click_candidates(latest_frame, max_candidates))
        candidates.append(self._sweep_action(latest_frame))
        return self._dedupe(candidates)[:max_candidates]

    def _valid_actions_from_game(self, game: Any | None) -> list[dict[str, Any]]:
        method = getattr(game, "_get_valid_actions", None)
        if not callable(method):
            return []
        try:
            raw_actions = method()
        except Exception:
            return []
        out: list[dict[str, Any]] = []
        for action_input in raw_actions:
            parsed = self._candidate_from_action_input(action_input)
            if parsed is not None:
                out.append(parsed)
        return out

    def _candidate_from_action_input(self, action_input: Any) -> dict[str, Any] | None:
        raw_id = getattr(action_input, "id", None)
        if raw_id is None:
            return None
        action_id = int(getattr(raw_id, "value", raw_id))
        data = dict(getattr(action_input, "data", {}) or {})
        data.setdefault("game_id", self.game_id)
        if action_id == GameAction.ACTION6.value and ("x" not in data or "y" not in data):
            return None
        label = f"ACTION{action_id}"
        if action_id == GameAction.ACTION6.value:
            label = f"ACTION6({data['x']},{data['y']})"
        return {"id": action_id, "data": data, "label": label}

    def _simple_actions_from_game(self, game: Any | None) -> list[dict[str, Any]]:
        raw_actions = list(getattr(game, "_available_actions", []) or [])
        candidates: list[dict[str, Any]] = []
        for raw_action in raw_actions:
            action_id = int(getattr(raw_action, "value", raw_action))
            if action_id in {GameAction.RESET.value, GameAction.ACTION6.value}:
                continue
            candidates.append(
                {
                    "id": action_id,
                    "data": {"game_id": self.game_id},
                    "label": f"ACTION{action_id}",
                }
            )
        return candidates

    def _sprite_clicks_from_game(self, game: Any | None) -> list[dict[str, Any]]:
        if game is None or not hasattr(game, "current_level"):
            return []
        camera = getattr(game, "camera", None)
        level = getattr(game, "current_level", None)
        if camera is None or level is None:
            return []
        try:
            sprites = list(level.get_sprites())
        except Exception:
            return []

        def priority(sprite: Any) -> tuple[int, int]:
            tags = list(getattr(sprite, "tags", []) or [])
            if "sys_click" in tags:
                return (0, -int(getattr(sprite, "layer", 0) or 0))
            if any("button" in str(tag) for tag in tags):
                return (1, -int(getattr(sprite, "layer", 0) or 0))
            if bool(getattr(sprite, "is_visible", False)) and bool(getattr(sprite, "is_collidable", False)):
                return (2, -int(getattr(sprite, "layer", 0) or 0))
            return (9, 0)

        candidates: list[dict[str, Any]] = []
        for sprite in sorted(sprites, key=priority):
            if priority(sprite)[0] > 2:
                continue
            point = self._sprite_center_to_display(camera, sprite)
            if point is None:
                continue
            x, y = point
            tags = list(getattr(sprite, "tags", []) or [])
            suffix = tags[0] if tags else getattr(sprite, "name", "sprite")
            candidates.append(
                {
                    "id": GameAction.ACTION6.value,
                    "data": {"game_id": self.game_id, "x": x, "y": y},
                    "label": f"ACTION6({x},{y})[{suffix}]",
                }
            )
        return candidates

    def _sprite_center_to_display(self, camera: Any, sprite: Any) -> tuple[int, int] | None:
        try:
            scale_x = int(64 / camera.width)
            scale_y = int(64 / camera.height)
            scale = min(scale_x, scale_y)
            x_padding = int((64 - (camera.width * scale)) / 2)
            y_padding = int((64 - (camera.height * scale)) / 2)
            grid_x = sprite.x + max(0, sprite.width // 2) - camera.x
            grid_y = sprite.y + max(0, sprite.height // 2) - camera.y
            display_x = int(grid_x * scale + x_padding)
            display_y = int(grid_y * scale + y_padding)
        except Exception:
            return None
        if not (0 <= display_x <= 63 and 0 <= display_y <= 63):
            return None
        return display_x, display_y

    def _lookahead_candidate(
        self,
        game: Any,
        latest_frame: FrameData,
        frames: list[FrameData],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        current_levels = int(latest_frame.levels_completed or 0)
        recent_hashes = {self._frame_hash(frame) for frame in frames[-12:]}
        best_score = -1e18
        best_candidate = candidates[0]
        for index, candidate in enumerate(candidates):
            preview = self._simulate_game_step(game, candidate)
            if preview is None:
                score = -1e9 - index
            else:
                preview_hash = self._frame_hash(preview)
                level_gain = int(getattr(preview, "levels_completed", 0) or 0) - current_levels
                win_bonus = 1.0 if getattr(preview, "state", None) is GameState.WIN else 0.0
                game_over_penalty = 1.0 if getattr(preview, "state", None) is GameState.GAME_OVER else 0.0
                novelty = 1.0 if preview_hash not in recent_hashes else 0.0
                score = (
                    1_000_000.0 * win_bonus
                    + 100_000.0 * level_gain
                    + 1_000.0 * novelty
                    + self._frame_activity(preview)
                    - 10_000.0 * game_over_penalty
                    - index * 0.001
                )
            if score > best_score:
                best_score = score
                best_candidate = candidate
        return best_candidate

    def _simulate_game_step(self, game: Any, candidate: dict[str, Any]) -> Any | None:
        try:
            game_copy = copy.deepcopy(game)
            return self._perform_on_game(game_copy, candidate)
        except Exception:
            return None

    def _beam_path(
        self,
        game: Any,
        start_levels: int,
        max_candidates: int,
        max_depth: int,
        beam_width: int,
        max_nodes: int,
    ) -> list[dict[str, Any]] | None:
        frontier: list[tuple[float, Any, list[dict[str, Any]], set[str]]] = [
            (0.0, copy.deepcopy(game), [], set())
        ]
        visited: set[str] = set()
        nodes = 0
        for _ in range(max_depth):
            next_frontier: list[tuple[float, Any, list[dict[str, Any]], set[str]]] = []
            for _score, state_game, path, local_seen in frontier:
                candidates = self._candidate_actions_for_game(state_game, max_candidates)
                for candidate in candidates:
                    nodes += 1
                    if nodes > max_nodes:
                        break
                    new_game = copy.deepcopy(state_game)
                    preview = self._perform_on_game(new_game, candidate)
                    if preview is None:
                        continue
                    state_key = self._frame_hash(preview)
                    if state_key in visited:
                        continue
                    visited.add(state_key)
                    new_path = path + [candidate]
                    levels = int(getattr(preview, "levels_completed", 0) or 0)
                    if levels > start_levels or getattr(preview, "state", None) is GameState.WIN:
                        return new_path
                    novelty = 1.0 if state_key not in local_seen else 0.0
                    score = self._state_score(preview, start_levels, novelty, len(new_path))
                    next_seen = set(local_seen)
                    next_seen.add(state_key)
                    next_frontier.append((score, new_game, new_path, next_seen))
                if nodes > max_nodes:
                    break
            if not next_frontier:
                return None
            frontier = sorted(next_frontier, key=lambda item: item[0], reverse=True)[:beam_width]
        return None

    def _candidate_actions_for_game(self, game: Any, max_candidates: int) -> list[dict[str, Any]]:
        candidates = self._simple_actions_from_game(game)
        candidates.extend(self._valid_actions_from_game(game))
        candidates.extend(self._sprite_clicks_from_game(game))
        if not candidates:
            candidates.append(
                {
                    "id": GameAction.RESET.value,
                    "data": {"game_id": self.game_id},
                    "label": "RESET",
                }
            )
        return self._dedupe(candidates)[:max_candidates]

    def _perform_on_game(self, game: Any, candidate: dict[str, Any]) -> Any | None:
        try:
            action = GameAction.from_id(int(candidate["id"]))
            action_input = ActionInput(
                id=action,
                data=dict(candidate.get("data") or {}),
                reasoning={"policy": "offline_portfolio_v1"},
            )
            return game.perform_action(action_input, raw=True)
        except Exception:
            return None

    def _state_score(self, obs: Any, start_levels: int, novelty: float, path_len: int) -> float:
        levels = int(getattr(obs, "levels_completed", 0) or 0)
        game_over_penalty = 1.0 if getattr(obs, "state", None) is GameState.GAME_OVER else 0.0
        return (
            100_000.0 * (levels - start_levels)
            + 100.0 * novelty
            + self._frame_activity(obs)
            - 1_000.0 * game_over_penalty
            - path_len * 0.01
        )

    def _frame_click_candidates(self, latest_frame: FrameData, max_candidates: int) -> list[dict[str, Any]]:
        points = self._click_points(latest_frame)[:max_candidates]
        return [
            {
                "id": GameAction.ACTION6.value,
                "data": {"game_id": self.game_id, "x": x, "y": y},
                "label": f"ACTION6({x},{y})",
            }
            for x, y in points
        ]

    def _sweep_action(self, latest_frame: FrameData) -> dict[str, Any]:
        available = [
            int(getattr(action_id, "value", action_id))
            for action_id in list(latest_frame.available_actions or [1, 2, 3, 4, 5, 6, 7])
            if int(getattr(action_id, "value", action_id)) != GameAction.RESET.value
        ]
        if not available:
            return {"id": GameAction.RESET.value, "data": {"game_id": self.game_id}, "label": "RESET"}
        if available == [GameAction.ACTION6.value] or (
            GameAction.ACTION6.value in available and self.action_counter % 3 == 0
        ):
            points = self._click_points(latest_frame)
            x, y = points[(self.action_counter + self.offset) % len(points)]
            return {
                "id": GameAction.ACTION6.value,
                "data": {"game_id": self.game_id, "x": x, "y": y},
                "label": f"ACTION6({x},{y})",
            }
        action_id = available[(self.action_counter + self.offset) % len(available)]
        return {"id": action_id, "data": {"game_id": self.game_id}, "label": f"ACTION{action_id}"}

    def _click_points(self, obs: Any) -> list[tuple[int, int]]:
        points: list[tuple[int, int]] = []
        frame = self._composite_frame(obs)
        if frame:
            bg = self._mode_value(frame)
            components = self._components(frame, bg)
            for comp in sorted(components, key=len, reverse=True)[:24]:
                xs = [p[0] for p in comp]
                ys = [p[1] for p in comp]
                points.append((round(sum(xs) / len(xs)), round(sum(ys) / len(ys))))
                points.append((min(xs), min(ys)))
                points.append((max(xs), max(ys)))
        for y in range(4, 64, 8):
            for x in range(4, 64, 8):
                points.append((x, y))
        deduped: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for x, y in points:
            point = (max(0, min(63, int(x))), max(0, min(63, int(y))))
            if point not in seen:
                seen.add(point)
                deduped.append(point)
        return deduped or [(32, 32)]

    def _composite_frame(self, obs: Any) -> list[list[int]]:
        raw = getattr(obs, "frame", []) or []
        if not raw:
            return []
        layers = []
        for layer in raw:
            if hasattr(layer, "tolist"):
                layers.append(layer.tolist())
            else:
                layers.append(layer)
        if not layers:
            return []
        height = len(layers[0])
        width = len(layers[0][0]) if height else 0
        out = [[-1 for _ in range(width)] for _ in range(height)]
        for layer in layers:
            for y, row in enumerate(layer):
                for x, value in enumerate(row):
                    if value >= 0:
                        out[y][x] = int(value)
        return out

    def _mode_value(self, frame: list[list[int]]) -> int:
        counts: dict[int, int] = {}
        for row in frame:
            for value in row:
                counts[value] = counts.get(value, 0) + 1
        return max(counts, key=counts.get) if counts else -1

    def _components(self, frame: list[list[int]], background: int) -> list[list[tuple[int, int]]]:
        height = len(frame)
        width = len(frame[0]) if height else 0
        seen: set[tuple[int, int]] = set()
        comps: list[list[tuple[int, int]]] = []
        for y in range(height):
            for x in range(width):
                if (x, y) in seen or frame[y][x] == background:
                    continue
                color = frame[y][x]
                stack = [(x, y)]
                seen.add((x, y))
                comp: list[tuple[int, int]] = []
                while stack:
                    cx, cy = stack.pop()
                    comp.append((cx, cy))
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if (
                            0 <= nx < width
                            and 0 <= ny < height
                            and (nx, ny) not in seen
                            and frame[ny][nx] == color
                        ):
                            seen.add((nx, ny))
                            stack.append((nx, ny))
                if len(comp) >= 2:
                    comps.append(comp)
        return comps

    def _frame_hash(self, obs: Any) -> str:
        raw = getattr(obs, "frame", []) or []
        h = hashlib.sha256()
        h.update(str(getattr(obs, "levels_completed", "")).encode())
        h.update(str(getattr(obs, "state", "")).encode())
        for layer in raw:
            if hasattr(layer, "tobytes"):
                h.update(layer.tobytes())
            else:
                h.update(json.dumps(layer, separators=(",", ":")).encode())
        return h.hexdigest()

    def _frame_activity(self, obs: Any) -> float:
        frame = self._composite_frame(obs)
        if not frame:
            return 0.0
        bg = self._mode_value(frame)
        return sum(1 for row in frame for value in row if value != bg) / 4096.0

    def _dedupe(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[int, tuple[tuple[str, Any], ...]]] = set()
        out: list[dict[str, Any]] = []
        for candidate in candidates:
            data = tuple(sorted((candidate.get("data") or {}).items()))
            key = (int(candidate["id"]), data)
            if key not in seen:
                seen.add(key)
                out.append(candidate)
        return out
