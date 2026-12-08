"""Frozen ZAP atom movement router.

Derived from the bundled ZAP router under the MIT License; see LICENSE in this
package.
"""

# pylint: disable=consider-using-enumerate,consider-using-generator
# pylint: disable=invalid-name,no-else-return,redefined-builtin

import math
import warnings
from copy import deepcopy
from itertools import combinations

from .placer import Placer


def _assign_parking_run(
    run: list[float | int],
    blocked_xs: set[float | int],
    parking_dist: int,
    left: float | int,
    right: float | int,
    bounds: dict[float | int, tuple[float | int, float | int]],
    direction: int,
) -> list[float | int] | None:
    """Find nearby parking positions while leaving room for every later column."""
    # Reserve the rightmost feasible position of each column first. The forward
    # pass can then choose any closer position without crowding out its neighbors.
    latest = [math.inf] * len(run)
    upper = right
    for i in reversed(range(len(run))):
        x = run[i]
        lower_bound, upper_bound = bounds.get(x, (-math.inf, math.inf))
        upper = min(upper, upper_bound)
        if upper == math.inf:
            continue
        # Largest lattice offset strictly below the bound.
        first_step = -int((x - upper) // parking_dist) - 1
        for step in range(first_step, first_step - len(blocked_xs) - 2, -1):
            candidate = x + step * parking_dist
            if candidate <= max(left, lower_bound):
                return None
            if candidate < upper and candidate not in blocked_xs:
                break
        else:
            return None
        latest[i] = candidate
        upper = candidate

    assigned = []
    for x, upper in zip(run, latest, strict=True):
        lower = max(left, bounds.get(x, (-math.inf, math.inf))[0])
        candidate = _nearest_parking_x(
            x, lower, upper, blocked_xs, parking_dist, direction
        )
        if candidate is None:
            return None
        left = candidate
        assigned.append(left)
    return assigned


def _nearest_parking_x(x, lower, upper, blocked_xs, parking_dist, direction):
    """Pick the nearest lattice point between the exclusive lower and inclusive upper bounds."""
    if x >= upper:
        return upper

    first_step = int((lower - x) // parking_dist) + 1 if x <= lower else 0
    for step in range(first_step, first_step + len(blocked_xs) + 2):
        for sign in (direction, -direction):
            candidate = x + sign * step * parking_dist
            if lower < candidate <= upper and candidate not in blocked_xs:
                return candidate
    return None


def _choose_parking_columns(
    all_aod_xs: list[float | int],
    blocked_xs: set[float | int],
    parking_dist: int,
    *,
    bounds: dict[float | int, tuple[float | int, float | int]] | None = None,
    direction: int = 1,
) -> dict[float | int, float | int] | None:
    """Return order-preserving parking shifts or None if the columns cannot fit."""
    moving = {x for x in all_aod_xs if x in blocked_xs}
    if not moving:
        return {}

    column_count = len(all_aod_xs)
    bounds = {} if bounds is None else bounds
    while True:
        mapping: dict[float | int, float | int] = {}
        expanded = False
        i = 0
        while i < column_count:
            if all_aod_xs[i] not in moving:
                i += 1
                continue
            j = i
            while j < column_count and all_aod_xs[j] in moving:
                j += 1
            left = all_aod_xs[i - 1] if i > 0 else -math.inf
            right = all_aod_xs[j] if j < column_count else math.inf
            run = all_aod_xs[i:j]
            assigned = _assign_parking_run(
                run, blocked_xs, parking_dist, left, right, bounds, direction
            )
            if assigned is None:
                if i == 0 and j == column_count:
                    return None
                if i > 0:
                    moving.add(all_aod_xs[i - 1])
                if j < column_count:
                    moving.add(all_aod_xs[j])
                expanded = True
                break
            for x, nx in zip(run, assigned, strict=True):
                if nx != x:
                    mapping[x] = nx
            i = j
        if not expanded:
            return mapping


def _path_is_clear(start, end, stationary):
    """Check a straight segment, including its destination, against stationary atoms."""
    x0, y0 = start
    x1, y1 = end
    left, right = sorted((x0, x1))
    bottom, top = sorted((y0, y1))
    dx, dy = x1 - x0, y1 - y0
    return not any(
        left <= x <= right and bottom <= y <= top and dx * (y - y0) == dy * (x - x0)
        for x, y in stationary
    )


def _stationary_positions(positions, moving):
    moving_set = set(moving)
    return {position for q, position in enumerate(positions) if q not in moving_set}


class Router:
    """Per-stage placement (via ``Placer``) and AOD move planning; emits the instruction list."""

    def __init__(
        self,
        slm_sites: list,
        results_code: dict,
        list_full_gates: list,
        qubit_mapping: list,
        architecture: dict,
        placement_strategy: str = "baseline",
        routing_strategy: str = "baseline",
        *,
        list_operation_ids: list[list[str]] | None = None,
    ):
        """
        Args:
            slm_sites: ``[storage_sites, entanglement_sites]`` as lists of ``(x, y)`` traps (µm).
            results_code: Shared dict with ``n_q`` and scheduled ``stages``;
                extended with ``instructions``.
            list_full_gates: Scheduled gates per stage (pairs of qubit indices).
            qubit_mapping: Optional initial trap assignment per qubit index.
            architecture: Hardware timing/fidelity JSON plus optional ``routing`` overrides.
            placement_strategy: Reserved; layered modes warn and fall back in this tree.
            routing_strategy: Idle policy forwarded to ``Placer`` (e.g. ``baseline``, ``always_move``).
            list_operation_ids: Optional operation IDs aligned by stage and gate with
                ``list_full_gates``. Legacy callers receive deterministic IDs.
        """
        self.architecture = architecture
        operation_duration = self.architecture.get("operation_duration", {})
        routing_cfg = self.architecture.get("routing", {})
        movement_cfg = routing_cfg.get("movement", {})

        self.time_atom_transfer = operation_duration.get("atom_transfer", 15)
        self.time_2q_gate = operation_duration.get("2qGate", 0.25)
        self.time_1q_gate = operation_duration.get("1qGate", 0.5)

        parking_dist = routing_cfg.get("parking_dist", 1)
        if isinstance(parking_dist, float) and parking_dist.is_integer():
            parking_dist = int(parking_dist)
        if type(parking_dist) is not int or parking_dist <= 0:
            raise ValueError("routing.parking_dist must be a positive integer")
        self.PARKING_DIST = parking_dist
        self.movement_mode = movement_cfg.get("mode", "linear")
        self.movement_acceleration = movement_cfg.get("acceleration", 0.00275)
        self.movement_avg_velocity = movement_cfg.get("avg_velocity", 0.55)

        self.slm_sites = slm_sites
        self.results_code = results_code
        self.n_q = results_code["n_q"]
        self.list_full_gates = list_full_gates
        if list_operation_ids is None:
            next_operation_index = 0
            list_operation_ids = []
            for gates in self.list_full_gates:
                list_operation_ids.append(
                    [
                        f"input.{index}"
                        for index in range(
                            next_operation_index, next_operation_index + len(gates)
                        )
                    ]
                )
                next_operation_index += len(gates)
        if len(list_operation_ids) != len(self.list_full_gates):
            raise ValueError(
                "list_operation_ids must have the same number of stages as list_full_gates"
            )
        for operation_ids, gates in zip(list_operation_ids, self.list_full_gates):
            if len(operation_ids) != len(gates):
                raise ValueError("each operation_ids stage must align with its gates")
        self.list_operation_ids = list_operation_ids
        self.qubit_mapping = qubit_mapping

        self.placement_strategy = placement_strategy
        self.routing_strategy = routing_strategy

        self.route_qubit()

    def write_init_instruction(self):
        """
        Writes initialization instructions for qubit mapping.
        """
        self.results_code["instructions"].clear()
        self.results_code["instructions"].append(
            {
                "type": "Init",
                "duration": [0 for _ in range(self.n_q)],
                "locs": [
                    {
                        "id": q,
                        "x": self.current_mapping[q][0],
                        "y": self.current_mapping[q][1],
                    }
                    for q in range(self.n_q)
                ],
            }
        )

    def write_1q_gate_instruction(self, gate_1q: list, operation_ids: list[str]):
        """
        Writes instructions for single-qubit gates.

        Args:
            gate_1q (list): List of qubits for single-qubit gates.
        """
        qs = gate_1q
        locs = [
            {"id": q, "x": self.current_mapping[q][0], "y": self.current_mapping[q][1]}
            for q in qs
        ]
        self.results_code["instructions"].append(
            {
                "type": "1qGate",
                "stage": self.index_list_gate,
                "duration": [self.time_1q_gate for _ in range(len(qs))],
                "qs": qs,
                "gates": gate_1q,
                "operation_ids": list(operation_ids),
                "locs": locs,
            }
        )

    def write_2q_gate_instruction(self, gate_2q: list, operation_ids: list[str]):
        """
        Writes instructions for two-qubit gates.

        Args:
            gate_2q (list): List of qubit pairs for two-qubit gates.
        """
        locs, qs = [], []
        for q0, q1 in gate_2q:
            qs += [q0, q1]
            locs.extend(
                [
                    {
                        "id": q,
                        "x": self.current_mapping[q][0],
                        "y": self.current_mapping[q][1],
                    }
                    for q in [q0, q1]
                ]
            )

        self.results_code["instructions"].append(
            {
                "type": "2qGate",
                "stage": self.index_list_gate,
                "duration": [self.time_2q_gate for _ in range(len(qs))],
                "qs": qs,
                "gates": gate_2q,
                "operation_ids": list(operation_ids),
                "locs": locs,
            }
        )

    def write_activate_instruction(self, qs: list):
        """
        Writes instructions for activating qubits.
        """
        self.results_code["instructions"].append(
            {
                "type": "Activate",
                "qs": qs,
                "duration": [self.time_atom_transfer for _ in range(len(qs))],
                "locs": [
                    {
                        "id": q,
                        "x": self.current_mapping[q][0],
                        "y": self.current_mapping[q][1],
                    }
                    for q in qs
                ],
            }
        )

    def write_deactivate_instruction(self, qs: list):
        """
        Writes instructions for deactivating qubits.
        """
        self.results_code["instructions"].append(
            {
                "type": "Deactivate",
                "qs": qs,
                "duration": [self.time_atom_transfer for _ in range(len(qs))],
                "locs": [
                    {
                        "id": q,
                        "x": self.current_mapping[q][0],
                        "y": self.current_mapping[q][1],
                    }
                    for q in qs
                ],
            }
        )

    def write_move_instruction(self, qs: list, type: str, end_locs: list):
        """
        Writes instructions for moving qubits.
        """
        distance_list = [math.dist(self.current_mapping[q], end_locs[q]) for q in qs]
        duration_list = [self.movement_duration(d) for d in distance_list]
        self.results_code["instructions"].append(
            {
                "type": type,
                "qs": qs,
                "distance": distance_list,
                "duration": duration_list,
                "locs": [
                    {
                        "id": q,
                        "x_begin": self.current_mapping[q][0],
                        "y_begin": self.current_mapping[q][1],
                        "x_end": end_locs[q][0],
                        "y_end": end_locs[q][1],
                        "movement": distance_list[i],
                    }
                    for i, q in enumerate(qs)
                ],
            }
        )
        for q in qs:
            self.current_mapping[q] = end_locs[q]

    def movement_duration(self, d):
        """Heuristic move duration (µs) from distance ``d`` (µm); kept in sync with ``Placer.movement_duration``."""
        if d <= 0:
            return 0.0

        return 200 * ((d / 110) ** (1 / 2))

    def process_gate(self):
        """
        Processes the gates in the current stage.
        """
        gate_1q = [
            (gate, operation_id)
            for gate, operation_id in zip(self.list_gate, self.stage_operation_ids)
            if gate[0] == gate[1]
        ]
        gate_2q = [
            (gate, operation_id)
            for gate, operation_id in zip(self.list_gate, self.stage_operation_ids)
            if gate[0] != gate[1]
        ]
        if gate_1q:
            self.write_1q_gate_instruction(
                [gate[0] for gate, _ in gate_1q],
                [operation_id for _, operation_id in gate_1q],
            )
        if gate_2q:
            two_qubit_gates = [gate for gate, _ in gate_2q]
            self.write_2q_gate_instruction(
                two_qubit_gates,
                [operation_id for _, operation_id in gate_2q],
            )
            self.write_idle(two_qubit_gates)

    def write_idle(self, gate_2q: list):
        """
        Writes idle instructions for qubits that are not involved in the current stage.

        Args:
            gate_2q (list): List of qubit pairs for two-qubit gates.
        """
        idle_qubits_for_2q_gates = sorted(
            set(range(self.n_q)) - {q for q0, q1 in gate_2q for q in (q0, q1)}
        )
        edge = min([y for _, y in self.slm_sites[1]])
        idle_qubits = []
        if idle_qubits_for_2q_gates:
            for q in idle_qubits_for_2q_gates:
                if self.current_mapping[q][1] >= edge:
                    idle_qubits.append(q)
        if idle_qubits:
            self.results_code["instructions"].append(
                {
                    "type": "Crosstalk",
                    "qs": idle_qubits,
                    "duration": [self.time_2q_gate for _ in range(len(idle_qubits))],
                    "locs": [
                        {
                            "id": q,
                            "x": self.current_mapping[q][0],
                            "y": self.current_mapping[q][1],
                        }
                        for q in idle_qubits
                    ],
                }
            )

    def process_rearrangement(self, aod_qubits: list):
        """Plan a complete rearrangement before emitting any instructions."""
        for direction in (1, -1):
            plan = self._plan_rearrangement(aod_qubits, direction)
            if plan is not None:
                break
        else:
            if len(aod_qubits) > 1:
                middle = len(aod_qubits) // 2
                self.process_rearrangement(aod_qubits[:middle])
                self.process_rearrangement(aod_qubits[middle:])
                return
            (q,) = aod_qubits
            begin = self.current_mapping.copy()
            end = begin.copy()
            end[q] = self._find_detour(q)
            plan = begin, end

        begin, end = plan
        parking_qs = sorted(
            (q for q in aod_qubits if begin[q] != self.current_mapping[q]),
            key=lambda q: (*self.current_mapping[q], q),
        )
        if parking_qs:
            self.write_activate_instruction(parking_qs)
            self.write_move_instruction(parking_qs, "Park", begin)
        remaining = sorted(set(aod_qubits) - set(parking_qs))
        if remaining:
            self.write_activate_instruction(remaining)

        self.write_move_instruction(aod_qubits, "BigMove", end)

        parking_end_qubits = sorted(
            q for q in aod_qubits if end[q] != self.final_mapping[q]
        )
        remaining = sorted(set(aod_qubits) - set(parking_end_qubits))
        if remaining:
            self.write_deactivate_instruction(remaining)
        if parking_end_qubits:
            self.write_move_instruction(parking_end_qubits, "Park", self.final_mapping)
            self.write_deactivate_instruction(parking_end_qubits)

    def _plan_parking(self, aod_qubits, direction):
        """Find clear horizontal paths for the columns that need parking."""
        aod_set = set(aod_qubits)
        all_aod_xs = sorted({self.current_mapping[q][0] for q in aod_qubits})
        activate_ys = {self.current_mapping[q][1] for q in aod_qubits}
        stationary_by_row = {y: [] for y in activate_ys}
        for q, (x, y) in enumerate(self.current_mapping):
            if q not in aod_set and y in activate_ys:
                stationary_by_row[y].append(x)
        blocked_xs = {x for row in stationary_by_row.values() for x in row}
        begin = self.current_mapping.copy()
        if blocked_xs.isdisjoint(all_aod_xs):
            return begin

        # Every atom on a column must stop before the first obstacle in its row.
        bounds = {}
        for q in aod_qubits:
            x, y = self.current_mapping[q]
            left, right = bounds.get(x, (-math.inf, math.inf))
            for obstacle_x in stationary_by_row[y]:
                if obstacle_x < x:
                    left = max(left, obstacle_x)
                elif obstacle_x > x:
                    right = min(right, obstacle_x)
            bounds[x] = left, right

        park_x = _choose_parking_columns(
            all_aod_xs,
            blocked_xs,
            self.PARKING_DIST,
            bounds=bounds,
            direction=direction,
        )
        if park_x is None:
            return None

        parking_qs = [q for q in aod_qubits if self.current_mapping[q][0] in park_x]
        parking_ys = {self.current_mapping[q][1] for q in parking_qs}
        if any(not park_x.keys().isdisjoint(stationary_by_row[y]) for y in parking_ys):
            return None
        for q in parking_qs:
            x, y = self.current_mapping[q]
            begin[q] = park_x[x], y
        if not self._batch_move_is_clear(parking_qs, self.current_mapping, begin):
            return None
        return begin

    def _plan_rearrangement(self, aod_qubits, direction):
        begin = self._plan_parking(aod_qubits, direction)
        if begin is None:
            return None

        end = begin.copy()
        stationary = _stationary_positions(begin, aod_qubits)
        offset = direction * self.PARKING_DIST
        for q in aod_qubits:
            start_x, start_y = begin[q]
            target_x, target_y = self.final_mapping[q]
            if _path_is_clear(begin[q], self.final_mapping[q], stationary):
                end[q] = self.final_mapping[q]
            elif start_x == target_x:
                end[q] = start_x + offset, start_y
            elif start_y == target_y:
                end[q] = start_x, start_y + offset
            else:
                end[q] = target_x + offset, target_y

        if not self._batch_move_is_clear(aod_qubits, begin, end):
            return None

        parking_qs = [q for q in aod_qubits if end[q] != self.final_mapping[q]]
        if parking_qs:
            # Other atoms may still be waiting for their own movement batch.
            final = end.copy()
            for q in parking_qs:
                final[q] = self.final_mapping[q]
            if not self._batch_move_is_clear(parking_qs, end, final):
                return None
        return begin, end

    def _batch_move_is_clear(self, moving, starts, ends):
        if len(set(ends)) != len(ends):
            return False
        stationary = _stationary_positions(starts, moving)
        if any(not _path_is_clear(starts[q], ends[q], stationary) for q in moving):
            return False
        vectors = [(starts[q][0], ends[q][0], starts[q][1], ends[q][1]) for q in moving]
        return all(self.compatible_2D(a, b) for a, b in combinations(vectors, 2))

    def _find_detour(self, q):
        """Find a waypoint for a single atom when nearby parking is blocked."""
        start, target = self.current_mapping[q], self.final_mapping[q]
        stationary = _stationary_positions(self.current_mapping, (q,))
        if target not in stationary:
            # On a line beyond the occupied sites, each obstacle rules out at
            # most one waypoint per segment. Try just enough sites to find a gap.
            rightmost = max(point[0] for point in self.current_mapping)
            x = max(target[0], rightmost) + self.PARKING_DIST
            for step in range(2 * len(stationary) + 1):
                waypoint = x, start[1] + step * self.PARKING_DIST
                if _path_is_clear(start, waypoint, stationary) and _path_is_clear(
                    waypoint, target, stationary
                ):
                    return waypoint
        raise ValueError(f"No collision-free ZAP path for atom {q}")

    def compatible_2D(self, a, b):
        """
        Check if two vectors are compatible when routing.

        Args:
            a (tuple): (start_x, end_x, start_y, end_y)
            b (tuple): (start_x, end_x, start_y, end_y)

        Returns:
            bool: True if compatible, False otherwise.
        """
        if a[0] == b[0] and a[1] != b[1]:
            return False
        if a[1] == b[1] and a[0] != b[0]:
            return False
        if a[0] < b[0] and a[1] >= b[1]:
            return False
        if a[0] > b[0] and a[1] <= b[1]:
            return False

        if a[2] == b[2] and a[3] != b[3]:
            return False
        if a[3] == b[3] and a[2] != b[2]:
            return False
        if a[2] < b[2] and a[3] >= b[3]:
            return False
        if a[2] > b[2] and a[3] <= b[3]:
            return False

        return True

    def find_maximal_independent_set(self, vectors):
        """Greedy independent set on a conflict graph of 2D move tuples ``(sx, tx, sy, ty)``."""
        vectors = deepcopy(vectors)
        for vector in vectors:
            if (vector[1], vector[3]) in self.current_mapping:
                vectors.remove(vector)

        violations = []
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                if not self.compatible_2D(vectors[i], vectors[j]):
                    violations.append((i, j))

        conflict_graph = {i: set() for i in range(len(vectors))}
        for i, j in violations:
            conflict_graph[i].add(j)
            conflict_graph[j].add(i)

        degrees = sorted(conflict_graph.keys(), key=lambda x: len(conflict_graph[x]))
        independent_set = []
        visited = set()

        for node in degrees:
            if node not in visited:
                independent_set.append(node)
                visited.update(conflict_graph[node])
                visited.add(node)

        if independent_set:
            execute_vectors = [vectors[i] for i in independent_set]
            return execute_vectors
        else:
            raise ValueError("No compatible vectors found.")

    def route_qubit(self):
        """Greedy maximal compatible move batches between scheduled gate layers."""
        _layered = ("layered_fidelity", "windowed_union", "deferred_binding")
        if self.placement_strategy in _layered or self.routing_strategy in _layered:
            warnings.warn(
                "Layered placement/routing is not implemented in this repository; "
                "using the standard greedy router path.",
                UserWarning,
                stacklevel=2,
            )

        placer = Placer(
            self.slm_sites,
            self.results_code,
            self.list_full_gates,
            self.qubit_mapping,
            self.routing_strategy,
            self.architecture,
        )
        self.current_mapping = list(placer.current_mapping)
        self.write_init_instruction()

        for index_list_gate, list_gate in enumerate(self.list_full_gates):
            self.index_list_gate = index_list_gate
            self.list_gate = list_gate
            self.stage_operation_ids = self.list_operation_ids[index_list_gate]

            self.final_mapping = placer.placing(self.index_list_gate)
            vectors, aod_qubits = [], []
            for q in range(self.n_q):
                if self.current_mapping[q] != self.final_mapping[q]:
                    aod_qubits.append(q)
                    vectors.append(
                        (
                            self.current_mapping[q][0],
                            self.final_mapping[q][0],
                            self.current_mapping[q][1],
                            self.final_mapping[q][1],
                        )
                    )
            while vectors:
                start_positions = set((v[0], v[2]) for v in vectors)
                safe_vectors = [
                    v for v in vectors if (v[1], v[3]) not in start_positions
                ]
                if not safe_vectors:
                    safe_vectors = [vectors[0]]
                execute_vectors = self.find_maximal_independent_set(safe_vectors)
                execute_aod_qubits = []
                for execute_vector in execute_vectors:
                    execute_idx = vectors.index(execute_vector)
                    execute_aod_qubits.append(aod_qubits[execute_idx])

                self.process_rearrangement(execute_aod_qubits)

                aod_qubits = [q for q in aod_qubits if q not in execute_aod_qubits]
                vectors = [
                    vector for vector in vectors if vector not in execute_vectors
                ]

            self.process_gate()
