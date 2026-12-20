"""Draw DC-BB graphs with site A above the backbone and site B below it."""

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from math import hypot
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import netlab_model as nm
import networkx as nx

from netlab.visualize import GraphVisualizer, StyleConfig, layout_row

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]


class DcBbVisualizer(GraphVisualizer):
    """Place DC rows above and below BB planes; group each plane in a box."""

    INK = "#172739"
    SECONDARY_DASH = "7 4"
    GROUP_GAP = 32

    def __init__(self, graph: nx.Graph, style: Optional[StyleConfig] = None):
        """Initialize DC-BB visualizer with appropriate style."""
        if style is None:
            style = StyleConfig(
                node_radius=9,
                node_spacing=32,
                group_padding=18,
                section_gap=36,
                canvas_padding=32,
                node_colors={"A": "#147653", "B": "#225EAA"},
                default_edge_color="#526779",
                default_box_fill="#F5F8FB",
                default_box_stroke="#CCD6E0",
                edge_width=2,
                edge_opacity=1,
                highlighted_edge_width=2.6,
                highlighted_edge_opacity=1,
                edge_colors={"bb_intersite": "#AD4B14"},
                box_colors={
                    "dc_A": ("#E7F4EE", "#A9CFBC"),
                    "dc_B": ("#EAF1FA", "#ACC6E5"),
                },
                highlight_edge_types={"bb_intersite"},
            )
        super().__init__(graph, style)
        self._groups: Optional[dict] = None

    def layout(self) -> Dict[str, Tuple[float, float]]:
        """Place aligned rows and reserve separate space for labels and wires."""
        self._groups = groups = self._group_nodes()
        sites = ("A", "B")
        dc_ids = sorted(groups["dc"]["A"].keys() | groups["dc"]["B"].keys())
        plane_ids = sorted(groups["bb"]["A"].keys() | groups["bb"]["B"].keys())
        radius = self.style.node_radius
        spacing = max(self.style.node_spacing, 2 * radius + 8)
        self._row_spacing = spacing
        self._row_clearance = (
            radius
            + max(self.style.edge_width, self.style.highlighted_edge_width) / 2
            + 1
        )
        padding = max(self.style.group_padding, radius + 6)
        gap = max(self.style.section_gap, 28)
        margin = max(self.style.canvas_padding, 32)
        dc_a = 108 + padding
        bb_a = dc_a + 2 * padding + gap
        bb_b = bb_a + max(80, 2 * radius + 36)
        dc_b = bb_b + 2 * padding + gap
        rows = {"dc": {"A": dc_a, "B": dc_b}, "bb": {"A": bb_a, "B": bb_b}}
        self._gap_centers = (dc_a + padding + gap / 2, dc_b - padding - gap / 2)
        self.canvas_height = dc_b + padding + 122

        self.positions = {}
        self._bounds: dict[str, Bounds] = {}
        self._node_groups: dict[str, str] = {}
        bands = {}
        for role, ids in (("dc", dc_ids), ("bb", plane_ids)):
            columns = []
            for group_id in ids:
                count = max(len(groups[role][site].get(group_id, ())) for site in sites)
                node_width = (count - 1) * spacing + 2 * padding
                label = (
                    f"Site A · DC-{group_id}" if role == "dc" else f"Plane {group_id}"
                )
                if role == "bb":
                    # Equal space on each side keeps the device rows centered.
                    box_width = node_width + 2 * self._label_width(label)
                    column_width = box_width
                else:
                    box_width = node_width + 32
                    column_width = max(box_width, self._label_width(label))
                columns.append((group_id, box_width, column_width))
            band_width = sum(width for _, _, width in columns)
            band_width += self.GROUP_GAP * max(0, len(columns) - 1)
            bands[role] = (columns, band_width)

        content_width = max(460, *(width for _, width in bands.values()))
        self.canvas_width = content_width + 2 * margin
        self._outside_x = (margin / 2, self.canvas_width - margin / 2)
        for role, (columns, band_width) in bands.items():
            left = (self.canvas_width - band_width) / 2
            for group_id, box_width, width in columns:
                center = left + width / 2
                for site in sites:
                    nodes = groups[role][site].get(group_id, [])
                    if not nodes:
                        continue
                    name = (
                        f"dc_{site}_{group_id}"
                        if role == "dc"
                        else f"bb_plane_{group_id}"
                    )
                    y = rows[role][site]
                    self.positions.update(
                        layout_row(
                            nodes,
                            center - (len(nodes) - 1) * spacing / 2,
                            y,
                            spacing,
                            sort_key=self._get_node_index,
                        )
                    )
                    self._node_groups.update(dict.fromkeys(nodes, name))
                    if role == "dc":
                        self._bounds[name] = (
                            center - box_width / 2,
                            y - padding,
                            center + box_width / 2,
                            y + padding,
                        )
                    else:
                        self._bounds[name] = (
                            left,
                            bb_a - padding,
                            left + width,
                            bb_b + padding,
                        )
                left += width + self.GROUP_GAP

        return self.positions

    @staticmethod
    def _label_width(label: str) -> float:
        return max(76, 10 * len(label) + 10)

    def _draw_all_groups(
        self, boxes_group: ET.Element, labels_group: ET.Element
    ) -> None:
        for name, (left, top, right, bottom) in self._bounds.items():
            fill, stroke = self.get_group_style(name)
            self.draw_box(
                boxes_group, left, top, right - left, bottom - top, fill, stroke, rx=10
            )
            label = self.get_group_label(name)
            if not label:
                continue
            if name.startswith("bb_plane_"):
                label_width = self._label_width(label)
                x, y = right - label_width / 2, (top + bottom) / 2 + 5
            else:
                x = (left + right) / 2
                y = top - 12 if name.startswith("dc_A_") else bottom + 24
            self.draw_label(labels_group, x, y, label, self.INK, 16, "bold")

        center = self.canvas_width / 2
        self.draw_label(
            labels_group, center, 39, "DC–BB interconnect", self.INK, 26, "bold"
        )
        self.draw_label(labels_group, center, 64, "Healthy topology", self.INK, 15)
        self._draw_legend(labels_group, center)

    def _draw_legend(self, parent: ET.Element, center: float) -> None:
        y = self.canvas_height - 69
        legend = ET.SubElement(parent, "g", id="legend")
        for site, x in (("A", center - 60), ("B", center + 40)):
            self.draw_node(
                legend, x - 11, y, self.get_node_color("", {"site": site}), radius=6
            )
            self.draw_label(legend, x + 23, y + 5, f"Site {site}", self.INK, 15)

        y += 31
        for offset, kind, label, dashed in (
            (-206, "dc_bb", "DC access", False),
            (-79, "bb_intersite", "WAN", False),
            (25, "bb_intersite", "Secondary WAN (wan-b)", True),
        ):
            x = center + offset
            style = self.get_edge_style("", "", {self.style.edge_color_attr: kind})
            line = self.draw_edge(legend, x, y, x + 26, y, style)
            if dashed:
                line.set("stroke-dasharray", self.SECONDARY_DASH)
            text = self.draw_label(legend, x + 34, y + 5, label, self.INK, 15)
            text.set("text-anchor", "start")

    def _draw_all_edges(self, parent: ET.Element) -> None:
        """Draw each physical wire with its own lane between its endpoints."""
        bundles: dict[tuple[str, str], list[tuple[object, dict]]] = defaultdict(list)
        graph = self.graph
        if isinstance(graph, nx.MultiGraph):
            edges = graph.edges(keys=True, data=True)
        else:
            edges = ((u, v, None, attrs) for u, v, attrs in graph.edges(data=True))
        for left, right, key, attrs in edges:
            if left in self.positions and right in self.positions:
                bundles[left, right].append((key, attrs))

        for highlighted in (False, True):
            for (left, right), wires in bundles.items():
                x1, y1 = self.positions[left]
                x2, y2 = self.positions[right]
                dx, dy = x2 - x1, y2 - y1
                length = hypot(dx, dy) or 1
                spacing = min(
                    7.0, self.style.node_radius * 1.5 / max(1, len(wires) - 1)
                )
                for lane, (key, attrs) in enumerate(wires):
                    edge_type = attrs.get(self.style.edge_color_attr)
                    if (edge_type in self.style.highlight_edge_types) != highlighted:
                        continue
                    offset = spacing * (lane - (len(wires) - 1) / 2)
                    shift_x, shift_y = -offset * dy / length, offset * dx / length
                    start = (x1 + shift_x, y1 + shift_y)
                    end = (x2 + shift_x, y2 + shift_y)
                    style = self.get_edge_style(left, right, attrs)
                    if len(wires) > 1 and style.width >= spacing:
                        style = replace(style, width=spacing * 0.75)
                    points = self._wire_points(left, right, start, end, offset)
                    if len(points) == 2:
                        wire = self.draw_edge(parent, *start, *end, style)
                    else:
                        wire = ET.SubElement(
                            parent,
                            "polyline",
                            {
                                "points": " ".join(f"{x},{y}" for x, y in points),
                                "fill": "none",
                                "stroke": style.color,
                                "stroke-width": str(style.width),
                                "stroke-opacity": str(style.opacity),
                                "stroke-linejoin": "round",
                            },
                        )
                    if key is not None:
                        name = str(key)
                        ET.SubElement(wire, "title").text = name
                        if attrs.get("link_type") == "bb_intersite" and re.fullmatch(
                            r"wan-b[0-9]*", name.rsplit("/", 1)[-1]
                        ):
                            wire.set("stroke-dasharray", self.SECONDARY_DASH)
                            wire.set("stroke-dashoffset", "-3")

    def _wire_points(
        self, left: str, right: str, start: Point, end: Point, offset: float
    ) -> tuple[Point, ...]:
        """Keep travel between boxes in the upper and lower gaps."""
        left_group = self._node_groups[left]
        right_group = self._node_groups[right]
        groups = (left_group, right_group)
        if left_group == right_group:
            row1 = self.positions[left][1]
            row2 = self.positions[right][1]
            if row1 == row2:
                # Pass around intervening devices on the same row.
                y = row1 - self._row_clearance - 4 + offset / 3
                return start, (start[0] + offset, y), (end[0] + offset, y), end
            lead = self._row_clearance + 2
            faces = (
                (row1 + lead, row2 - lead)
                if row1 < row2
                else (row1 - lead, row2 + lead)
            )
            return self._between_rows(start, end, faces, groups, offset)

        face_and_gap = []
        for node, name in ((left, left_group), (right, right_group)):
            upper = self.graph.nodes[node]["site"] == "A"
            box = self._bounds[name]
            leaves_down = upper == name.startswith("dc_")
            face_y = box[3] if leaves_down else box[1]
            face_and_gap.append((face_y, self._gap_centers[0 if upper else 1] + offset))
        (face1, gap1), (face2, gap2) = face_and_gap

        if gap1 == gap2 and face1 != face2:
            return self._between_rows(start, end, (face1, face2), groups, offset)

        if gap1 == gap2:
            return start, (start[0], gap1), (end[0], gap2), end

        outside = min(
            self._outside_x, key=lambda x: abs(x - start[0]) + abs(x - end[0])
        )
        outside += offset
        return (
            start,
            (start[0], gap1),
            (outside, gap1),
            (outside, gap2),
            (end[0], gap2),
            end,
        )

    def _between_rows(
        self,
        start: Point,
        end: Point,
        faces: tuple[float, float],
        groups: tuple[str, str],
        offset: float,
    ) -> tuple[Point, ...]:
        """Limit the approach angle so a long diagonal clears adjacent devices."""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        clearance = self._row_clearance + abs(offset)
        slope = (self._row_spacing - clearance) / clearance
        corners = []
        straight = True
        for (x, y), face, group in zip((start, end), faces, groups, strict=True):
            desired = x + dx * (face - y) / dy
            run = max(0, slope * abs(face - y))
            left, _, right, _ = self._bounds[group]
            port = min(max(desired, left + 4, x - run), right - 4, x + run)
            corners.append((port, face))
            straight &= port == desired
        return (start, end) if straight else (start, *corners, end)

    def _group_nodes(self) -> dict:
        """Group nodes by role, site, and ID."""
        groups = {
            "dc": {"A": defaultdict(list), "B": defaultdict(list)},
            "bb": {"A": defaultdict(list), "B": defaultdict(list)},
        }

        for node, attrs in self.graph.nodes(data=True):
            role = attrs.get("role")
            site = attrs.get("site")

            if not role or not site:
                continue

            if role == "dc":
                dc_id = attrs.get("dc_row_id")
                if dc_id is not None:
                    groups["dc"][site][dc_id].append(node)
            elif role == "bb":
                plane_id = attrs.get("bb_plane_id")
                if plane_id is not None:
                    groups["bb"][site][plane_id].append(node)

        return groups

    def _get_node_index(self, node: str) -> int:
        """Extract numeric index from node ID."""
        parts = node.split("/")
        try:
            return int(parts[-1])
        except ValueError:
            return 0

    def get_groups(self) -> Dict[str, List[str]]:
        """Return DC rows and BB planes as groups for box drawing."""
        if self._groups is None:
            self._groups = self._group_nodes()

        result = {}

        for site in ["A", "B"]:
            for dc_id, nodes in self._groups["dc"][site].items():
                result[f"dc_{site}_{dc_id}"] = nodes

        bb_plane_ids = sorted(
            set(self._groups["bb"]["A"].keys()) | set(self._groups["bb"]["B"].keys())
        )
        for plane_id in bb_plane_ids:
            nodes_a = self._groups["bb"]["A"].get(plane_id, [])
            nodes_b = self._groups["bb"]["B"].get(plane_id, [])
            result[f"bb_plane_{plane_id}"] = nodes_a + nodes_b

        return result

    def get_group_style(self, group_name: str) -> Tuple[str, str]:
        """Get style for a group based on its type."""
        if group_name.startswith("dc_A"):
            return self.style.box_colors.get("dc_A", ("#E8F5E9", "#4CAF50"))
        elif group_name.startswith("dc_B"):
            return self.style.box_colors.get("dc_B", ("#E3F2FD", "#2196F3"))
        elif group_name.startswith("bb_plane"):
            return (self.style.default_box_fill, self.style.default_box_stroke)
        return super().get_group_style(group_name)

    def backbone_attachment_counts(self) -> dict[str, int]:
        """Count the physical access wires at each backbone device, including zeros."""
        return {
            name: sum(
                kind == "dc_bb"
                for _, _, kind in self.graph.edges(name, data="link_type")
            )
            for name, attrs in self.graph.nodes(data=True)
            if attrs["role"] == "bb"
        }

    def get_group_label(self, group_name: str) -> Optional[str]:
        """Get label for a group."""
        if group_name.startswith("dc_"):
            parts = group_name.split("_")
            if len(parts) >= 3:
                return f"Site {parts[1]} · DC-{parts[2]}"
        elif group_name.startswith("bb_plane_"):
            plane_id = group_name.replace("bb_plane_", "")
            return f"Plane {plane_id}"
        return None


def topology(model: nm.Model) -> DcBbVisualizer:
    """Project the recorded effective model to physical wires, preserving parallel links."""
    graph = nx.MultiGraph()
    nodes = model.nodes
    nodes_attrs = nodes.column("attrs")
    for row, name in enumerate(nodes.addresses):
        attrs = (
            nodes_attrs.value_at(row)
            if nodes_attrs.state[row] == nm.State.STATED
            else None
        )
        if not isinstance(attrs, Mapping):
            raise ValueError(f"Node {name!r} has no DC–BB layout labels")
        role = attrs.get("role")
        grouping = (
            {"dc": "dc_row_id", "bb": "bb_plane_id"}.get(role)
            if isinstance(role, str)
            else None
        )
        if (
            grouping is None
            or attrs.get("site") not in ("A", "B")
            or type(attrs.get(grouping)) is not int
        ):
            raise ValueError(f"Node {name!r} has no DC–BB layout labels")
        graph.add_node(name, **attrs)
    links = model.links
    links_attrs = links.column("attrs")
    for row, name in enumerate(links.addresses):
        left = links.column("end_a").value_at(row)
        right = links.column("end_b").value_at(row)
        capacity = links.column("capacity").value_at(row)
        attrs = (
            links_attrs.value_at(row)
            if links_attrs.state[row] == nm.State.STATED
            else None
        )
        if not isinstance(attrs, Mapping) or attrs.get("link_type") not in (
            "dc_bb",
            "bb_intersite",
        ):
            raise ValueError(f"Link {name!r} has no DC–BB link type")
        graph.add_edge(left, right, key=name, **{**attrs, "capacity": capacity})
    return DcBbVisualizer(graph)
