"""Draw DC-BB graphs with site A above the backbone and site B below it."""

from collections import defaultdict
from collections.abc import Mapping
from hashlib import sha256
from math import hypot
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import netlab_model as nm
import networkx as nx

from netlab.visualize import GraphVisualizer, StyleConfig, layout_row


class DcBbVisualizer(GraphVisualizer):
    """Place DC rows above and below BB planes; group each plane in a box."""

    # DC-BB specific layout constants (not in StyleConfig)
    DC_ROW_GAP = 24
    BB_PLANE_GAP = 30
    BB_NODE_SPACING = 20

    def __init__(self, graph: nx.Graph, style: Optional[StyleConfig] = None):
        """Initialize DC-BB visualizer with appropriate style."""
        if style is None:
            style = StyleConfig(
                node_radius=8,
                node_spacing=20,
                group_padding=16,
                section_gap=180,
                canvas_padding=40,
                node_colors={"A": "#4CAF50", "B": "#2196F3"},
                edge_colors={"bb_intersite": "#FF9800"},
                box_colors={
                    "dc_A": ("#E8F5E9", "#4CAF50"),
                    "dc_B": ("#E3F2FD", "#2196F3"),
                },
                highlight_edge_types={"bb_intersite"},
            )
        super().__init__(graph, style)
        self._groups: Optional[dict] = None

    def layout(self) -> Dict[str, Tuple[float, float]]:
        """Position nodes by semantic attributes in 3-tier layout."""
        groups = self._group_nodes()
        self._groups = groups
        positions = {}

        dc_ids = sorted(set(groups["dc"]["A"].keys()) | set(groups["dc"]["B"].keys()))
        bb_plane_ids = sorted(
            set(groups["bb"]["A"].keys()) | set(groups["bb"]["B"].keys())
        )

        max_dc_nodes = 0
        for site in ["A", "B"]:
            for dc_id in dc_ids:
                max_dc_nodes = max(max_dc_nodes, len(groups["dc"][site].get(dc_id, [])))

        dc_row_box_width = (
            max_dc_nodes * self.style.node_spacing + self.style.group_padding * 2
        )

        max_bb_nodes_per_plane = 0
        for site in ["A", "B"]:
            for plane_id in bb_plane_ids:
                max_bb_nodes_per_plane = max(
                    max_bb_nodes_per_plane, len(groups["bb"][site].get(plane_id, []))
                )

        bb_plane_width = max_bb_nodes_per_plane * self.BB_NODE_SPACING + 32
        self._bb_plane_width = bb_plane_width

        num_dc_rows = len(dc_ids)
        num_planes = len(bb_plane_ids)

        dc_band_width = (
            num_dc_rows * dc_row_box_width + (num_dc_rows - 1) * self.DC_ROW_GAP
        )
        bb_band_width = (
            num_planes * bb_plane_width + (num_planes - 1) * self.BB_PLANE_GAP
        )

        content_width = max(dc_band_width, bb_band_width)
        self.canvas_width = content_width + self.style.canvas_padding * 2

        y_dc_a = (
            self.style.canvas_padding
            + self.style.node_radius
            + self.style.group_padding
        )
        y_bb_start = (
            y_dc_a
            + self.style.node_radius
            + self.style.group_padding
            + self.style.section_gap
        )

        bb_section_height = (
            self.style.node_radius * 2 + 40 + self.style.node_radius * 2 + 60
        )

        y_dc_b = y_bb_start + bb_section_height + self.style.section_gap

        self.canvas_height = (
            y_dc_b
            + self.style.node_radius
            + self.style.group_padding
            + self.style.canvas_padding
        )

        dc_start_x = self.style.canvas_padding + (content_width - dc_band_width) / 2
        for i, dc_id in enumerate(dc_ids):
            nodes = groups["dc"]["A"].get(dc_id, [])
            row_x = (
                dc_start_x
                + i * (dc_row_box_width + self.DC_ROW_GAP)
                + self.style.group_padding
                + self.style.node_radius
            )
            row_positions = layout_row(
                nodes,
                row_x,
                y_dc_a,
                self.style.node_spacing,
                sort_key=self._get_node_index,
            )
            positions.update(row_positions)

        for i, dc_id in enumerate(dc_ids):
            nodes = groups["dc"]["B"].get(dc_id, [])
            row_x = (
                dc_start_x
                + i * (dc_row_box_width + self.DC_ROW_GAP)
                + self.style.group_padding
                + self.style.node_radius
            )
            row_positions = layout_row(
                nodes,
                row_x,
                y_dc_b,
                self.style.node_spacing,
                sort_key=self._get_node_index,
            )
            positions.update(row_positions)

        bb_start_x = self.style.canvas_padding + (content_width - bb_band_width) / 2
        y_bb_a = y_bb_start + self.style.node_radius + 20
        y_bb_b = y_bb_start + bb_section_height - self.style.node_radius - 20

        for i, plane_id in enumerate(bb_plane_ids):
            plane_left_x = bb_start_x + i * (bb_plane_width + self.BB_PLANE_GAP)

            # Site A BB nodes (top row within plane)
            nodes_a = groups["bb"]["A"].get(plane_id, [])
            start_x = plane_left_x + 16 + self.style.node_radius
            positions.update(
                layout_row(
                    nodes_a,
                    start_x,
                    y_bb_a,
                    self.BB_NODE_SPACING,
                    sort_key=self._get_node_index,
                )
            )

            # Site B BB nodes (bottom row within plane)
            nodes_b = groups["bb"]["B"].get(plane_id, [])
            positions.update(
                layout_row(
                    nodes_b,
                    start_x,
                    y_bb_b,
                    self.BB_NODE_SPACING,
                    sort_key=self._get_node_index,
                )
            )

        self.positions = positions
        return positions

    def _draw_all_edges(self, parent: ET.Element) -> None:
        """Give parallel wires distinct lanes, with highlighted wires on top."""
        bundles: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for left, right, attrs in self.graph.edges(data=True):
            if left in self.positions and right in self.positions:
                bundles[left, right].append(attrs)
        for highlighted in (False, True):
            for (left, right), wires in bundles.items():
                x1, y1 = self.positions[left]
                x2, y2 = self.positions[right]
                dx, dy = x2 - x1, y2 - y1
                length = hypot(dx, dy) or 1
                spacing = min(5.0, self.style.node_radius / max(1, len(wires) - 1))
                for lane, attrs in enumerate(wires):
                    edge_type = attrs.get(self.style.edge_color_attr)
                    if (edge_type in self.style.highlight_edge_types) != highlighted:
                        continue
                    offset = spacing * (lane - (len(wires) - 1) / 2) / length
                    shift_x, shift_y = -offset * dy, offset * dx
                    self.draw_edge(
                        parent,
                        x1 + shift_x,
                        y1 + shift_y,
                        x2 + shift_x,
                        y2 + shift_y,
                        self.get_edge_style(left, right, attrs),
                    )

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
        if parts:
            try:
                return int(parts[-1])
            except ValueError:
                pass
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
                return f"DC-{parts[2]}"
        elif group_name.startswith("bb_plane_"):
            plane_id = group_name.replace("bb_plane_", "")
            return f"Plane {plane_id}"
        return None


def topology(record: dict) -> DcBbVisualizer:
    """Project the recorded effective model to physical wires, preserving parallel links."""
    proof = record["provenance"]["model"]
    document = proof["document"]
    if f"sha256:{sha256(document.encode('utf-8')).hexdigest()}" != proof["sha256"]:
        raise ValueError("The effective model digest does not match the record")
    model = nm.build_model(nm.read_document(document, name="the recorded model"))
    if nm.view_digest(model) != proof["view_digest"]:
        raise ValueError("The effective model view does not match the record")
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
