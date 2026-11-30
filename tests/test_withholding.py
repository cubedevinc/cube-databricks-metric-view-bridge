# Copyright 2026 Cube Dev, Inc.
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0

"""strict_members=False: publish the rest of a view without what no Metric View holds."""

import pytest
import yaml

from cube_databricks_metric_view_bridge import (
    Refusal,
    RefusalCode,
    convert_cube_view_to_databricks_metric_view,
)

# A fact cube with a cross-joined layout cube, a one_to_many child, a segment, a
# hierarchy, a time dimension with a custom granularity, and an unrelated root.
_CUBES = """
cubes:
  - name: metrics
    sql_table: main.sales.metrics
    joins:
      - {name: layout, sql: "1 = 1", relationship: many_to_one}
      - {name: workspaces, sql: "{CUBE}.account_id = {workspaces}.account_id", relationship: one_to_many}
      - {name: owners, sql: "{CUBE}.owner_id = {owners}.id", relationship: many_to_one}
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: region, sql: region, type: string}
      - {name: country, sql: country, type: string}
      - name: ts
        sql: ts
        type: time
        granularities:
          - {name: fiscal_year, interval: 1 year, offset: 3 months}
      - {name: layout_label, sql: "{layout.label}", type: string}
      - {name: raw_label, sql: "{layout}.label", type: string}
    measures:
      - {name: sessions, sql: sessions, type: sum}
      - name: layout_value
        sql: "CASE WHEN {layout.idx} = 1 THEN {sessions} ELSE 0 END"
        type: number
      - {name: owner_sessions, sql: "CASE WHEN {owners.role} = 'AE' THEN sessions END", type: sum}
      - {name: top_idx, sql: "{CUBE.layout.idx}", type: max}
    segments:
      - {name: paid_only, sql: "{CUBE}.plan = 'paid'"}
    hierarchies:
      - {name: geo, levels: [region, country]}
  - name: layout
    sql_table: main.sales.layout
    dimensions:
      - {name: idx, sql: idx, type: number, primary_key: true}
      - {name: label, sql: label, type: string}
  - name: workspaces
    sql_table: main.sales.workspaces
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: workspace_name, sql: name, type: string}
  - name: owners
    sql_table: main.sales.owners
    joins:
      - {name: layout, sql: "{CUBE}.layout_id = {layout}.idx", relationship: many_to_one}
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: role, sql: role, type: string}
"""


def _view(*entries):
    lines = "".join(f"      - {entry}\n" for entry in entries)
    return _CUBES + f"views:\n  - name: probe\n    cubes:\n{lines}"


def _convert(model, **kwargs):
    return convert_cube_view_to_databricks_metric_view(
        {"model.yml": model}, "probe", strict_members=False, **kwargs
    )


def _members(result):
    metric_view = yaml.safe_load(result.metric_view_yaml)
    return (
        [item["name"] for item in metric_view.get("dimensions") or []],
        [item["name"] for item in metric_view.get("measures") or []],
        [join["name"] for join in metric_view.get("joins") or []],
    )


def _bridge_issues(result):
    return [(item.code, item.element) for item in result.issues if item.origin == "bridge"]


@pytest.mark.parametrize(
    "condition, reason",
    [
        ("1 = 1", "whose condition reads no column of 'layout'"),
        (
            "{CUBE}.layout_id = {layout}.idx OR 1 = 1",
            "whose condition has a branch that reads no column of 'layout'",
        ),
    ],
)
def test_members_behind_a_cross_join_are_withheld_with_every_member_that_reads_them(
    condition, reason
):
    model = _view(
        "{join_path: metrics, includes: [region, sessions, layout_value, layout_label]}",
        "{join_path: metrics.layout, includes: [idx, label]}",
    ).replace('{name: layout, sql: "1 = 1",', f'{{name: layout, sql: "{condition}",')
    assert condition in model

    result = _convert(model)

    # Cube joins layout only for a query that reads it, so sessions keeps Cube's
    # numbers only while the Metric View does not join it at all.
    assert _members(result) == (["region"], ["sessions"], [])
    assert _bridge_issues(result) == [
        ("JOIN_NOT_REPRESENTABLE", "layout.idx"),
        ("JOIN_NOT_REPRESENTABLE", "layout.label"),
        ("JOIN_NOT_REPRESENTABLE", "metrics.layout_value"),
        ("JOIN_NOT_REPRESENTABLE", "metrics.layout_label"),
    ]
    reasons = {item.element: item.message for item in result.issues}
    assert reason in reasons["layout.idx"]
    assert reasons["metrics.layout_value"].startswith(
        "measure 'metrics.layout_value' reads cube 'layout', which is reached through join "
        "'metrics' -> 'layout'"
    )


def test_members_behind_a_one_to_many_join_are_withheld():
    model = _view(
        "{join_path: metrics, includes: [region, sessions]}",
        "{join_path: metrics.workspaces, includes: [workspace_name]}",
    )

    result = _convert(model)

    assert _members(result) == (["region"], ["sessions"], [])
    [issue] = [item for item in result.issues if item.origin == "bridge"]
    assert (issue.code, issue.element) == ("JOIN_NOT_REPRESENTABLE", "workspaces.workspace_name")
    assert "which is one_to_many" in issue.message


def test_a_second_root_is_withheld_with_its_readers_and_the_first_join_path_keeps_the_root():
    model = _view(
        "{join_path: metrics, includes: [region, sessions, owner_sessions]}",
        "{join_path: owners, includes: [role]}",
    )

    result = _convert(model)

    assert result.source == "metrics"
    assert _members(result) == (["region"], ["sessions"], [])
    assert _bridge_issues(result) == [
        ("JOIN_PATH_UNSUPPORTED", "owners.role"),
        ("JOIN_PATH_UNSUPPORTED", "metrics.owner_sessions"),
    ]
    reasons = {item.element: item.message for item in result.issues}
    assert "from another root than the view's root 'metrics'" in reasons["owners.role"]


def test_members_reading_a_cut_off_cube_by_path_or_raw_column_are_withheld():
    model = _view(
        "{join_path: metrics, includes: [region, sessions, raw_label, top_idx]}",
        "{joinPath: metrics.layout, prefix: true, includes: [{name: label, alias: name}]}",
    )

    result = _convert(model)

    assert _members(result) == (["region"], ["sessions"], [])
    assert _bridge_issues(result) == [
        ("JOIN_NOT_REPRESENTABLE", "layout.label"),
        ("JOIN_NOT_REPRESENTABLE", "metrics.raw_label"),
        ("JOIN_NOT_REPRESENTABLE", "metrics.top_idx"),
    ]


def test_a_cube_reached_by_a_dropped_and_a_kept_join_path_is_refused():
    # Which path Cube takes for a plain {layout} read is ambiguous, as without withholding.
    model = _view(
        "{join_path: metrics, includes: [sessions]}",
        "{join_path: metrics.layout, includes: [idx]}",
        "{join_path: metrics.owners.layout, prefix: true, includes: [label]}",
    )

    with pytest.raises(Refusal) as refused:
        _convert(model)

    assert refused.value.code == RefusalCode.VIEW_JOIN_PATH_UNSUPPORTED
    assert "'metrics.layout' and 'metrics.owners.layout'" in str(refused.value)


def test_a_segment_is_withheld_and_a_hierarchy_and_custom_granularities_dropped():
    model = _view("{join_path: metrics, includes: [region, country, ts, sessions, paid_only, geo]}")

    result = _convert(model)

    assert _members(result) == (["region", "country", "ts"], ["sessions"], [])
    assert _bridge_issues(result) == [
        ("SEGMENT_UNSUPPORTED", "metrics.paid_only"),
        ("METADATA_DROPPED", "metrics.geo"),
        ("METADATA_DROPPED", "metrics.ts"),
    ]
    reasons = {item.element: item.message for item in result.issues}
    assert "custom granularities (fiscal_year)" in reasons["metrics.ts"]
    metric_view = yaml.safe_load(result.metric_view_yaml)
    assert {item["name"]: item["expr"] for item in metric_view["dimensions"]}["ts"] == "source.ts"


def test_includes_star_withholds_each_member_of_a_dropped_entry():
    model = _view(
        "{join_path: metrics, includes: [region, sessions]}",
        '{join_path: metrics.layout, includes: "*"}',
    )

    result = _convert(model)

    assert _bridge_issues(result) == [
        ("JOIN_NOT_REPRESENTABLE", "layout.idx"),
        ("JOIN_NOT_REPRESENTABLE", "layout.label"),
    ]


def test_the_view_with_the_withheld_members_excluded_converts_with_nothing_to_report():
    # What a caller converts on its second pass: the same projection, no bridge issue.
    model = _view(
        "{join_path: metrics, includes: [region, sessions, layout_value, paid_only, geo], "
        "excludes: [layout_value, paid_only]}",
        "{join_path: metrics.layout, includes: [idx], excludes: [idx]}",
        "{join_path: owners, includes: [role], excludes: [role]}",
    )

    result = _convert(model)

    assert _members(result) == (["region"], ["sessions"], [])
    assert _bridge_issues(result) == [("METADATA_DROPPED", "metrics.geo")]


def test_a_view_with_every_member_withheld_is_refused_naming_each():
    model = _view(
        "{join_path: metrics, includes: [layout_value, paid_only]}",
        "{join_path: metrics.layout, includes: [idx]}",
    )

    with pytest.raises(Refusal) as refused:
        _convert(model)

    assert refused.value.code == RefusalCode.VIEW_FULLY_WITHHELD
    for element in ("layout.idx", "metrics.layout_value", "metrics.paid_only"):
        assert f"'{element}'" in str(refused.value)


@pytest.mark.parametrize(
    "entries",
    [
        ("{join_path: metrics, includes: [sessions]}", "{join_path: metrics.layout, includes: [idx]}"),
        ("{join_path: metrics, includes: [sessions]}", "{join_path: owners, includes: [role]}"),
        ("{join_path: metrics, includes: [sessions, paid_only]}",),
        ("{join_path: metrics, includes: [sessions, geo]}",),
        ("{join_path: metrics, includes: [sessions, ts]}",),
    ],
)
def test_strict_members_still_refuses_the_view_by_default(entries):
    with pytest.raises(Refusal):
        convert_cube_view_to_databricks_metric_view({"model.yml": _view(*entries)}, "probe")
