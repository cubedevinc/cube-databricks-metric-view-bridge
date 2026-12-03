# Copyright 2026 Cube Dev, Inc.
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0

"""A dimension whose SQL binds names of its own is computed in its cube's source."""

import pytest
import yaml
from _util import by_name, expr_of, model_of
from ossie_cube import ConversionError

from cube_databricks_metric_view_bridge import (
    convert_cube_view_to_databricks_metric_view,
    convert_cube_view_to_ossie,
)

_SUBQUERY = (
    "(SELECT COUNT(*) FROM VALUES (10, 3), (20, 3), (10, 1) AS e(account_key, product_key)"
    " WHERE e.account_key = {CUBE}.account_key)"
)

_MODEL = """
cubes:
  - name: subs
    sql: "SELECT * FROM VALUES (1, 10), (2, 20) AS t(id, account_key)"
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: account_key, sql: account_key, type: number}
      - {name: entitled_products, sql: "%s", type: number}
%s
    measures:
      - {name: rows, type: count}
%s
views:
  - name: probe
    cubes:
      - join_path: subs
        includes: %s
"""


_JOINED_MODEL = """
cubes:
  - name: orders
    sql_table: main.sales.orders
    joins:
      - {name: subs, sql: "{CUBE}.sub_id = {subs}.id", relationship: many_to_one}
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: sub_id, sql: sub_id, type: number}
      - {name: line_products, sql: "{CUBE}.quantity * {subs.entitled_products}", type: number}
  - name: subs
    sql_table: main.sales.subs
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: entitled_products, sql: "%s", type: number}
views:
  - name: probe
    cubes:
      - {join_path: orders, includes: [line_products]}
"""


def _model(dimension=_SUBQUERY, dimensions="", measures="", includes="[entitled_products, rows]"):
    return _MODEL % (dimension, dimensions, measures, includes)


def _convert(model, **kwargs):
    result = convert_cube_view_to_databricks_metric_view({"model.yml": model}, "probe", **kwargs)
    return yaml.safe_load(result.metric_view_yaml)


def _expressions(metric_view, collection="dimensions"):
    return {item["name"]: item["expr"] for item in metric_view[collection]}


def test_own_cube_subquery_dimension_reads_a_column_computed_in_the_source():
    metric_view = _convert(_model())

    assert metric_view["source"] == (
        "SELECT *, (SELECT COUNT(*) FROM VALUES (10, 3), (20, 3), (10, 1) AS e(account_key, "
        "product_key) WHERE e.account_key = `subs`.account_key) AS __cube_dmv_column_0__ "
        "FROM (SELECT * FROM VALUES (1, 10), (2, 20) AS t(id, account_key)) AS `subs`"
    )
    assert _expressions(metric_view)["entitled_products"] == "source.__cube_dmv_column_0__"
    assert _expressions(metric_view, "measures")["rows"] == "COUNT(DISTINCT source.id)"


def test_lambda_dimension_is_computed_over_the_qualified_table():
    model = """
cubes:
  - name: orders
    sql_table: orders
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: tag_count, sql: "size(filter({CUBE}.tags, t -> t <> ''))", type: number}
views:
  - name: probe
    cubes:
      - {join_path: orders, includes: [tag_count]}
"""

    metric_view = _convert(model, default_catalog="main", default_schema="sales")
    renamed = _convert(
        model, default_catalog="main", default_schema="sales", catalog_map={"main": "freenow"}
    )

    assert metric_view["source"] == (
        "SELECT *, size(filter(`orders`.tags, t -> t <> '')) AS __cube_dmv_column_0__ "
        "FROM main.sales.orders AS `orders`"
    )
    assert renamed["source"] == metric_view["source"].replace("main.", "freenow.")
    assert _expressions(metric_view)["tag_count"] == "source.__cube_dmv_column_0__"


@pytest.mark.parametrize("reference", ["{account_key}", "{CUBE.account_key}", "{subs.account_key}"])
def test_a_dimension_read_inside_the_subquery_is_pasted_as_cube_pastes_it(reference):
    # Cube prefixes SQL that is one identifier with the cube's alias, so it reads the
    # outer row rather than binding to the subquery's own `account_key`.
    metric_view = _convert(_model(_SUBQUERY.replace("{CUBE}.account_key", reference)))

    assert (
        "WHERE e.account_key = `subs`.account_key) AS __cube_dmv_column_0__"
        in (metric_view["source"])
    )


def test_measures_and_dimensions_that_read_the_dimension_read_its_column():
    metric_view = _convert(
        _model(
            dimensions=(
                "      - name: is_entitled\n"
                "        sql: \"CASE WHEN {entitled_products} > 0 THEN 'yes' ELSE 'no' END\"\n"
                "        type: string"
            ),
            measures="      - {name: entitlements, sql: '{entitled_products}', type: sum}",
            includes="[entitled_products, is_entitled, entitlements]",
        )
    )

    assert metric_view["source"].count(" AS __cube_dmv_column_") == 1
    assert _expressions(metric_view) == {
        "entitled_products": "source.__cube_dmv_column_0__",
        "is_entitled": "CASE WHEN source.__cube_dmv_column_0__ > 0 THEN 'yes' ELSE 'no' END",
    }
    assert _expressions(metric_view, "measures") == {
        "entitlements": "SUM(source.__cube_dmv_column_0__)"
    }


def test_a_measure_subquery_reading_the_dimension_exposes_its_column_on_the_source():
    metric_view = _convert(
        _model(
            measures=(
                "      - name: entitled_rows\n"
                '        sql: "CASE WHEN EXISTS (SELECT 1 FROM main.sales.plans p'
                ' WHERE p.size = {entitled_products}) THEN 1 END"\n'
                "        type: sum"
            ),
            includes="[entitled_products, entitled_rows]",
        )
    )

    assert metric_view["source"].startswith(
        "SELECT *, __cube_dmv_column_0__ AS __cube_outer_0__ FROM (SELECT *, (SELECT COUNT(*)"
    )
    assert metric_view["source"].endswith(") AS `subs`) AS __cube_outer_source__")
    assert (
        "WHERE p.size = __cube_outer_0__" in _expressions(metric_view, "measures")["entitled_rows"]
    )


def test_a_joined_cube_dimension_that_reads_the_dimension_reads_its_column_through_the_join():
    model = _JOINED_MODEL % _SUBQUERY

    metric_view = _convert(model)

    (join,) = metric_view["joins"]
    assert join["source"].endswith("AS __cube_dmv_column_0__ FROM main.sales.subs AS `subs`")
    assert _expressions(metric_view)["line_products"] == (
        "source.quantity * subs.__cube_dmv_column_0__"
    )


def test_a_join_condition_that_reads_the_dimension_reads_its_column():
    model = (_JOINED_MODEL % _SUBQUERY).replace(
        'sql: "{CUBE}.sub_id = {subs}.id"',
        'sql: "{CUBE}.sub_id = {subs}.id AND {CUBE}.min_products <= {subs.entitled_products}"',
    )

    (join,) = _convert(model)["joins"]

    assert join["source"].endswith("AS __cube_dmv_column_0__ FROM main.sales.subs AS `subs`")
    assert join["on"] == (
        "source.sub_id = subs.id AND source.min_products <= subs.__cube_dmv_column_0__"
    )


def test_the_ossie_projection_keeps_the_dimension_sql():
    ossie_yaml = convert_cube_view_to_ossie({"model.yml": _model()}, "probe")[0]

    model = model_of(ossie_yaml)
    (dataset,) = model["datasets"]
    assert dataset["source"].startswith("SELECT * FROM VALUES")
    field = by_name(dataset["fields"])["entitled_products"]
    assert "__cube_dmv_column" not in expr_of(field)


def test_the_column_name_avoids_names_the_model_already_uses():
    metric_view = _convert(
        _model(dimensions="      - {name: id_copy, sql: __cube_dmv_column_0__, type: number}")
    )

    assert _expressions(metric_view)["entitled_products"] == "source.___cube_dmv_column_0__"


@pytest.mark.parametrize(
    ("dimension", "error"),
    [
        (
            "(SELECT max(sku) FROM main.sales.items i WHERE i.user_id = {users.id})",
            "contains nested SQL bindings",
        ),
        (
            "(SELECT max(sku) FROM main.sales.items i WHERE i.user_id = {users}.id)",
            "contains nested SQL bindings",
        ),
        ("(SELECT max(sku) FROM main.sales.items i WHERE i.n = {rows})", "references measure"),
        ("max({CUBE}.id) + (SELECT 1)", "cannot qualify safely"),
        ("(SELECT 1) + row_number() OVER (ORDER BY {CUBE}.id)", "cannot qualify safely"),
        ("my_udf({CUBE}.id) + (SELECT 1)", "cannot qualify safely"),
        ("{CUBE}.id @@ (SELECT 1", "cannot qualify safely"),
        ("explode(filter({CUBE}.tags, t -> t <> ''))", "cannot qualify safely"),
        (
            "(SELECT count(*) FROM main.sales.places p WHERE p.n = users.id)",
            "cannot qualify safely",
        ),
        (
            "(SELECT count(*) FROM main.sales.places p WHERE p.loc = {location})",
            "no safe static publication expression",
        ),
    ],
    ids=[
        "reads another cube's dimension",
        "reads another cube's column",
        "reads a measure",
        "aggregates its rows",
        "windows its rows",
        "calls an unknown function",
        "unparseable",
        "generates rows",
        "names another cube's table",
        "pastes a geo dimension",
    ],
)
def test_a_dimension_whose_source_value_could_differ_from_cube_stays_refused(dimension, error):
    geo = (
        "      - name: location\n"
        "        type: geo\n"
        "        latitude: {sql: \"{CUBE}.lat\"}\n"
        "        longitude: {sql: \"{CUBE}.lng\"}"
    )
    model = (
        _model(dimension=dimension, dimensions=geo)
        .replace(
            "views:",
            "  - name: users\n"
            "    sql_table: main.sales.users\n"
            "    dimensions:\n"
            "      - {name: id, sql: id, type: number, primary_key: true}\n"
            "views:",
        )
        .replace(
            "    measures:\n",
            "    joins:\n"
            '      - {name: users, sql: "{CUBE}.account_key = {users}.id", '
            "relationship: many_to_one}\n"
            "    measures:\n",
        )
        + "      - {join_path: subs.users, includes: []}\n"
    )

    with pytest.raises(ConversionError, match=error) as refused:
        _convert(model)
    assert refused.value.code in ("CUBE_MEMBER_SQL_UNSUPPORTED", "CUBE_MEMBER_UNSUPPORTED")


_WITHHOLDING_MODEL = """
cubes:
  - name: metrics
    sql_table: main.sales.metrics
    joins:
      - {name: layout, sql: "1 = 1", relationship: many_to_one}
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - {name: region, sql: region, type: string}
      - {name: entitled_products, sql: "%s", type: number}
      - {name: layout_entitled, sql: "{layout.label} || CAST({entitled_products} AS STRING)", type: string}
    measures:
      - {name: sessions, sql: sessions, type: sum}
      - name: layout_entitlements
        sql: "CASE WHEN {layout.idx} = 1 THEN {entitled_products} END"
        type: sum
  - name: layout
    sql_table: main.sales.layout
    dimensions:
      - {name: idx, sql: idx, type: number, primary_key: true}
      - {name: label, sql: label, type: string}
views:
  - name: probe
    cubes:
      - {join_path: metrics, includes: [%s]}
      - {join_path: metrics.layout, includes: [label]}
"""


@pytest.mark.parametrize(
    ("includes", "dimensions", "source"),
    [
        (
            "region, sessions, entitled_products, layout_entitled, layout_entitlements",
            {"region": "source.region", "entitled_products": "source.__cube_dmv_column_0__"},
            "SELECT *, (SELECT COUNT(*) FROM VALUES (10, 3), (20, 3), (10, 1) AS e(account_key, "
            "product_key) WHERE e.account_key = `metrics`.account_key) AS __cube_dmv_column_0__ "
            "FROM main.sales.metrics AS `metrics`",
        ),
        (
            "region, sessions, layout_entitled, layout_entitlements",
            {"region": "source.region"},
            "main.sales.metrics",
        ),
    ],
    ids=["computed dimension kept", "computed dimension read only by withheld members"],
)
def test_withheld_members_that_read_a_computed_dimension_leave_only_the_kept_ones(
    includes, dimensions, source
):
    result = convert_cube_view_to_databricks_metric_view(
        {"model.yml": _WITHHOLDING_MODEL % (_SUBQUERY, includes)}, "probe", strict_members=False
    )
    metric_view = yaml.safe_load(result.metric_view_yaml)

    assert metric_view["source"] == source
    assert "joins" not in metric_view
    assert _expressions(metric_view) == dimensions
    assert _expressions(metric_view, "measures") == {"sessions": "SUM(source.sessions)"}
    assert sorted(item.element for item in result.issues if item.origin == "bridge") == [
        "layout.label",
        "metrics.layout_entitled",
        "metrics.layout_entitlements",
    ]


_ALIAS_MODEL = """
cubes:
  - name: %s
    sql_table: main.sales.orders
%s
    joins:
      - {name: users, sql: "{CUBE}.user_id = {users}.id", relationship: many_to_one}
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
      - name: item_count
        sql: "(SELECT COUNT(*) FROM main.sales.order_items i WHERE i.order_id = {CUBE}.id%s)"
        type: number
  - name: users
    sql_table: main.sales.users
    sql_alias: u
    dimensions:
      - {name: id, sql: id, type: number, primary_key: true}
views:
  - name: probe
    cubes:
      - {join_path: %s, includes: [item_count]}
      - {join_path: %s.users, includes: [id]}
"""


@pytest.mark.parametrize(
    ("cube", "sql_alias", "alias"),
    [
        ("orders", "", "`orders`"),
        ("orders", "    sql_alias: o", "`o`"),
        ("lineItems", "", "`line_items`"),
        ("_orders", "", "`orders`"),
        ("_Orders", "", "`_orders`"),
    ],
)
def test_the_source_aliases_the_table_as_cube_does(cube, sql_alias, alias):
    # Cube aliases a cube's table, and fills {CUBE}, with inflection.underscore(sql_alias || name),
    # which drops one leading underscore after marking each capital.
    model = _ALIAS_MODEL % (cube, sql_alias, "", cube, cube)

    metric_view = _convert(model)

    assert metric_view["source"] == (
        "SELECT *, (SELECT COUNT(*) FROM main.sales.order_items i WHERE i.order_id = "
        f"{alias}.id) AS __cube_dmv_column_0__ FROM main.sales.orders AS {alias}"
    )


@pytest.mark.parametrize("qualifier", ["u", "users"])
def test_a_column_qualified_by_another_cube_s_alias_or_name_stays_refused(qualifier):
    model = _ALIAS_MODEL % ("orders", "", f" AND i.user_id = {qualifier}.id", "orders", "orders")

    with pytest.raises(ConversionError, match="cannot qualify safely"):
        _convert(model)
