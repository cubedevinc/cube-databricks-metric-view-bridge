# Copyright 2026 Cube Dev, Inc.
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0

"""Stable Cube-owned composition boundary for Metric View conversion."""

from __future__ import annotations

import dataclasses
import importlib
import re
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Literal

import yaml
from ossie import OSIDocument
from ossie_databricks._common import dump_yaml as dump_databricks_yaml
from ossie_databricks._common import load_yaml as load_databricks_yaml
from sqlglot import Dialect, exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from .refusal import REPORT_FIX, Refusal, RefusalCode, leave_out
from .view_projection import _convert_cube_view_to_ossie_with_provenance


@dataclasses.dataclass(frozen=True)
class BridgeIssue:
    """One converter diagnostic with origin preserved for caller policy.

    Origin ``bridge`` reports what ``strict_members=False`` left out: a member
    withheld, its ``code`` a ``WithheldCode``, or metadata dropped, as
    ``METADATA_DROPPED``.
    """

    origin: Literal["ossie_cube", "ossie_databricks", "bridge"]
    code: str
    message: str
    element: str | None = None


@dataclasses.dataclass(frozen=True)
class DatasetSourceResolution:
    """Physical source selected for one projected Cube dataset."""

    dataset: str
    data_source: str
    original_source: str
    resolved_source: str


@dataclasses.dataclass(frozen=True)
class ConversionResult:
    """Deterministic intermediate and final artifacts for one Cube view."""

    ossie_yaml: str
    metric_view_yaml: str
    source: str
    issues: tuple[BridgeIssue, ...]
    dataset_sources: tuple[DatasetSourceResolution, ...] = ()


_JOINED_COMPLEX_WARNING = re.compile(
    r"^\[field '([^']+)'\] complex expression on a joined table; "
    r"emitted as-is, verify qualification$"
)

# The pinned converter exposes diagnostics only through its private ``_warn``
# function, which normally delegates to Python's process-global warnings state.
# Route only those converter diagnostics into a call-local sink. Direct uses of
# the upstream converter, and every unrelated warning, continue through the
# original function unchanged.
_databricks_converter = importlib.import_module("ossie_databricks.ossie_to_metric_view")
convert_ossie_to_metric_view = _databricks_converter.convert_ossie_to_metric_view
_original_databricks_warn = _databricks_converter._warn
_converter_warning_sink: ContextVar[list[str] | None] = ContextVar(
    "cube_bridge_databricks_warning_sink",
    default=None,
)


def _route_databricks_warning(scope, message):
    sink = _converter_warning_sink.get()
    if sink is None:
        return _original_databricks_warn(scope, message)
    sink.append(f"[{scope}] {message}")
    return None


_databricks_converter._warn = _route_databricks_warning


def convert_cube_view_to_databricks_metric_view(
    files: dict[str, str],
    view: str,
    *,
    source: str | None = None,
    strict_fanout: bool = True,
    strict_multi_stage: bool = True,
    strict_members: bool = True,
    expected_data_source: str | None = None,
    default_catalog: str | None = None,
    default_schema: str | None = None,
    catalog_map: Mapping[str, str] | None = None,
) -> ConversionResult:
    """Convert one static Cube YAML view into Metric View YAML 1.1.

    The bridge deliberately exposes its normalized Ossie artifact as part of the
    result. Embedders can validate member preservation without importing private
    implementation details from either Apache Ossie converter.

    By default a selected member no Metric View can hold refuses the view. With
    ``strict_members=False`` the rest of the view converts, and each such member is
    reported as a ``bridge`` issue: withheld when it is a segment or sits behind a
    join a Metric View cannot hold, dropped when it is a hierarchy or a dimension's
    custom granularities.

    ``catalog_map`` renames the catalog of a table source, after ``default_catalog``
    completes it, and of every three-part table a SELECT/WITH source, a computed
    dimension or a measure reads: keys are source catalogs, matched ignoring case, and values the
    catalogs to publish instead. Each catalog is renamed once.
    """

    projected, resolved_source, cube_issues, provenance = (
        _convert_cube_view_to_ossie_with_provenance(
            files,
            view,
            source=source,
            strict_fanout=strict_fanout,
            metric_view=True,
            strict_multi_stage=strict_multi_stage,
            strict_members=strict_members,
        )
    )
    document = yaml.safe_load(projected)
    catalogs = _parse_catalog_map(catalog_map)
    dataset_sources = _resolve_dataset_sources(
        document,
        provenance.dataset_data_sources,
        expected_data_source=expected_data_source,
        default_catalog=default_catalog,
        default_schema=default_schema,
        catalog_map=catalogs,
    )
    _add_source_columns(document, provenance.source_columns, catalogs)
    normalized = OSIDocument.model_validate(document).to_osi_yaml()
    converter_input, converter_sources, source_datasets = _mask_converter_sources(normalized)

    caught: list[str] = []
    warning_token = _converter_warning_sink.set(caught)
    try:
        metric_view_yaml = convert_ossie_to_metric_view(
            converter_input,
            source=resolved_source,
        )
    finally:
        _converter_warning_sink.reset(warning_token)
    metric_view_yaml = _apply_join_conditions(
        metric_view_yaml,
        provenance.join_conditions,
        provenance.dataset_markers,
        source_datasets,
    )
    metric_view_yaml = _restore_converter_sources(metric_view_yaml, converter_sources)

    templated_fields = frozenset(name.casefold() for name in provenance.dimension_templates)
    metric_view_yaml, qualified_fields = _qualify_joined_computed_dimensions(
        normalized,
        metric_view_yaml,
        resolved_source,
        templated_fields,
    )
    metric_view_yaml = _apply_expression_templates(
        normalized,
        metric_view_yaml,
        resolved_source,
        {"measures": provenance.metric_templates, "dimensions": provenance.dimension_templates},
        provenance.dataset_markers,
    )
    metric_view_yaml = _order_shadowing_dimensions(metric_view_yaml)
    metric_view_yaml = _rename_expression_catalogs(metric_view_yaml, catalogs)
    _validate_public_surface(normalized, metric_view_yaml)
    unhandled_warnings = [
        message
        for message in caught
        if not _is_handled_joined_expression_warning(message, qualified_fields | templated_fields)
    ]
    unsafe_dimensions = [
        message for message in unhandled_warnings if _JOINED_COMPLEX_WARNING.fullmatch(message)
    ]
    if unsafe_dimensions:
        field = _JOINED_COMPLEX_WARNING.fullmatch(unsafe_dimensions[0]).group(1)
        raise Refusal(
            RefusalCode.MEMBER_SQL_UNSUPPORTED,
            f"dimension '{field}' reads a joined cube in an expression whose columns the "
            "bridge cannot qualify safely",
            f"Write each column in dimension '{field}' as {{CUBE}}.column or "
            "{cube}.column, or leave the dimension out of the view.",
        )
    qualified_datasets = {
        item.dataset for item in dataset_sources if item.original_source != item.resolved_source
    }
    qualified_elements = {f"cube '{name}'" for name in qualified_datasets}
    issues = (
        tuple(
            BridgeIssue(origin="bridge", code=code, message=reason, element=element)
            for code, element, reason in provenance.withheld
        )
        + tuple(
            BridgeIssue(origin="bridge", code="METADATA_DROPPED", message=message, element=element)
            for element, message in provenance.dropped
        )
        + tuple(
            BridgeIssue(
                origin="ossie_cube",
                code=item.issue_type.value,
                message=item.detail or str(item),
                element=item.element_name,
            )
            for item in cube_issues
            if not (
                item.issue_type.value == "SOURCE_NOT_FULLY_QUALIFIED"
                and item.element_name in qualified_elements
            )
        )
        + tuple(
            BridgeIssue(
                origin="ossie_databricks",
                code="DATABRICKS_CONVERTER_WARNING",
                message=message,
            )
            for message in unhandled_warnings
        )
    )
    return ConversionResult(
        ossie_yaml=normalized,
        metric_view_yaml=metric_view_yaml,
        source=resolved_source,
        issues=issues,
        dataset_sources=dataset_sources,
    )


def _resolve_dataset_sources(
    document: dict,
    data_sources: dict[str, str],
    *,
    expected_data_source: str | None,
    default_catalog: str | None,
    default_schema: str | None,
    catalog_map: Mapping[str, exp.Identifier],
) -> tuple[DatasetSourceResolution, ...]:
    """Validate Cube datasource ownership and qualify physical table sources."""

    if expected_data_source is not None and (
        not isinstance(expected_data_source, str) or not expected_data_source.strip()
    ):
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            "expected_data_source must be a non-empty string when provided",
            REPORT_FIX,
        )

    model = document["semantic_model"][0]
    resolutions = []
    for dataset in model.get("datasets") or []:
        dataset_name = dataset.get("name")
        data_source = data_sources.get(dataset_name)
        if not isinstance(dataset_name, str) or not isinstance(data_source, str):
            raise Refusal(
                RefusalCode.VIEW_PROJECTION_FAILED,
                "projected dataset provenance is incomplete",
                REPORT_FIX,
            )
        if expected_data_source is not None and data_source != expected_data_source:
            raise Refusal(
                RefusalCode.DATA_SOURCE_MISMATCH,
                f"dataset '{dataset_name}' uses Cube data source '{data_source}', "
                f"but publication requested data source '{expected_data_source}'",
                f"Set data_source: {expected_data_source} on cube '{dataset_name}', or publish "
                f"the view from data source '{data_source}'.",
            )

        original_source = dataset.get("source")
        if not isinstance(original_source, str) or not original_source.strip():
            raise Refusal(
                RefusalCode.SOURCE_UNSUPPORTED,
                f"Dataset '{dataset_name}': missing/empty 'source'",
                f"Give cube '{dataset_name}' a sql_table or a sql.",
            )
        original_source = original_source.strip()
        resolved_source = _qualify_table_source(
            original_source,
            dataset_name,
            default_catalog=default_catalog,
            default_schema=default_schema,
            catalog_map=catalog_map,
        )
        dataset["source"] = resolved_source
        resolutions.append(
            DatasetSourceResolution(
                dataset=dataset_name,
                data_source=data_source,
                original_source=original_source,
                resolved_source=resolved_source,
            )
        )
    return tuple(resolutions)


def _add_source_columns(
    document: dict,
    source_columns: dict[str, tuple[str, dict[str, str]]],
    catalog_map: Mapping[str, exp.Identifier],
) -> None:
    """Compute each dataset's source columns over its table, aliased as Cube aliases it."""

    for dataset in document["semantic_model"][0].get("datasets") or []:
        if dataset["name"] not in source_columns:
            continue
        alias, columns = source_columns[dataset["name"]]
        source = dataset["source"]
        relation = f"({source})" if re.match(r"(?i)(select|with)\b", source) else source
        owner = f"a computed dimension of cube '{dataset['name']}'"
        computed = ", ".join(
            f"{_rename_catalogs(sql, catalog_map, owner)} AS {column}"
            for column, sql in columns.items()
        )
        dataset["source"] = f"SELECT *, {computed} FROM {relation} AS {alias}"


def _qualify_table_source(
    source: str,
    dataset_name: str,
    *,
    default_catalog: str | None,
    default_schema: str | None,
    catalog_map: Mapping[str, exp.Identifier] | None = None,
) -> str:
    """Complete a static table identifier without guessing missing namespaces."""

    if re.match(r"(?i)(select|with)\b", source):
        return _rename_catalogs(source, catalog_map or {}, f"cube '{dataset_name}'")
    try:
        tokens = Dialect.get_or_raise("databricks").tokenize(source)
        table = parse_one(source, read="databricks", into=exp.Table)
    except SqlglotError as error:
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED,
            f"Dataset '{dataset_name}': source '{source}' is neither a static Databricks "
            "table identifier nor a SELECT/WITH subquery",
            f"Set sql_table on cube '{dataset_name}' to catalog.schema.table, or write its "
            "sql as a plain SELECT.",
        ) from error

    if (
        not tokens
        or tokens[0].token_type is TokenType.DOT
        or tokens[-1].token_type is TokenType.DOT
        or any(
            left.token_type is TokenType.DOT and right.token_type is TokenType.DOT
            for left, right in zip(tokens, tokens[1:], strict=False)
        )
    ):
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED,
            f"Dataset '{dataset_name}': source '{source}' contains an empty identifier part",
            f"Write sql_table on cube '{dataset_name}' as catalog.schema.table.",
        )

    parts = list(table.parts)
    if not 1 <= len(parts) <= 3 or not all(isinstance(part, exp.Identifier) for part in parts):
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED,
            f"Dataset '{dataset_name}': source '{source}' must contain one to three "
            "Databricks identifier parts",
            f"Write sql_table on cube '{dataset_name}' as catalog.schema.table.",
        )
    if not all(part.name.strip() for part in parts):
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED,
            f"Dataset '{dataset_name}': source '{source}' contains an empty identifier part",
            f"Write sql_table on cube '{dataset_name}' as catalog.schema.table.",
        )

    if len(parts) < 3:
        catalog = _parse_default_identifier(default_catalog, "default_catalog", dataset_name)
        if catalog is None:
            raise Refusal(
                RefusalCode.SOURCE_UNSUPPORTED,
                f"Dataset '{dataset_name}': source '{source}' is not catalog-qualified",
                f"Write sql_table on cube '{dataset_name}' as catalog.schema.table, or set a "
                "default catalog for its Databricks data source.",
            )
        if len(parts) == 1:
            schema = _parse_default_identifier(default_schema, "default_schema", dataset_name)
            if schema is None:
                raise Refusal(
                    RefusalCode.SOURCE_UNSUPPORTED,
                    f"Dataset '{dataset_name}': source '{source}' has no schema",
                    f"Write sql_table on cube '{dataset_name}' as catalog.schema.table.",
                )
            parts = [catalog, schema, *parts]
        else:
            parts = [catalog, *parts]

    parts[0] = (catalog_map or {}).get(parts[0].name.casefold(), parts[0])
    return ".".join(part.sql(dialect="databricks") for part in parts)


def _mask_converter_sources(ossie_yaml: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """Shield validated sources from the pinned converter's dot-splitting validator.

    Returns the masked model, {placeholder: source} and {placeholder: dataset}.
    """

    document = yaml.safe_load(ossie_yaml)
    model = document["semantic_model"][0]
    replacements = {}
    datasets = {}
    for index, dataset in enumerate(model.get("datasets") or []):
        source = dataset["source"]
        placeholder = f"__cube_bridge__.resolved.dataset_{index}"
        replacements[placeholder] = source
        datasets[placeholder] = dataset["name"]
        dataset["source"] = placeholder
    return OSIDocument.model_validate(document).to_osi_yaml(), replacements, datasets


def _apply_join_conditions(
    metric_view_yaml: str,
    join_conditions: dict[str, tuple[str, str, str]],
    dataset_markers: dict[str, str],
    source_datasets: dict[str, str],
) -> str:
    """Write each carried Cube join condition into the join the converter emitted.

    The converter emits such a join as ``using: [carrier]``. Its parent is the
    enclosing join, or ``source``, and either cube may sit on either side when a
    source override reorients the join, so each side is found by its dataset.
    Runs before the masked sources are restored, while they still name datasets.
    """

    if not join_conditions:
        return metric_view_yaml
    metric_view = load_databricks_yaml(metric_view_yaml)
    if not isinstance(metric_view, dict):
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            "Databricks converter returned a non-mapping Metric View",
            REPORT_FIX,
        )
    pending = set(join_conditions)

    def visit(joins, parent_alias, parent_dataset):
        for index, join in enumerate(joins or []):
            if not isinstance(join, dict):
                continue
            dataset = source_datasets.get(join.get("source"))
            using = join.get("using")
            carrier = using[0] if isinstance(using, list) and len(using) == 1 else None
            if carrier in join_conditions:
                own, target, template = join_conditions[carrier]
                aliases = {parent_dataset: (parent_alias,), dataset: (join["name"],)}
                if {own, target} != set(aliases):
                    raise Refusal(
                        RefusalCode.VIEW_PROJECTION_FAILED,
                        f"join '{own}' -> '{target}' was emitted between other datasets; "
                        "refusing publication",
                        REPORT_FIX,
                    )
                condition = _render_metric_template(
                    template,
                    {
                        dataset_markers[own].casefold(): aliases[own],
                        dataset_markers[target].casefold(): aliases[target],
                    },
                    f"join '{own}' -> '{target}'",
                )
                # `on` takes the place of `using`, so the join keeps its key order.
                joins[index] = join = {
                    ("on" if key == "using" else key): (condition if key == "using" else value)
                    for key, value in join.items()
                }
                pending.discard(carrier)
            visit(join.get("joins"), join.get("name"), dataset)

    visit(metric_view.get("joins"), "source", source_datasets.get(metric_view.get("source")))
    if pending:
        own, target, _ = join_conditions[min(pending)]
        raise Refusal(
            RefusalCode.VIEW_JOIN_NOT_REPRESENTABLE,
            f"Databricks converter dropped the join '{own}' -> '{target}', whose Cube "
            "condition it cannot express",
            f"Rewrite the sql of the join from '{own}' to '{target}' as a condition on columns "
            f"of the two cubes, or leave '{target}' out of the view.",
        )
    return dump_databricks_yaml(metric_view)


def _restore_converter_sources(metric_view_yaml: str, replacements: dict[str, str]) -> str:
    """Restore physical relations after the converter has built its join tree."""

    metric_view = load_databricks_yaml(metric_view_yaml)
    if not isinstance(metric_view, dict):
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            "Databricks converter returned a non-mapping Metric View",
            REPORT_FIX,
        )

    restored = set()

    def restore(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "source" and isinstance(item, str) and item in replacements:
                    value[key] = replacements[item]
                    restored.add(item)
                else:
                    restore(item)
        elif isinstance(value, list):
            for item in value:
                restore(item)

    restore(metric_view)
    remaining = set(replacements) - restored
    if remaining:
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            "Databricks converter did not preserve every projected dataset source",
            REPORT_FIX,
        )
    return dump_databricks_yaml(metric_view)


def _rename_catalogs(sql: str, catalog_map: Mapping[str, exp.Identifier], owner: str) -> str:
    """Rename the mapped catalog of each table ``sql`` reads, leaving every other byte as written.

    The parse only locates catalog identifiers: regenerating customer SQL rewrites
    what Databricks validated, so each renamed identifier is spliced into the text.
    """

    folded = sql.casefold()
    mentioned = [
        name for name in catalog_map if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", folded)
    ]
    if not mentioned:
        return sql
    unrenamable = Refusal(
        RefusalCode.SOURCE_UNSUPPORTED,
        f"catalog_map maps catalog '{mentioned[0]}', but the bridge cannot locate the tables "
        f"in the SQL of {owner} to rename it",
        f"Write each table in the SQL of {owner} as catalog.schema.table in a plain SELECT, "
        "or as schema.table to read the published catalog.",
    )
    try:
        statements = Dialect.get_or_raise("databricks").parse(sql)
    except SqlglotError as error:
        raise unrenamable from error

    splices = []
    for statement in filter(None, statements):
        # IDENTIFIER('lyft.s.t') names its table in a string the parse cannot rename.
        if any(call.name.casefold() == "identifier" for call in statement.find_all(exp.Anonymous)):
            raise unrenamable
        for table in statement.find_all(exp.Table):
            catalog = table.args.get("catalog")
            if not isinstance(catalog, exp.Identifier):
                continue
            target = catalog_map.get(catalog.name.casefold())
            if target is None:
                continue
            start, end = catalog.meta.get("start"), catalog.meta.get("end")
            if start is None or end is None or sql[start : end + 1] != catalog.sql("databricks"):
                raise unrenamable
            splices.append((start, end, target.sql("databricks")))
    for start, end, text in sorted(splices, reverse=True):
        sql = f"{sql[:start]}{text}{sql[end + 1 :]}"
    return sql


def _rename_expression_catalogs(
    metric_view_yaml: str, catalog_map: Mapping[str, exp.Identifier]
) -> str:
    """Rename mapped catalogs of the tables a measure or dimension subquery reads."""

    if not catalog_map:
        return metric_view_yaml
    metric_view = load_databricks_yaml(metric_view_yaml)
    for collection, kind in (("measures", "measure"), ("dimensions", "dimension")):
        for item in metric_view.get(collection) or []:
            if isinstance(item.get("expr"), str):
                item["expr"] = _rename_catalogs(
                    item["expr"], catalog_map, f"{kind} '{item['name']}'"
                )
    return dump_databricks_yaml(metric_view)


def _parse_catalog_map(
    catalog_map: Mapping[str, str] | None,
) -> dict[str, exp.Identifier]:
    """Parse each source catalog, case-folded, to the identifier that replaces it."""

    parsed = {}
    for key, value in (catalog_map or {}).items():
        source = _parse_catalog_map_identifier(key, f"catalog_map key '{key}'")
        target = _parse_catalog_map_identifier(value, f"catalog_map value '{value}'")
        folded = source.name.casefold()
        if folded in parsed:
            raise Refusal(
                RefusalCode.SOURCE_UNSUPPORTED,
                f"catalog_map lists catalog '{source.name}' more than once, ignoring case",
                f"Keep one catalog_map entry for catalog '{source.name}'.",
            )
        parsed[folded] = target
    return parsed


def _parse_catalog_map_identifier(value, option):
    fix = f"Set {option} to one Databricks identifier; quote dots that are part of its name."
    if not isinstance(value, str) or not value.strip():
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED, f"{option} must be a non-empty identifier", fix
        )
    try:
        parts = list(parse_one(value.strip(), read="databricks", into=exp.Table).parts)
    except SqlglotError as error:
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED, f"{option} is not a Databricks identifier", fix
        ) from error
    if len(parts) != 1 or not isinstance(parts[0], exp.Identifier) or not parts[0].name.strip():
        raise Refusal(RefusalCode.SOURCE_UNSUPPORTED, f"{option} is not one identifier", fix)
    return parts[0]


def _parse_default_identifier(value, option, dataset_name):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            f"{option} must be a non-empty Databricks identifier when provided",
            REPORT_FIX,
        )
    try:
        table = parse_one(value.strip(), read="databricks", into=exp.Table)
    except SqlglotError as error:
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED,
            f"Dataset '{dataset_name}': {option} '{value}' is not a valid Databricks identifier",
            f"Set {option} to one Databricks identifier, or write sql_table on cube "
            f"'{dataset_name}' as catalog.schema.table.",
        ) from error
    parts = list(table.parts)
    if len(parts) != 1 or not isinstance(parts[0], exp.Identifier) or not parts[0].name.strip():
        raise Refusal(
            RefusalCode.SOURCE_UNSUPPORTED,
            f"Dataset '{dataset_name}': {option} '{value}' must be exactly one identifier; "
            "quote dots that are part of its name",
            f"Set {option} to one Databricks identifier, or write sql_table on cube "
            f"'{dataset_name}' as catalog.schema.table.",
        )
    return parts[0]


def _qualify_joined_computed_dimensions(
    ossie_yaml: str,
    metric_view_yaml: str,
    source: str,
    templated_fields: frozenset[str],
) -> tuple[str, frozenset[str]]:
    """Finish a known gap in the pinned Ossie Databricks converter.

    Apache Ossie field expressions are dataset-scoped, while Metric View
    dimensions share one namespace. The pinned converter qualifies a single
    joined column but only warns for a computed expression. This adapter safely
    qualifies computed joined fields with the converter's deterministic join path
    and source fields with Databricks' reserved ``source`` alias.
    """

    document = yaml.safe_load(ossie_yaml)
    model = document["semantic_model"][0]
    metric_view = load_databricks_yaml(metric_view_yaml)
    if not isinstance(metric_view, dict):
        return metric_view_yaml, frozenset()

    qualifiers = _dataset_qualifiers(model, source)
    dimensions = {
        str(item.get("name", "")).casefold(): item
        for item in metric_view.get("dimensions") or []
        if isinstance(item, dict)
    }
    qualified: set[str] = set()
    changed = False
    for dataset in model.get("datasets") or []:
        dataset_name = dataset.get("name")
        is_source = dataset_name == source
        qualifier = "source" if is_source else qualifiers.get(dataset_name)
        if not qualifier:
            continue
        for field in dataset.get("fields") or []:
            field_name = field.get("name")
            if not isinstance(field_name, str) or field_name.casefold() in templated_fields:
                continue
            dimension = dimensions.get(field_name.casefold())
            if dimension is None or not isinstance(dimension.get("expr"), str):
                continue
            original_expression = _field_expression(field)
            if not is_source and _is_converter_qualified_column(original_expression):
                continue
            replacement = _qualify_bare_columns(original_expression, qualifier)
            if replacement is None:
                raise Refusal(
                    RefusalCode.MEMBER_SQL_UNSUPPORTED,
                    f"dimension '{field_name}' of cube '{dataset_name}' uses a subquery, a "
                    "lambda or SQL whose columns the bridge cannot qualify safely",
                    f"Compute dimension '{field_name}' in the sql of cube '{dataset_name}' and "
                    "read the result as a column, or leave the dimension out of the view.",
                )
            dimension["expr"] = replacement
            changed = True
            if not is_source:
                qualified.add(field_name.casefold())

    if not changed:
        return metric_view_yaml, frozenset()
    return dump_databricks_yaml(metric_view), frozenset(qualified)


def _field_expression(field: dict) -> str:
    expression = field.get("expression")
    if not isinstance(expression, dict):
        return ""
    for dialect in expression.get("dialects") or []:
        if isinstance(dialect, dict) and isinstance(dialect.get("expression"), str):
            return dialect["expression"]
    return ""


def _dataset_qualifiers(model: dict, source: str) -> dict[str, str]:
    datasets = [
        item.get("name")
        for item in model.get("datasets") or []
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    adjacency: dict[str, list[str]] = {name: [] for name in datasets}
    for relationship in model.get("relationships") or []:
        left = relationship.get("from")
        right = relationship.get("to")
        if left not in adjacency or right not in adjacency:
            continue
        adjacency[left].append(right)
        adjacency[right].append(left)

    if source not in adjacency:
        return {}
    paths: dict[str, tuple[str, ...]] = {source: ()}
    used_aliases = {"source"}
    used_normalized_aliases = {"source"}

    def visit(parent):
        for child in adjacency[parent]:
            if child in paths:
                continue
            base = child
            alias = base
            suffix = 2
            while alias in used_aliases:
                alias = f"{base}_{suffix}"
                suffix += 1
            normalized_alias = alias.casefold()
            if normalized_alias in used_normalized_aliases:
                raise Refusal(
                    RefusalCode.MEMBER_NAME_CONFLICT,
                    f"Databricks join alias '{alias}' collides case-insensitively with "
                    "another join alias or the reserved 'source' alias",
                    f"Rename the cube or join behind alias '{alias}' so it differs, ignoring case, "
                    "from the other joins and from 'source'.",
                )
            used_aliases.add(alias)
            used_normalized_aliases.add(normalized_alias)
            paths[child] = paths[parent] + (alias,)
            visit(child)

    visit(source)
    return {name: ".".join(path) for name, path in paths.items() if path}


def _apply_expression_templates(
    ossie_yaml: str,
    metric_view_yaml: str,
    source: str,
    templates: dict[str, dict[str, str]],
    dataset_markers: dict[str, str],
) -> str:
    """Render provenance-bearing measure and dimension templates against emitted join aliases."""

    document = yaml.safe_load(ossie_yaml)
    model = document["semantic_model"][0]
    qualifiers = _dataset_qualifiers(model, source)
    metric_view = load_databricks_yaml(metric_view_yaml)
    if not isinstance(metric_view, dict):
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            "Databricks converter returned a non-mapping Metric View",
            REPORT_FIX,
        )
    marker_paths = {}
    for dataset, marker in dataset_markers.items():
        if dataset == source:
            marker_paths[marker.casefold()] = ("source",)
        elif dataset in qualifiers:
            marker_paths[marker.casefold()] = tuple(qualifiers[dataset].split("."))
        else:
            raise Refusal(
                RefusalCode.VIEW_PROJECTION_FAILED,
                f"dataset '{dataset}' has no emitted Metric View join path from source '{source}'",
                REPORT_FIX,
            )

    corpus = "\n".join([metric_view_yaml, *templates["measures"].values()]).casefold()
    outer_prefix = "__cube_outer_"
    while outer_prefix in corpus:
        outer_prefix = "_" + outer_prefix
    outer_columns = {}
    one_to_many = _one_to_many_join_paths(metric_view.get("joins"))
    for collection, kind in (("measures", "measure"), ("dimensions", "dimension")):
        items = {
            str(item.get("name", "")).casefold(): item
            for item in metric_view.get(collection) or []
            if isinstance(item, dict)
        }
        for name, template in templates[collection].items():
            item = items.get(name.casefold())
            if item is None or not isinstance(item.get("expr"), str):
                raise Refusal(
                    RefusalCode.MEMBER_UNSUPPORTED,
                    f"Databricks converter dropped selected {kind} '{name}'; refusing publication",
                    leave_out(f"{kind} '{name}'"),
                )
            if collection == "dimensions":
                for marker, path in marker_paths.items():
                    if path in one_to_many and re.search(
                        rf"(?<![A-Za-z0-9_]){re.escape(marker)}(?![A-Za-z0-9_])",
                        template,
                        re.IGNORECASE,
                    ):
                        raise Refusal(
                            RefusalCode.VIEW_JOIN_NOT_REPRESENTABLE,
                            f"dimension '{name}' reads join '{'.'.join(path)}', which is "
                            "one-to-many; a Metric View dimension must have one value per "
                            "source row",
                            f"Leave dimension '{name}' out of the view, or publish it from a "
                            "view rooted at the cube that join reaches.",
                        )
            item["expr"] = _render_metric_template(
                template, marker_paths, f"{kind} '{name}'", outer_columns, outer_prefix
            )
            column = _unaggregated_column(item["expr"]) if collection == "measures" else None
            if column is not None:
                raise Refusal(
                    RefusalCode.MEMBER_SQL_UNSUPPORTED,
                    f"measure '{name}' reads {column} outside an aggregate, which Cube computes "
                    "only when that column is grouped by and a Metric View measure cannot read",
                    f"Move the condition on {column} inside the aggregate of measure '{name}', or "
                    "leave the measure out of the view.",
                )
    if outer_columns:
        columns = ", ".join(f"{column} AS {name}" for column, name in outer_columns.items())
        source_sql = str(metric_view["source"]).strip()
        if re.match(r"(?i)(select|with)\b", source_sql):
            source_sql = f"({source_sql}) AS {outer_prefix}source__"
        metric_view["source"] = f"SELECT *, {columns} FROM {source_sql}"
    return dump_databricks_yaml(metric_view)


def _order_shadowing_dimensions(metric_view_yaml):
    """Emit a dimension named like the source or a join after the dimensions that read it.

    A Metric View dimension can read the dimensions before it by name, and Databricks
    binds `source.col` in a later dimension to an earlier dimension named `source`
    rather than to the source, so the CREATE fails. A join's name does the same.
    """

    metric_view = load_databricks_yaml(metric_view_yaml)
    if not isinstance(metric_view, dict) or not isinstance(metric_view.get("dimensions"), list):
        return metric_view_yaml
    qualifiers = {"source", *(name.casefold() for name in _join_names(metric_view.get("joins")))}

    def shadows(item):
        return isinstance(item, dict) and str(item.get("name", "")).casefold() in qualifiers

    dimensions = metric_view["dimensions"]
    pending = [item for item in dimensions if shadows(item)]
    if not pending:
        return metric_view_yaml
    reads = {id(item): _qualifier_heads(item.get("expr")) for item in pending}
    ordered = [item for item in dimensions if not shadows(item)]
    while pending:
        # The first one no other pending dimension reads; its readers are already placed.
        ready = next(
            (
                item
                for item in pending
                if not any(
                    other is not item and str(item["name"]).casefold() in reads[id(other)]
                    for other in pending
                )
            ),
            None,
        )
        if ready is None:
            names = ", ".join(f"'{item['name']}'" for item in pending)
            raise Refusal(
                RefusalCode.MEMBER_NAME_CONFLICT,
                f"dimensions {names} each read another's name, which Databricks binds to that "
                "dimension in a Metric View whatever their order",
                "Give one of them another name in the view with an alias.",
            )
        ordered.append(ready)
        pending.remove(ready)
    metric_view["dimensions"] = ordered
    return dump_databricks_yaml(metric_view)


def _join_names(joins):
    for join in joins or []:
        if isinstance(join, dict):
            yield str(join.get("name", ""))
            yield from _join_names(join.get("joins"))


def _qualifier_heads(expression):
    """The first part of every qualified column ``expression`` reads, casefolded."""

    return {
        column.parts[0].name.casefold()
        for column in _parse_rendered(expression, "dimension").find_all(exp.Column)
        if len(column.parts) > 1
    }


def _parse_rendered(expression, kind):
    try:
        return parse_one(str(expression), read="databricks")
    except SqlglotError as error:
        raise Refusal(
            RefusalCode.MEMBER_SQL_UNSUPPORTED,
            f"{kind} expression cannot be safely parsed for publication: {error}",
            f"Rewrite the {kind} in SQL Databricks can parse, or leave it out of the view.",
        ) from error


# A column under one of these is aggregated, binds to a subquery's own FROM, or sits
# in a function sqlglot does not know, which may be an aggregate. sqlglot reads
# Databricks' `any(expr)` aggregate as `exp.Any`.
_AGGREGATING_SCOPES = (
    exp.AggFunc,
    exp.Any,
    exp.Filter,
    exp.WithinGroup,
    exp.Window,
    exp.Query,
    exp.Anonymous,
)


def _unaggregated_column(expression):
    """The first column a measure expression reads outside any aggregate, as SQL."""

    for column in _parse_rendered(expression, "measure").find_all(exp.Column):
        if column.find_ancestor(*_AGGREGATING_SCOPES) is None:
            return column.sql(dialect="databricks")
    return None


def _one_to_many_join_paths(joins, parent=(), under_one_to_many=False):
    """Alias paths of the joins Databricks reaches through a one-to-many join."""

    paths = set()
    for join in joins or []:
        if not isinstance(join, dict):
            continue
        path = parent + (str(join.get("name")),)
        one_to_many = under_one_to_many or join.get("cardinality") == "one_to_many"
        if one_to_many:
            paths.add(path)
        paths |= _one_to_many_join_paths(join.get("joins"), path, one_to_many)
    return paths


def _render_metric_template(expression, marker_paths, scope, outer_columns=None, outer_prefix=""):
    """Replace only provenance markers while preserving the original SQL text.

    ``outer_columns`` collects {source column SQL: unique name} for the source columns
    a subquery reads from the outer row; without it such a read is refused.
    """

    try:
        tokens = Dialect.get_or_raise("databricks").tokenize(expression)
        tree = parse_one(expression, read="databricks")
        if tree is None or any(token.token_type is TokenType.ARROW for token in tokens):
            raise Refusal(
                RefusalCode.MEMBER_SQL_UNSUPPORTED,
                f"{scope} contains nested SQL bindings whose dataset "
                "provenance cannot be safely rendered",
                f"Rewrite the SQL of {scope} without nested SQL references.",
            )
        edits = []
        for column in tree.find_all(exp.Column):
            target, parts = _complete_column_path(column)
            if column.find_ancestor(exp.Query) is not None:
                # A subquery's own columns bind to its FROM; only Cube references in
                # it carry a dataset marker.
                path = marker_paths.get(parts[0].name.casefold()) if len(parts) > 1 else None
                if path is None:
                    if any(
                        isinstance(part, exp.Identifier) and part.name.casefold() in marker_paths
                        for part in column.parts
                    ):
                        raise Refusal(
                            RefusalCode.MEMBER_SQL_UNSUPPORTED,
                            f"{scope} contains a column path that cannot be safely rendered",
                            f"Write each column in {scope} as {{cube}}.column.",
                        )
                    continue
                if path != ("source",) or outer_columns is None:
                    raise Refusal(
                        RefusalCode.MEMBER_SQL_UNSUPPORTED,
                        f"{scope} reads join '{'.'.join(path)}' inside a subquery, and a Metric "
                        "View subquery can read only the source row",
                        f"Read only columns of the view's root cube inside that subquery in "
                        f"{scope}.",
                    )
                # Databricks does not resolve `source.col` inside a subquery, and a bare
                # `col` would bind to the subquery's own table, so the outer column is
                # exposed on the source under a unique name.
                start, end = parts[1].meta.get("start"), parts[-1].meta.get("end")
                if not isinstance(start, int) or not isinstance(end, int):
                    raise Refusal(
                        RefusalCode.MEMBER_SQL_UNSUPPORTED,
                        f"{scope} contains a column whose source position cannot be determined",
                        f"Write each column in {scope} as {{cube}}.column.",
                    )
                name = outer_columns.setdefault(
                    expression[start : end + 1], f"{outer_prefix}{len(outer_columns)}__"
                )
                edits.append((parts[0].meta["start"], end + 1, name))
                continue
            if target is None or len(parts) < 2:
                raise Refusal(
                    RefusalCode.MEMBER_SQL_UNSUPPORTED,
                    f"{scope} contains a column path that cannot be safely rendered",
                    f"Write each column in {scope} as {{cube}}.column.",
                )
            path = marker_paths.get(parts[0].name.casefold())
            if path is None:
                raise Refusal(
                    RefusalCode.MEMBER_SQL_UNSUPPORTED,
                    f"{scope} contains an untracked physical column reference "
                    f"'{target.sql(dialect='databricks')}'; refusing publication",
                    f"Write that column in {scope} as {{cube}}.column for a cube the view reaches.",
                )
            start = parts[0].meta.get("start")
            next_start = parts[1].meta.get("start")
            if not isinstance(start, int) or not isinstance(next_start, int):
                raise Refusal(
                    RefusalCode.MEMBER_SQL_UNSUPPORTED,
                    f"{scope} contains a column whose source position cannot be determined",
                    f"Write each column in {scope} as {{cube}}.column.",
                )
            rendered_path = _render_identifier_path(path)
            edits.append((start, next_start, f"{rendered_path}." if rendered_path else ""))
        return _apply_text_edits(expression, edits)
    except SqlglotError as error:
        raise Refusal(
            RefusalCode.MEMBER_SQL_UNSUPPORTED,
            f"{scope} cannot be safely parsed for publication: {error}",
            f"Rewrite the SQL of {scope} in syntax Databricks can parse.",
        ) from error


def _validate_public_surface(ossie_yaml, metric_view_yaml):
    model = yaml.safe_load(ossie_yaml)["semantic_model"][0]
    metric_view = load_databricks_yaml(metric_view_yaml)
    if not isinstance(metric_view, dict):
        raise Refusal(
            RefusalCode.VIEW_PROJECTION_FAILED,
            "Databricks converter returned a non-mapping Metric View",
            REPORT_FIX,
        )

    expected_dimensions = [
        field["name"]
        for dataset in model.get("datasets") or []
        for field in dataset.get("fields") or []
    ]
    expected_measures = [metric["name"] for metric in model.get("metrics") or []]
    actual_dimensions = [item.get("name") for item in metric_view.get("dimensions") or []]
    actual_measures = [item.get("name") for item in metric_view.get("measures") or []]

    for kind, expected, actual in (
        ("dimension", expected_dimensions, actual_dimensions),
        ("measure", expected_measures, actual_measures),
    ):
        expected_normalized = {str(name).casefold() for name in expected}
        actual_normalized = {str(name).casefold() for name in actual}
        if expected_normalized != actual_normalized or len(expected) != len(actual):
            missing = sorted(expected_normalized - actual_normalized)
            unexpected = sorted(actual_normalized - expected_normalized)
            raise Refusal(
                RefusalCode.VIEW_PROJECTION_FAILED,
                f"Databricks conversion changed the selected public {kind} surface "
                f"(missing={missing}, unexpected={unexpected}); refusing publication",
                REPORT_FIX,
            )


def _qualify_bare_columns(
    expression: str,
    qualifier: str,
) -> str | None:
    """Prefix dataset-scoped columns without crossing a SQL binding scope.

    Subqueries and lambdas introduce names that do not belong to the field's
    dataset. Until the bridge performs full scope analysis, refusing those forms
    is safer than rewriting them and suppressing the upstream warning.
    """

    try:
        tokens = Dialect.get_or_raise("databricks").tokenize(expression)
        if any(token.token_type is TokenType.ARROW for token in tokens):
            return None
        tree = parse_one(expression, read="databricks")
        if tree is None or tree.find(exp.Query) is not None:
            return None
        prefix = tuple(part for part in qualifier.split(".") if part)
        if not prefix:
            return expression
        edits = []
        rendered_prefix = _render_identifier_path(prefix)
        for column in tree.find_all(exp.Column):
            _, parts = _complete_column_path(column)
            if not parts:
                return None
            start = parts[0].meta.get("start")
            if not isinstance(start, int):
                return None
            edits.append((start, start, f"{rendered_prefix}."))
        return _apply_text_edits(expression, edits)
    except SqlglotError:
        return None


def _complete_column_path(
    column: exp.Column,
) -> tuple[exp.Expression | None, tuple[exp.Identifier, ...]]:
    """Return the replaceable node and every identifier in a dotted path."""

    if not all(isinstance(part, exp.Identifier) for part in column.parts):
        return None, ()
    target: exp.Expression = column
    parts = list(column.parts)
    while isinstance(target.parent, exp.Dot) and target.parent.this is target:
        outer = target.parent.expression
        if not isinstance(outer, exp.Identifier):
            return None, ()
        parts.append(outer)
        target = target.parent
    return target, tuple(parts)


def _render_identifier_path(parts: tuple[str, ...]) -> str:
    return ".".join(exp.to_identifier(part).sql(dialect="databricks") for part in parts)


def _apply_text_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping source edits from right to left."""

    result = text
    for start, end, replacement in sorted(edits, reverse=True):
        result = result[:start] + replacement + result[end:]
    return result


def _is_converter_qualified_column(expression: str) -> bool:
    """Whether the pinned converter safely handles this joined expression itself."""

    try:
        tree = parse_one(expression, read="databricks")
        if not isinstance(tree, exp.Column):
            return False
        _, parts = _complete_column_path(tree)
        return len(parts) == 1 and not bool(parts[0].args.get("quoted"))
    except SqlglotError:
        return False


def _is_handled_joined_expression_warning(
    message: str,
    qualified_fields: frozenset[str],
) -> bool:
    match = _JOINED_COMPLEX_WARNING.fullmatch(message)
    return bool(match and match.group(1).casefold() in qualified_fields)
