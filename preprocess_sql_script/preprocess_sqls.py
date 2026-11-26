import json
import re
from pathlib import Path
import sys


CALCITE_RESERVED_IDENTIFIERS = {
    "year",
    "language",
    "matches",
    "date",
    "results",
    "result",
    "POSITION",
    "USER",
    "range",
    "member",
    "MATCH",
    "TIME",
    "CAST",
    "MONTH",
    "character",
    "Mar",
    "Dec",
    "Oct"

}


# Tokens that may legally appear after a table name but are not aliases.
SQL_CLAUSE_KEYWORDS = {
    "WHERE",
    "JOIN",
    "INNER",
    "LEFT",
    "RIGHT",
    "FULL",
    "CROSS",
    "NATURAL",
    "ON",
    "USING",
    "GROUP",
    "ORDER",
    "HAVING",
    "LIMIT",
    "OFFSET",
    "FETCH",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "WINDOW",
    "QUALIFY",
    "CONNECT",
    "START",
    "FOR",
    "RETURNING",
    "AS"
}


IDENTIFIER = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"[^"]+"|`[^`]+`|\[[^\]]+\])'

# Matches:
#   FROM singer AS T1
#   JOIN singer T2
#
# It also matches an unaliased table, but alias is None.
TABLE_REFERENCE_PATTERN = re.compile(
    rf"""
    \b(?P<clause>FROM|JOIN)
    \s+
    (?P<table>{IDENTIFIER}(?:\s*\.\s*{IDENTIFIER})?)
    (?:
        \s+AS\s+(?P<explicit_alias>{IDENTIFIER})
        |
        \s+(?P<implicit_alias>{IDENTIFIER})
    )?
    """,
    re.IGNORECASE | re.VERBOSE
)


def unquote_identifier(identifier):
    """Remove SQL identifier quotes for comparison and JSON mapping."""

    identifier = identifier.strip()

    if (
        len(identifier) >= 2
        and (
            identifier[0] == identifier[-1] == '"'
            or identifier[0] == identifier[-1] == "`"
            or identifier[0] == "[" and identifier[-1] == "]"
        )
    ):
        return identifier[1:-1]

    return identifier


def is_valid_alias(alias):
    """Return False when the captured token is a SQL clause keyword."""

    if alias is None:
        return False

    normalized_alias = unquote_identifier(alias).upper()
    return normalized_alias not in SQL_CLAUSE_KEYWORDS


def remove_trailing_semicolon(sql):
    """Remove one or more semicolons at the end of the query."""

    return re.sub(r";+\s*$", "", sql.strip())


def replace_not_equal(sql):
    """Replace != with the SQL-standard <> operator."""

    return sql.replace("!=", "<>")


def convert_double_quoted_string_constants(sql):
    """
    Convert double-quoted values to single-quoted string constants only when
    they appear directly after a comparison operator or LIKE.

    Examples:
        country = "France"     -> country = 'France'
        name LIKE "%Hey%"      -> name LIKE '%Hey%'

    Existing quoted identifiers such as T1."year" are left unchanged.
    """

    pattern = re.compile(
        r"""
        (?P<operator>
            <>|<=|>=|=|<
            |>
            |\bLIKE\b
            |\bNOT\s+LIKE\b
        )
        (?P<space>\s*)
        "(?P<value>(?:[^"]|"")*)"
        """,
        re.IGNORECASE | re.VERBOSE
    )

    def replacement(match):
        value = match.group("value").replace('""', '"')
        value = value.replace("'", "''")

        return (
            match.group("operator")
            + match.group("space")
            + "'"
            + value
            + "'"
        )

    return pattern.sub(replacement, sql)


def quote_reserved_identifiers(sql):
    """
    Quote selected Calcite-reserved identifiers.

    This implementation avoids changing:
      - text inside single-quoted strings
      - identifiers already enclosed in double quotes
    """

    parts = re.split(r"('(?:''|[^'])*')", sql)

    for index in range(0, len(parts), 2):
        sql_part = parts[index]

        for keyword in CALCITE_RESERVED_IDENTIFIERS:
            pattern = re.compile(
                rf'(?<![A-Za-z0-9_$"])'
                rf'{re.escape(keyword)}'
                rf'(?![A-Za-z0-9_$"])',
                re.IGNORECASE
            )

            sql_part = pattern.sub(
                lambda match: f'"{match.group(0)}"',
                sql_part
            )

        parts[index] = sql_part

    return "".join(parts)


def extract_alias_mapping(sql):
    """
    Extract only genuine table aliases.

    Example:
        FROM countries AS T1 JOIN CAR_MAKERS AS T2

    Returns:
        {
            "T1": "countries",
            "T2": "CAR_MAKERS"
        }
    """

    alias_mapping = {}

    for match in TABLE_REFERENCE_PATTERN.finditer(sql):
        table = match.group("table")
        alias = (
            match.group("explicit_alias")
            or match.group("implicit_alias")
        )

        if not is_valid_alias(alias):
            continue

        alias_mapping[unquote_identifier(alias)] = unquote_identifier(table)

    return alias_mapping


def replace_alias_column_references(sql, alias_mapping):
    """
    Replace alias.column references with table.column references.

    Example:
        T1.CountryName -> countries.CountryName
    """

    # Process longer aliases first to avoid partial replacement.
    sorted_aliases = sorted(
        alias_mapping.items(),
        key=lambda item: len(item[0]),
        reverse=True
    )

    for alias, table in sorted_aliases:
        pattern = re.compile(
            rf"""
            (?<![A-Za-z0-9_$])
            (?:"{re.escape(alias)}"|`{re.escape(alias)}`|
               \[{re.escape(alias)}\]|{re.escape(alias)})
            \s*\.
            """,
            re.IGNORECASE | re.VERBOSE
        )

        sql = pattern.sub(f"{table}.", sql)

    return sql


def remove_alias_declarations(sql, alias_mapping):
    """
    Remove only aliases present in the verified alias mapping.

    Examples:
        FROM countries AS T1 -> FROM countries
        JOIN singer T2       -> JOIN singer
    """

    if not alias_mapping:
        return sql

    def replacement(match):
        clause = match.group("clause")
        table = match.group("table")
        alias = (
            match.group("explicit_alias")
            or match.group("implicit_alias")
        )

        if not is_valid_alias(alias):
            return match.group(0)

        normalized_alias = unquote_identifier(alias)

        if normalized_alias not in alias_mapping:
            return match.group(0)

        return f"{clause} {table}"

    return TABLE_REFERENCE_PATTERN.sub(replacement, sql)


def preprocess_sql(sql):
    """
    Run the complete SQL preprocessing pipeline.

    Returns:
        {
            "SQL": original SQL,
            "PreprocessedSQL": SQL with aliases removed,
            "AliasMapping": alias-to-table mapping
        }
    """

    original_sql = sql
    

    processed_sql = remove_trailing_semicolon(sql)
    processed_sql = replace_not_equal(processed_sql)
    processed_sql = convert_double_quoted_string_constants(processed_sql)
    processed_sql = quote_reserved_identifiers(processed_sql)
    processed_sql = processed_sql.replace("DISTINCT" ,"")
    processed_sql = processed_sql.replace("distinct" ,"")

    alias_mapping = extract_alias_mapping(processed_sql)

    # processed_sql = replace_alias_column_references(
    #     processed_sql,
    #     alias_mapping
    # )

    # processed_sql = remove_alias_declarations(
    #     processed_sql,
    #     alias_mapping
    # )

    processed_sql = quote_reserved_identifiers(processed_sql)

    return {
        "SQL": original_sql,
        "PreprocessedSQL": processed_sql,
        "AliasMapping": alias_mapping
    }



if __name__ == "__main__":

    base_dir = Path(__file__).resolve().parent

    if len(sys.argv) == 1:
        input_file = base_dir / "Output" / "combined_spider_fol_analysis.json"
        output_file = base_dir / "Output" / "full_preprocessed_sqls_with_alias.json"
    elif len(sys.argv) == 3:
        input_file = Path(sys.argv[1])
        output_file = Path(sys.argv[2])
    else:
        raise SystemExit(
            "Usage: python preprocess_sqls.py [input_json output_json]"
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with input_file.open("r", encoding="utf-8") as file:
        test_data = json.load(file)

    res = []
    for query in test_data['queries']:
        curr_sql = query['query']
        curr_sql = preprocess_sql(curr_sql)
        curr_sql.update({
            "db_id":query["db_id"],
            "question":query["question"]
        })
        res.append(curr_sql)

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=4, ensure_ascii=False)
