import json
from pathlib import Path
from collections import Counter
import sys


NON_FOL_TOKENS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "group",
    "having",
    "order",
    "limit",
    "offset",
    "over",
    "rank",
    "dense_rank",
    "row_number",
    "like",
    "between",
}


def normalize_tokens(query_tokens):
    """
    Convert SQL tokens to lowercase strings.
    """
    return [
        str(token).strip().lower()
        for token in query_tokens
    ]


def count_token_sequence(tokens, sequence):
    """
    Count exact consecutive token sequences.

    Examples:
        ["not", "in"]
        ["not", "exists"]
        ["group", "by"]
    """
    count = 0
    sequence_length = len(sequence)

    for index in range(len(tokens) - sequence_length + 1):
        if tokens[index:index + sequence_length] == sequence:
            count += 1

    return count


def is_fol_convertible(query_tokens):
    """
    Return True if the query does not contain any excluded feature.
    """
    tokens = normalize_tokens(query_tokens)

    return not any(
        token in NON_FOL_TOKENS
        for token in tokens
    )


def count_from_tables(tokens):
    """
    Heuristically count tables appearing in the outer FROM clause.

    This detects:
        FROM table
        FROM table1 JOIN table2
        FROM table1, table2

    It only analyzes the outer query level.
    """
    if "from" not in tokens:
        return 0

    from_index = tokens.index("from")
    table_count = 0
    depth = 0
    index = from_index + 1

    clause_boundaries = {
        "where",
        "group",
        "having",
        "order",
        "limit",
        "union",
        "intersect",
        "except"
    }

    expecting_table = True

    while index < len(tokens):
        token = tokens[index]

        if token == "(":
            depth += 1

        elif token == ")":
            if depth == 0:
                break

            depth -= 1

        # Stop at the next outer-level clause.
        if depth == 0 and token in clause_boundaries:
            break

        if depth == 0:
            if expecting_table:
                # Do not count SQL keywords as tables.
                if token not in {
                    ",",
                    "join",
                    "inner",
                    "left",
                    "right",
                    "full",
                    "outer",
                    "cross",
                    "natural",
                    "on",
                    "as"
                }:
                    table_count += 1
                    expecting_table = False

            if token == "," or token == "join":
                expecting_table = True

        index += 1

    return table_count


def get_query_structure(query_tokens):
    """
    Classify a query into a simple relational structure.

    Categories:
        Select-Project
        Select-Project-Join
        Complex

    Select-Project:
        One table, no subquery, no set operator, no aggregation.

    Select-Project-Join:
        Multiple tables or JOIN, no subquery and no set operator.

    Complex:
        Contains a subquery, EXISTS, IN, EXCEPT, INTERSECT,
        or other non-simple logical structure.
    """
    tokens = normalize_tokens(query_tokens)

    subquery_count = max(0, tokens.count("select") - 1)

    has_set_operation = any(
        token in tokens
        for token in {
            "union",
            "except",
            "intersect"
        }
    )

    has_subquery_operator = any(
        token in tokens
        for token in {
            "exists",
            "in"
        }
    )

    explicit_join_count = tokens.count("join")
    outer_table_count = count_from_tables(tokens)

    has_join = (
        explicit_join_count > 0
        or outer_table_count > 1
    )

    is_simple_structure = (
        subquery_count == 0
        and not has_set_operation
        and not has_subquery_operator
    )

    if is_simple_structure and not has_join:
        query_structure = "Select-Project"
        is_select_project = True
        is_select_project_join = False

    elif is_simple_structure and has_join:
        query_structure = "Select-Project-Join"
        is_select_project = False
        is_select_project_join = True

    else:
        query_structure = "Complex"
        is_select_project = False
        is_select_project_join = False

    return {
        "query_structure": query_structure,
        "is_select_project": is_select_project,
        "is_select_project_join": is_select_project_join,
        "outer_table_count": outer_table_count,
        "has_join": has_join,
        "explicit_join_count": explicit_join_count
    }


def get_analysis(query_tokens):
    """
    Analyze SQL features and estimate the difficulty of converting
    the SQL query into FOL.

    AND/OR scoring rule:
        - AND count > 1: add 1 point
        - OR count > 1: add 1 point
        - Do not add the full occurrence count
    """
    tokens = normalize_tokens(query_tokens)

    # ---------------------------------------------------------
    # Query structure
    # ---------------------------------------------------------

    structure = get_query_structure(tokens)

    # ---------------------------------------------------------
    # SQL feature counts
    # ---------------------------------------------------------

    subquery_count = max(
        0,
        tokens.count("select") - 1
    )

    not_exists_count = count_token_sequence(
        tokens,
        ["not", "exists"]
    )

    not_in_count = count_token_sequence(
        tokens,
        ["not", "in"]
    )

    # Count EXISTS without double-counting NOT EXISTS.
    exists_count = max(
        0,
        tokens.count("exists") - not_exists_count
    )

    # Count IN without double-counting NOT IN.
    in_count = max(
        0,
        tokens.count("in") - not_in_count
    )

    except_count = tokens.count("except")
    intersect_count = tokens.count("intersect")

    explicit_join_count = structure["explicit_join_count"]
    outer_table_count = structure["outer_table_count"]

    # Include explicit JOINs and comma-based implicit joins.
    join_count = max(
        explicit_join_count,
        max(0, outer_table_count - 1)
    )

    # Count logical connectives.
    and_count = tokens.count("and")
    or_count = tokens.count("or")

    # ---------------------------------------------------------
    # Boolean feature labels
    # ---------------------------------------------------------

    has_subquery = subquery_count > 0
    has_exists = exists_count > 0
    has_not_exists = not_exists_count > 0
    has_in = in_count > 0
    has_not_in = not_in_count > 0
    has_except = except_count > 0
    has_intersect = intersect_count > 0
    has_double_not_exists = not_exists_count >= 2

    # Token-based heuristic, not exact correlation detection.
    has_probable_correlated_subquery = (
        has_subquery
        and (
            has_exists
            or has_not_exists
        )
    )

    has_set_containment_style = any([
        has_exists,
        has_not_exists,
        has_in,
        has_not_in,
        has_except,
        has_intersect,
        has_double_not_exists
    ])

    # ---------------------------------------------------------
    # Difficulty score
    # ---------------------------------------------------------

    difficulty_score = 1

    # Add one point for each detected join.
    difficulty_score += join_count

    # Each subquery introduces a new logical scope.
    difficulty_score += subquery_count * 2

    # Add only one point if AND occurs more than once.
    if and_count >= 1:
        difficulty_score += 1

    # Add only one point if OR occurs more than once.
    if or_count >= 1:
        difficulty_score += 1

    # Quantification and membership constructs.
    difficulty_score += exists_count * 2
    difficulty_score += not_exists_count * 3
    difficulty_score += in_count
    difficulty_score += not_in_count * 2

    # Set operations.
    difficulty_score += except_count * 3
    difficulty_score += intersect_count * 2

    # Probable outer-variable dependency.
    if has_probable_correlated_subquery:
        difficulty_score += 4

    # Double NOT EXISTS often represents relational division.
    if has_double_not_exists:
        difficulty_score += 5

    # Additional penalty when multiple subqueries are present.
    if subquery_count > 1:
        difficulty_score += 2

    # ---------------------------------------------------------
    # Difficulty level
    # ---------------------------------------------------------

    if difficulty_score <= 2:
        difficulty_level = "Easy"

    elif difficulty_score <= 5:
        difficulty_level = "Medium"

    elif difficulty_score <= 9:
        difficulty_level = "Hard"

    else:
        difficulty_level = "Very Hard"

    # ---------------------------------------------------------
    # Matched features
    # ---------------------------------------------------------

    matched_features = []

    if structure["is_select_project"]:
        matched_features.append("select_project")

    if structure["is_select_project_join"]:
        matched_features.append("select_project_join")

    if has_subquery:
        matched_features.append("subquery")

    if has_probable_correlated_subquery:
        matched_features.append(
            "probable_correlated_subquery"
        )

    if has_exists:
        matched_features.append("exists")

    if has_not_exists:
        matched_features.append("not_exists")

    if has_in:
        matched_features.append("in")

    if has_not_in:
        matched_features.append("not_in")

    if has_except:
        matched_features.append("except")

    if has_intersect:
        matched_features.append("intersect")

    if has_double_not_exists:
        matched_features.append("double_not_exists")

    if has_set_containment_style:
        matched_features.append("set_containment_style")

    if and_count > 1:
        matched_features.append("multiple_and")

    if or_count > 1:
        matched_features.append("multiple_or")

    return {
        # Query structure
        "query_structure": structure["query_structure"],
        "is_select_project": structure["is_select_project"],
        "is_select_project_join":
            structure["is_select_project_join"],
        "outer_table_count": outer_table_count,
        "has_join": structure["has_join"],
        "join_count": join_count,

        # Subqueries
        "has_subquery": has_subquery,
        "subquery_count": subquery_count,
        "has_probable_correlated_subquery":
            has_probable_correlated_subquery,

        # Logical connectives
        "and_count": and_count,
        "or_count": or_count,
        "has_multiple_and": and_count > 1,
        "has_multiple_or": or_count > 1,

        # SQL operators
        "has_exists": has_exists,
        "exists_count": exists_count,

        "has_not_exists": has_not_exists,
        "not_exists_count": not_exists_count,

        "has_in": has_in,
        "in_count": in_count,

        "has_not_in": has_not_in,
        "not_in_count": not_in_count,

        "has_except": has_except,
        "except_count": except_count,

        "has_intersect": has_intersect,
        "intersect_count": intersect_count,

        "has_double_not_exists": has_double_not_exists,
        "has_set_containment_style":
            has_set_containment_style,

        # Summary
        "matched_features": matched_features,
        "difficulty_score": difficulty_score,
        "difficulty_level": difficulty_level
    }


def create_empty_feature_counts():
    """
    Create an empty feature-count dictionary.
    """
    return {
        "queries_with_select_project": 0,
        "queries_with_select_project_join": 0,
        "queries_with_complex_structure": 0,

        "queries_with_in": 0,
        "queries_with_not_in": 0,
        "queries_with_exists": 0,
        "queries_with_not_exists": 0,
        "queries_with_except": 0,
        "queries_with_intersect": 0,

        "queries_with_subquery": 0,

        "queries_with_probable_correlated_subquery": 0,

        "queries_with_double_not_exists": 0,

        "queries_with_set_containment_style": 0
    }


def create_empty_operator_counts():
    """
    Create an empty operator-occurrence dictionary.
    """
    return {
        "total_in_occurrences": 0,
        "total_not_in_occurrences": 0,
        "total_exists_occurrences": 0,
        "total_not_exists_occurrences": 0,
        "total_except_occurrences": 0,
        "total_intersect_occurrences": 0
    }


def create_empty_difficulty_counts():
    """
    Create an empty difficulty-level dictionary.
    """
    return {
        "Easy": 0,
        "Medium": 0,
        "Hard": 0,
        "Very Hard": 0
    }


def update_summary_counts(
    analysis,
    feature_counts,
    operator_counts,
    difficulty_counts,
    score_distribution
):
    """
    Update combined or per-file summary statistics.
    """

    # ---------------------------------------------------------
    # Query structure counts
    # ---------------------------------------------------------

    if analysis["is_select_project"]:
        feature_counts[
            "queries_with_select_project"
        ] += 1

    elif analysis["is_select_project_join"]:
        feature_counts[
            "queries_with_select_project_join"
        ] += 1

    else:
        feature_counts[
            "queries_with_complex_structure"
        ] += 1

    # ---------------------------------------------------------
    # Feature counts
    # ---------------------------------------------------------

    if analysis["has_in"]:
        feature_counts["queries_with_in"] += 1

    if analysis["has_not_in"]:
        feature_counts["queries_with_not_in"] += 1

    if analysis["has_exists"]:
        feature_counts["queries_with_exists"] += 1

    if analysis["has_not_exists"]:
        feature_counts["queries_with_not_exists"] += 1

    if analysis["has_except"]:
        feature_counts["queries_with_except"] += 1

    if analysis["has_intersect"]:
        feature_counts["queries_with_intersect"] += 1

    if analysis["has_subquery"]:
        feature_counts["queries_with_subquery"] += 1

    if analysis["has_probable_correlated_subquery"]:
        feature_counts[
            "queries_with_probable_correlated_subquery"
        ] += 1

    if analysis["has_double_not_exists"]:
        feature_counts[
            "queries_with_double_not_exists"
        ] += 1

    if analysis["has_set_containment_style"]:
        feature_counts[
            "queries_with_set_containment_style"
        ] += 1

    # ---------------------------------------------------------
    # Operator occurrence counts
    # ---------------------------------------------------------

    operator_counts["total_in_occurrences"] += (
        analysis["in_count"]
    )

    operator_counts["total_not_in_occurrences"] += (
        analysis["not_in_count"]
    )

    operator_counts["total_exists_occurrences"] += (
        analysis["exists_count"]
    )

    operator_counts["total_not_exists_occurrences"] += (
        analysis["not_exists_count"]
    )

    operator_counts["total_except_occurrences"] += (
        analysis["except_count"]
    )

    operator_counts["total_intersect_occurrences"] += (
        analysis["intersect_count"]
    )

    # ---------------------------------------------------------
    # Difficulty-level distribution
    # ---------------------------------------------------------

    difficulty_level = analysis["difficulty_level"]
    difficulty_counts[difficulty_level] += 1

    # ---------------------------------------------------------
    # Exact score-wise distribution
    # ---------------------------------------------------------

    difficulty_score = analysis["difficulty_score"]
    score_distribution[difficulty_score] += 1


def process_spider_files(input_files, output_file):
    """
    Process multiple Spider JSON files and write one combined
    JSON analysis file.
    """

    combined_queries = []

    combined_feature_counts = create_empty_feature_counts()
    combined_operator_counts = create_empty_operator_counts()
    combined_difficulty_counts = create_empty_difficulty_counts()

    # Counter produces a score-wise distribution.
    combined_score_distribution = Counter()

    per_file_summary = {}

    total_original_queries = 0
    total_removed_queries = 0

    for input_file in input_files:
        input_path = Path(input_file)
        source_file = input_path.name

        print(f"Processing: {source_file}")

        with input_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        file_feature_counts = create_empty_feature_counts()
        file_operator_counts = create_empty_operator_counts()
        file_difficulty_counts = create_empty_difficulty_counts()
        file_score_distribution = Counter()

        file_retained_count = 0
        file_removed_count = 0

        total_original_queries += len(data)

        for source_index, example in enumerate(data):
            tokens = example.get(
                "query_toks_no_value",
                []
            )

            # Fall back to query_toks when necessary.
            if not tokens:
                tokens = example.get(
                    "query_toks",
                    []
                )

            if not is_fol_convertible(tokens):
                file_removed_count += 1
                total_removed_queries += 1
                continue

            analysis = get_analysis(tokens)

            # Copy the original example before adding analysis.
            output_example = dict(example)

            output_example["fol_analysis"] = {
                "source_file": source_file,
                "source_index": source_index,
                "is_fol_convertible": True,
                **analysis
            }

            combined_queries.append(output_example)
            file_retained_count += 1

            # Update combined statistics.
            update_summary_counts(
                analysis,
                combined_feature_counts,
                combined_operator_counts,
                combined_difficulty_counts,
                combined_score_distribution
            )

            # Update per-file statistics.
            update_summary_counts(
                analysis,
                file_feature_counts,
                file_operator_counts,
                file_difficulty_counts,
                file_score_distribution
            )

        # Sort score distribution numerically.
        sorted_file_score_distribution = {
            str(score): file_score_distribution[score]
            for score in sorted(file_score_distribution)
        }

        per_file_summary[source_file] = {
            "original_query_count": len(data),

            "fol_convertible_query_count":
                file_retained_count,

            "removed_query_count":
                file_removed_count,

            "feature_counts":
                file_feature_counts,

            "operator_occurrences":
                file_operator_counts,

            "difficulty_counts":
                file_difficulty_counts,

            "score_distribution":
                sorted_file_score_distribution
        }

    # Sort all retained queries from easiest to most difficult.
    combined_queries.sort(
        key=lambda example: (
            example["fol_analysis"]["difficulty_score"],
            example["fol_analysis"]["source_file"],
            example["fol_analysis"]["source_index"]
        )
    )

    # JSON object keys are strings, so scores are converted to strings.
    sorted_combined_score_distribution = {
        str(score): combined_score_distribution[score]
        for score in sorted(combined_score_distribution)
    }

    output_data = {
        "summary": {
            "number_of_input_files": len(input_files),

            "input_files": [
                Path(file).name
                for file in input_files
            ],

            "original_query_count":
                total_original_queries,

            "fol_convertible_query_count":
                len(combined_queries),

            "removed_query_count":
                total_removed_queries,

            "feature_counts":
                combined_feature_counts,

            "operator_occurrences":
                combined_operator_counts,

            "difficulty_counts":
                combined_difficulty_counts,

            "score_distribution":
                sorted_combined_score_distribution,

            "per_file_summary":
                per_file_summary
        },

        "queries": combined_queries
    }

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            output_data,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("Combined Spider FOL analysis completed")
    print("=" * 65)

    print(f"Input files:       {len(input_files)}")
    print(f"Original queries:  {total_original_queries}")
    print(f"FOL subset:        {len(combined_queries)}")
    print(f"Removed:           {total_removed_queries}")
    print(f"Output file:       {output_file}")

    print("\nQuery structure counts:")

    print(
        "Select-Project: "
        f"{combined_feature_counts['queries_with_select_project']}"
    )

    print(
        "Select-Project-Join: "
        f"{combined_feature_counts['queries_with_select_project_join']}"
    )

    print(
        "Complex: "
        f"{combined_feature_counts['queries_with_complex_structure']}"
    )

    print("\nCombined operator feature counts:")

    operator_features = [
        "queries_with_in",
        "queries_with_not_in",
        "queries_with_exists",
        "queries_with_not_exists",
        "queries_with_except",
        "queries_with_intersect",
        "queries_with_subquery",
        "queries_with_probable_correlated_subquery",
        "queries_with_double_not_exists",
        "queries_with_set_containment_style"
    ]

    for feature_name in operator_features:
        print(
            f"{feature_name}: "
            f"{combined_feature_counts[feature_name]}"
        )

    print("\nDifficulty-level distribution:")

    for level, count in combined_difficulty_counts.items():
        print(f"{level}: {count}")

    print("\nScore-wise distribution:")

    for score in sorted(combined_score_distribution):
        print(
            f"Score {score}: "
            f"{combined_score_distribution[score]}"
        )


if __name__ == "__main__":
    # Resolve repository folders from this script's location so execution
    # does not depend on the terminal's current working directory.
    base_dir = Path(__file__).resolve().parent

    if len(sys.argv) == 1:
        input_files = [
            base_dir / "Input" / "train_spider.json",
            base_dir / "Input" / "train_others.json",
            base_dir / "Input" / "dev.json"
        ]
        output_file = base_dir / "Output" / "combined_spider_fol_analysis.json"
    elif len(sys.argv) >= 3:
        input_files = [Path(path) for path in sys.argv[1:-1]]
        output_file = Path(sys.argv[-1])
    else:
        raise SystemExit(
            "Usage: python sql_filtering_and_analysis.py "
            "[input_json ... output_json]"
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    process_spider_files(
        input_files=input_files,
        output_file=output_file
    )
