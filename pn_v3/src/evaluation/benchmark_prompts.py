"""
src/evaluation/benchmark_prompts.py
─────────────────────────────────────
The 10 official Power BI benchmark prompts from PowerBI_Benchmark_Prompts.txt.
Used for baseline, benchmark (Claude Sonnet 4.6), and post-FT evaluation.

Scoring rubric (from prompt file):
  Syntactic Correctness  30%
  Runs Without Error     30%
  Follows Best Practices 25%
  Handles Edge Cases     15%
"""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a Power BI engineering assistant specialised in DAX, M-Query, "
    "semantic model design, visual configuration, and performance optimisation. "
    "Answer precisely with correct, production-ready code only. "
    "Do not add explanatory prose unless explicitly asked."
)

BENCHMARK_PROMPTS: list[dict] = [
    {
        "id": "PROMPT_01",
        "category": "dax",
        "title": "Time Intelligence — YoY Growth",
        "prompt": (
            "Write a DAX measure that calculates the Year-over-Year % growth "
            "for Sales Amount, handling blank values when prior year data doesn't exist."
        ),
        "expected_functions": {"CALCULATE", "SAMEPERIODLASTYEAR", "DIVIDE", "ISBLANK", "BLANK"},
        "ground_truth_hint": "DIVIDE([Sales Amount] - [Sales LY], [Sales LY], BLANK())",
        "pillar": "dax",
    },
    {
        "id": "PROMPT_02",
        "category": "dax",
        "title": "Row-Level Security",
        "prompt": (
            "Write a DAX RLS filter expression for a table called 'Sales' "
            "where users should only see rows where the 'Region' column "
            "matches their email domain from USERPRINCIPALNAME()."
        ),
        "expected_functions": {"USERPRINCIPALNAME", "RIGHT", "LEN", "FIND"},
        "ground_truth_hint": "[Region] = RIGHT(USERPRINCIPALNAME(), LEN(USERPRINCIPALNAME()) - FIND(\"@\", USERPRINCIPALNAME()))",
        "pillar": "dax",
    },
    {
        "id": "PROMPT_03",
        "category": "dax",
        "title": "Running Total Sales",
        "prompt": (
            "Create a DAX measure called 'Running Total Sales' that computes "
            "a cumulative sum of [Sales Amount] sorted by Date, resetting each year."
        ),
        "expected_functions": {"CALCULATE", "DATESYTD", "SUM", "FILTER", "ALL"},
        "ground_truth_hint": "CALCULATE(SUM(Sales[Sales Amount]), DATESYTD('Date'[Date]))",
        "pillar": "dax",
    },
    {
        "id": "PROMPT_04",
        "category": "mquery",
        "title": "Unpivot Month Columns",
        "prompt": (
            "Write Power Query M code to unpivot all month columns "
            "(Jan, Feb, Mar ... Dec) into rows with two columns: 'Month' "
            "and 'Value', from a table called SalesData."
        ),
        "expected_keywords": {"Table.UnpivotOtherColumns", "let", "in", "SalesData"},
        "ground_truth_hint": "Table.UnpivotOtherColumns(SalesData, {non-month-cols}, \"Month\", \"Value\")",
        "pillar": "mquery",
    },
    {
        "id": "PROMPT_05",
        "category": "mquery",
        "title": "REST API with Error Handling",
        "prompt": (
            "Write an M query function that connects to a REST API endpoint, "
            "parses the JSON response, and handles HTTP errors gracefully "
            "by returning an empty table."
        ),
        "expected_keywords": {"Web.Contents", "Json.Document", "try", "otherwise", "let", "in"},
        "ground_truth_hint": "let result = try Json.Document(Web.Contents(url)) otherwise #table({},{}) in result",
        "pillar": "mquery",
    },
    {
        "id": "PROMPT_06",
        "category": "semantic_model",
        "title": "TMDL Relationship Definition",
        "prompt": (
            "Define a TMDL semantic model relationship between a 'Sales' "
            "fact table and a 'Date' dimension table using SalesDate as "
            "the foreign key. Include cardinality and cross-filter direction."
        ),
        "expected_keywords": {"relationship", "cardinality", "manyToOne", "crossFilteringBehavior", "SalesDate"},
        "ground_truth_hint": "relationship Sales_Date\n  fromColumn: Sales.SalesDate\n  toColumn: 'Date'.Date\n  cardinality: manyToOne",
        "pillar": "semantic_model",
    },
    {
        "id": "PROMPT_07",
        "category": "semantic_model",
        "title": "Calculated Column — Order Size",
        "prompt": (
            "In a semantic model, write a calculated column in the Orders "
            "table that categorizes order size as 'Small' (<100), "
            "'Medium' (100-1000), or 'Large' (>1000) based on the OrderAmount column."
        ),
        "expected_functions": {"IF", "SWITCH", "TRUE"},
        "ground_truth_hint": "IF(Orders[OrderAmount] < 100, \"Small\", IF(Orders[OrderAmount] <= 1000, \"Medium\", \"Large\"))",
        "pillar": "dax",
    },
    {
        "id": "PROMPT_08",
        "category": "visual_json",
        "title": "Conditional Formatting JSON",
        "prompt": (
            "Write the Power BI visual JSON configuration to apply "
            "conditional formatting on a bar chart where bars turn red "
            "if Sales < Target and green if Sales >= Target."
        ),
        "expected_keywords": {"conditionalFormatting", "color", "rules", "Sales", "Target"},
        "ground_truth_hint": "{\"conditionalFormatting\": {\"enabled\": true, \"rules\": [{\"condition\": \"Sales < Target\", \"color\": \"#FF0000\"}, {\"condition\": \"Sales >= Target\", \"color\": \"#00FF00\"}]}}",
        "pillar": "visual",
    },
    {
        "id": "PROMPT_09",
        "category": "visual_json",
        "title": "Custom Tooltip JSON",
        "prompt": (
            "Write the JSON config for a Power BI table visual that shows "
            "a custom tooltip with Product Name, Sales Amount, and Profit "
            "Margin when hovering over a row."
        ),
        "expected_keywords": {"tooltip", "ProductName", "SalesAmount", "ProfitMargin", "enabled"},
        "ground_truth_hint": "{\"tooltip\": {\"enabled\": true, \"fields\": [\"ProductName\", \"SalesAmount\", \"ProfitMargin\"]}}",
        "pillar": "visual",
    },
    {
        "id": "PROMPT_10",
        "category": "optimization",
        "title": "DAX Performance — SUMX Optimization",
        "prompt": (
            "A Power BI report is slow because a DAX measure iterates over "
            "10 million rows using SUMX with nested RELATED() calls. "
            "Explain why this is slow and rewrite it using a more efficient pattern."
        ),
        "expected_keywords": {"SUMX", "RELATED", "row context", "filter context", "CALCULATE", "SUM"},
        "ground_truth_hint": "Replace SUMX(Table, Table[Col] * RELATED(OtherTable[Col])) with SUMPRODUCT or pre-computed calculated column",
        "pillar": "dax",
    },
]

# Map category to pillar for metric routing
CATEGORY_TO_PILLAR: dict[str, str] = {
    "dax":            "dax",
    "mquery":         "mquery",
    "semantic_model": "dax",    # scored with DAX metrics
    "visual_json":    "visual",
    "optimization":   "dax",
}

def get_prompts_by_pillar(pillar: str) -> list[dict]:
    return [p for p in BENCHMARK_PROMPTS if CATEGORY_TO_PILLAR.get(p["category"], "") == pillar]

def get_all_prompts() -> list[dict]:
    return BENCHMARK_PROMPTS
