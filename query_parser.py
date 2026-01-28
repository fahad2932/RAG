from langchain_ollama import OllamaLLM
import re


class LLMQueryParser:
    def __init__(self, model_name: str = "llama-sqlcoder"):
        print("[DEBUG] Initializing LLMQueryParser — Defog Llama3 SQLCoder (Clean Python Prompt)")
        self.llm = OllamaLLM(
            model=model_name,
            temperature=0.0,
            num_predict=1024,
        )
        self.schema_ddl = """CREATE TABLE invoice_chunks (
            invoice_number TEXT,
            service_name TEXT,
            amount NUMERIC,
            rate NUMERIC,
            quantity NUMERIC,
            client_name TEXT,
            stakeholder_name TEXT,
            period_start DATE,
            period_end DATE,
            service_category TEXT,
            billing_code TEXT,
            product TEXT,
            unit_type TEXT
        );"""

    def parse(self, user_query: str, max_retries: int = 2) -> str:
        months = self._extract_months(user_query)
        processed_query = self._preprocess_placeholders(user_query)
        last_error = None

        for attempt in range(max_retries):
            try:
                sql = self._generate_sql(processed_query, months, last_error)
                is_valid, error_msg = self._validate_sql(sql)
                
                if is_valid:
                    print(f"[DEBUG] ✓ Valid SQL (attempt {attempt + 1}/{max_retries})")
                    print(f"[DEBUG] SQL generated:\n{sql}")
                    return sql
                else:
                    last_error = error_msg
                    print(f"[DEBUG] ✗ Attempt {attempt + 1} failed: {error_msg}")
            except Exception as e:
                last_error = f"Exception: {str(e)}"
                print(f"[DEBUG] ✗ Exception on attempt {attempt + 1}: {e}")

        raise ValueError(
            f"Failed to generate valid SQL after {max_retries} attempts. "
            f"Last error: {last_error}"
        )

    def _preprocess_placeholders(self, query: str) -> str:
        query = re.sub(r'\bX\s*%?\b', '20%', query, flags=re.IGNORECASE)
        query = re.sub(r'\bclient\s+X\b', 'all clients', query, flags=re.IGNORECASE)
        query = re.sub(r'\bservice\s+Y\b', 'all services', query, flags=re.IGNORECASE)
        return query

    def _generate_sql(self, user_query: str, months: int, error_feedback: str = None) -> str:
        # Full official-style prompt built entirely in Python
        prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Generate a PostgreSQL query to answer the following question: `{user_query}`

### Instructions
- Use PostgreSQL syntax only.
- Query only the invoice_chunks table — no joins are needed or allowed.
- If the user does not specify a time range, query all available data. Do NOT apply any date filter.
- For queries covering the last N months, ALWAYS use: period_start >= CURRENT_DATE - INTERVAL '{months} months'. Never use '1 year' or other time units.
- Always use DATE_TRUNC('month', period_start) when aggregating or comparing by month. Never group by raw period_start.
- In any CTE that groups by DATE_TRUNC('month', period_start), you may only ORDER BY the resulting month alias (e.g., "month").
- Never use window functions (LAG, LEAD, ROW_NUMBER, etc.) in WHERE, HAVING, or ON clauses. They are only allowed in SELECT and ORDER BY.
- Use STDDEV() for standard deviation (NOT STDEV)
- Window functions (LAG, STDDEV) cannot be used in WHERE/HAVING clauses - always use CTEs- Never mix aggregate functions (SUM, AVG, etc.) and window functions (LAG, MAX(...) OVER, etc.) in the same SELECT clause. Use separate CTEs for grouped totals and windowed values.
- Each CTE must be self-contained: table aliases (e.g., ic) must be defined in that CTE's FROM clause. Do not reference aliases from other CTEs unless explicitly joined.
- When using generate_series for monthly time series, always use '1 month'::interval — never '12 months' or other intervals.
- Never insert a closing parenthesis between an expression and "AS". Always write: expr AS alias_name.
- When using generate_series to create a monthly date series, always provide three arguments: generate_series(start, end, '1 month'::interval). Cast start and end to DATE if needed.
- For month-over-month growth or change, you MUST use a 2-CTE structure:
  1. First CTE: GROUP BY dimension and DATE_TRUNC('month', period_start), compute SUM(amount) as current_value.
  2. Second CTE: add LAG(current_value) OVER (PARTITION BY dimension ORDER BY month) as previous_value.
  3. Final SELECT: compute (current_value - previous_value) AS absolute_change and ((current_value - previous_value) / NULLIF(previous_value, 0)) * 100 AS percentage_change.
  4. Filter with WHERE previous_value IS NOT NULL.

- ALWAYS use this exact expression for percentage change — do not modify parentheses:
  ((current_value - previous_value) / NULLIF(previous_value, 0)) * 100 AS percentage_change
- When the user specifies a percentage threshold (e.g., 'greater than 50% increase'), you MUST filter using WHERE percentage_change > 50 — never use absolute_change or raw amount differences in the WHERE clause.
- When filtering by percentage growth, use the exact same expression as in the SELECT clause, including * 100. Do not omit * 100 in the WHERE clause.
- For a rolling N-month average of revenue, first aggregate by month and service (SUM(amount)), then apply the window function on the monthly totals — never on raw row amounts.

- For top-N queries:
  - GROUP BY the entity (e.g., service_name), ORDER BY metric DESC, LIMIT N.
  - If time-bounded, apply WHERE before GROUP BY.

- For "top N services by latest growth":
  - After computing monthly growth, use ROW_NUMBER() OVER (PARTITION BY service_name ORDER BY month DESC) AS rn.
  - Filter WHERE rn = 1 before final ranking.

- For queries with multiple summary metrics (e.g., total + top N), use separate CTEs and combine with CROSS JOIN.

- To find services appearing for the first time in the last N months:
  SELECT DISTINCT service_name FROM invoice_chunks ic
  WHERE period_start >= CURRENT_DATE - INTERVAL '{months} months'
    AND NOT EXISTS (
      SELECT 1 FROM invoice_chunks ic2 
      WHERE ic2.service_name = ic.service_name 
        AND ic2.period_start < CURRENT_DATE - INTERVAL '{months} months'
    );

- To find services appearing for the first time in the last N months:
  SELECT DISTINCT service_name FROM invoice_chunks ic
  WHERE period_start >= CURRENT_DATE - INTERVAL '{months} months'
    AND NOT EXISTS (
      SELECT 1 FROM invoice_chunks ic2
      WHERE ic2.service_name = ic.service_name
        AND ic2.period_start < CURRENT_DATE - INTERVAL '{months} months'
    );

-- Invoice sum vs total validation (CORRECT pattern)
WITH invoice_totals AS (
  SELECT invoice_number, SUM(amount) AS calculated_total
  FROM invoice_chunks
  GROUP BY invoice_number
)
SELECT it.invoice_number
FROM invoice_totals it
JOIN invoice_chunks ic ON it.invoice_number = ic.invoice_number
WHERE it.calculated_total <> ic.amount;

- When comparing two fixed periods (e.g., Q3 vs Q4 2025):
  - Use exact ISO bounds: Q3 = '2025-07-01' to '2025-09-30', Q4 = '2025-10-01' to '2025-12-31'.
  - Compute each metric in its own CTE, then CROSS JOIN.

- Never reference a column alias in WHERE or HAVING. Repeat the full expression or use a subquery.
- Every non-aggregate column in SELECT must appear in GROUP BY.
- Always place AS immediately after the expression: expr AS alias_name.

- "Invoice volume" ALWAYS means COUNT(DISTINCT invoice_number). Never use COUNT(*) or row count.
- "Average unit price" ALWAYS means AVG(rate). Never use AVG(rate * quantity) unless the query explicitly says "average revenue per line item".

- Always use the correct entity:
  - "client" refers to client_name
  - "service" refers to service_name
  - When the user names specific services (e.g., "Network Transactions"), ALWAYS filter by service_name — never by service_category.

- Match client names using LOWER(client_name) = LOWER('...') for case-insensitive comparison.

- When filtering by percentage growth (e.g., 'greater than 50% increase'), compute percentage_change in a CTE using ((current - previous) / NULLIF(previous, 0)) * 100, then filter in the final SELECT with WHERE percentage_change > 50.

- When the user asks for a single global metric (e.g., "total billed", "overall invoice count"), return exactly one row with no GROUP BY.

- For "services with unit price deviation greater than X% from category average":
  1. First CTE: SELECT service_category, AVG(rate) AS category_avg FROM invoice_chunks GROUP BY service_category.
  2. Join back to invoice_chunks on service_category.
  3. Compute per-service: ((rate - category_avg) / NULLIF(category_avg, 0)) * 100 AS percentage_deviation.
  4. Filter WHERE ABS(percentage_deviation) > X.
  5. Return service_name, service_category, rate, category_avg, percentage_deviation.

- "Network Transactions" = service_name NOT service_category — CRITICAL
- Percentage formula: ((current - previous) / NULLIF(previous, 0)) * 100 AS percentage_change — no extra parentheses before AS
- In CTEs: only reference columns from that CTE's SELECT list, never assume columns exist- For "top service % of spend": use MAX(service_spend) OVER (PARTITION BY client_name) instead of RANK()
- For "gap in billing": check month_active NOT IN last 2 months using DATE_TRUNC
- If any doubt about syntax, create SIMPLER query with fewer CTEs — simple always works
- **Last resort:** If previous attempt failed, generate basic GROUP BY query without window functions
- If the schema does not support the requested calculation, return 'I do not know'

DDL statements:
{self.schema_ddl}

Generate a valid PostgreSQL query that best answers the question `{user_query}`.<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
        
        if error_feedback:
            prompt += (
                f"\n-- PREVIOUS QUERY FAILED: {error_feedback}\n"
                "-- Fix the syntax, remove any invalid tables/columns, and return corrected SQL only.\n"
            )
        
        response = self.llm.invoke(prompt).strip()

        # Extract SQL from ```sql blocks
        sql_match = re.search(r'```sql\s*(.*?)\s*```', response, re.DOTALL | re.IGNORECASE)
        if sql_match:
            sql = sql_match.group(1).strip()
        else:
            # Fallback: take everything after "```sql"
            after_block = response.split("```sql", 1)[-1]
            sql = re.sub(r'```.*', '', after_block, flags=re.DOTALL).strip()

        # Normalize SQL
        sql = re.sub(r'\s+', ' ', sql).strip()
        sql = re.sub(
            r"INTERVAL\s+'?\d+\s*months?'?",
            f"INTERVAL '{months} months'",
            sql,
            flags=re.IGNORECASE
        )
        
        if not sql.endswith(';'):
            sql += ';'

        return sql

    def _validate_sql(self, sql: str) -> tuple[bool, str]:
        upper = sql.upper()
        
        if not upper.startswith(('SELECT ', 'WITH ')):
            return False, "SQL must start with SELECT or WITH"
        
        if 'FROM INVOICE_CHUNKS' not in upper:
            return False, "Must query FROM invoice_chunks"
        
        if not sql.endswith(';'):
            return False, "SQL must end with semicolon"
        
        return True, None

    def _extract_months(self, query: str) -> int:
        match = re.search(r'(\d+)\s*months?', query.lower())
        return int(match.group(1)) if match else 12