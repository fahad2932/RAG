# main.py
import os
import json
from invoice_rag import InvoiceRAGSystem

print("="*70)
print("INVOICE RAG SYSTEM - POSTGRESQL + PGVECTOR + Llama 3 (SQL from LLM + Hybrid)")
print("="*70)

# ← CHANGE THIS LINE ONLY
rag = InvoiceRAGSystem(mapping_file="allClientInvoices.json")
# ← OLD (remove): rag = InvoiceRAGSystem(company_name="archgini")

invoices_dir = "./invoices"
if os.path.exists(invoices_dir):
    for filename in os.listdir(invoices_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(invoices_dir, filename)
            print(f"\n[INFO] Loading invoice: {filename}")
            with open(filepath) as f:
                invoice_data = json.load(f)
            rag.add_invoice(invoice_data)
else:
    print(f"[WARNING] Directory '{invoices_dir}' not found. Skipping bulk ingest.")
    if os.path.exists("invoice_data.json"):
        with open("invoice_data.json") as f:
            invoice_data = json.load(f)
        rag.add_invoice(invoice_data)

queries = [    
    "Which clients show a greater than 50% increase in spend from one month to the next in the last 12 months? Include the months and percentage change.",
    "Give a short summary for the client \"Next Payments Pty Ltd\" including total billed amount, average unit price, and top 3 services by revenue.",
    "Show month-to-month revenue change (in $ and %) per service for the last 12 months.",
    "Show total invoice volume (unique invoice count) and total billed amount for the last 12 months.",
    "List the top 10 revenue-generating services across all invoices, ranked by total revenue.",
    "Which services have shown the highest month-over-month growth rate in the last 6 months? Show the top 5 with their latest growth %.",
    "What is the rolling 3-month average revenue per service for \"Network Transactions\" and \"Non Network Transactions\" over the last 12 months?",
    "Identify any services that appeared in invoices for the first time in the last 3 months.",
    "Compare total revenue and invoice volume between Q3 2025 (Jul-Sep) and Q4 2025 (Oct-Dec).",
    "Show the distribution of unit prices (average rate) by service category. Highlight any services with unit price deviation greater than 20% from their category average.",
    "Which clients had a standard deviation of monthly spend greater than 20% of their average monthly spend in the last 12 months?",
    "List the top 5 services with the steepest month-over-month revenue decline (by %) in the last 6 months, where the latest month’s revenue is below $1,000.",
    "Identify any invoices where the sum of line-item amounts does not match the total billed amount.",
    "Show the average monthly spend for clients who first appeared in Q3 2025, tracked over their first 3 months of activity.",
    "How many months in the last year had 'Monthly Minimum - Processing Service' billed, and what was the total amount? Compare this to months without it.",
    "Find all line items where the unit price (rate) is more than 3 standard deviations above the average rate for that service.",
    "For each client, calculate what % of their total spend comes from their top service. List clients where this exceeds 80%.",
    "Compare total revenue in December 2025 vs December 2024, and show the % change.",
    "What are the top 3 billing codes by total revenue in the last 12 months, and what % of overall revenue do they represent?",
    "Identify clients who had no invoices for at least 2 consecutive months but resumed billing in the last month."
]
for q in queries:
    results = rag.query(q)
    rag.analyze_results_with_llm(q, results)