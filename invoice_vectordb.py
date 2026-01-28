# invoice_vectordb.py
from typing import List, Dict, Optional
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
import datetime

class InvoiceVectorStore:
    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.conn = psycopg2.connect(
            dbname="mydb",
            user="postgres",
            password="postgres",
            host="localhost",
            port=5432,
        )
        self.conn.autocommit = True
        self.cur = self.conn.cursor()
        register_vector(self.conn)
        print("Connecting to PostgreSQL + pgvector...")

        self.cur.execute("""
            CREATE TABLE IF NOT EXISTS invoice_chunks (
                id SERIAL PRIMARY KEY,
                chunk_id TEXT UNIQUE,
                text TEXT,
                embedding VECTOR(384),
                invoice_number TEXT,
                invoice_date DATE,
                period_start DATE,
                period_end DATE,
                service_category TEXT,
                service_name TEXT,
                billing_code TEXT,
                unit_type TEXT,
                product TEXT,
                currency TEXT,
                rate NUMERIC,
                quantity INTEGER,
                amount NUMERIC,
                client_name TEXT,
                stakeholder_name TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_embedding 
                ON invoice_chunks USING ivfflat (embedding vector_cosine_ops);
            CREATE INDEX IF NOT EXISTS idx_period_start ON invoice_chunks (period_start);            CREATE INDEX IF NOT EXISTS idx_period_end ON invoice_chunks (period_end);
            CREATE INDEX IF NOT EXISTS idx_amount ON invoice_chunks (amount);
            CREATE INDEX IF NOT EXISTS idx_client_name ON invoice_chunks (client_name);
            CREATE INDEX IF NOT EXISTS idx_stakeholder_name ON invoice_chunks (stakeholder_name);
            CREATE INDEX IF NOT EXISTS idx_invoice_number ON invoice_chunks (invoice_number);
        """)
        print("Table and indexes ready!\n")

    @staticmethod
    def date_to_ts(date_str: str) -> Optional[datetime.date]:
        if not date_str:
            return None
        try:
            return datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        except:
            return None

    def add_chunks(self, chunks: List[Dict]):
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        print(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True).tolist()

        inserted = 0
        for i, chunk in enumerate(chunks):
            chunk_id = chunk["chunk_id"]
            self.cur.execute("SELECT 1 FROM invoice_chunks WHERE chunk_id=%s", (chunk_id,))
            if self.cur.fetchone():
                continue

            meta = chunk["metadata"]
            self.cur.execute("""
                INSERT INTO invoice_chunks (
                    chunk_id, text, embedding, invoice_number, invoice_date,
                    period_start, period_end, service_category, service_name,
                    billing_code, unit_type, product, currency,
                    rate, quantity, amount, client_name, stakeholder_name
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                chunk_id,
                chunk["text"],
                embeddings[i],
                meta.get("invoice_number"),
                self.date_to_ts(meta.get("invoice_date")),
                self.date_to_ts(meta.get("period_start")),
                self.date_to_ts(meta.get("period_end")),
                meta.get("service_category"),
                meta.get("service_name"),
                meta.get("billing_code"),
                meta.get("unit_type"),
                meta.get("product"),
                meta.get("currency"),
                meta.get("rate"),
                meta.get("quantity"),
                meta.get("amount"),
                meta.get("client_name"),
                meta.get("stakeholder_name")
            ))
            inserted += 1
        print(f"Inserted {inserted} new chunks\n")

    def semantic_search(self, query: str, top_k: int = 5):
        embedding = self.model.encode(query).tolist()
        self.cur.execute("""
            SELECT *, embedding <=> %s::vector AS distance
            FROM invoice_chunks
            ORDER BY distance
            LIMIT %s
        """, (embedding, top_k))
        if not self.cur.description:
            return []
        colnames = [desc[0] for desc in self.cur.description]
        rows = self.cur.fetchall()
        return [{"text": dict(zip(colnames, row))["text"], "metadata": dict(zip(colnames, row))} for row in rows]