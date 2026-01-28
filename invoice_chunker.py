# invoice_chunker.py
import re
from typing import List, Dict
import json
import os


class InvoiceChunker:
    """Convert invoice JSON into searchable chunks with client & stakeholder lookup"""

    def __init__(self, mapping_file: str = "allClientInvoices.json"):
        mapping_path = os.path.join(os.path.dirname(__file__), mapping_file)
        if not os.path.exists(mapping_path):
            raise FileNotFoundError(f"Mapping file not found: {mapping_path}")
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.mapping_data = json.load(f)

    def _normalize_date(self, date_str: str) -> str:
        if not date_str:
            return ""
        if re.match(r'\d{4}-\d{2}-\d{2}', date_str):
            return date_str
        if '/' in date_str:
            parts = date_str.split('/')
            if len(parts) == 3:
                month, day, year = parts
                return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
        return date_str

    def _get_client_and_stakeholder(self, invoice_number: str):
        """Lookup client and stakeholder (instance) from allClientInvoices.json"""
        stakeholders = self.mapping_data.get("getStakeholderInvoiceDetailsResponse", {}) \
                                        .get("stakeholders", [])
        for sh in stakeholders:
            client_name = sh.get("client") or "Next Payments Pty Ltd"
            for inv in sh.get("invoices", []):
                if str(inv.get("invoiceNumber")) == str(invoice_number):
                    stakeholder = inv.get("stakeHolderName") \
                                  or inv.get("stakeholderName") \
                                  or "Next Payments"
                    return client_name, stakeholder
        return "Next Payments Pty Ltd", "Next Payments Pty Ltd"

    def _normalize_field(self, value, key, default=0.0, cast=float):
        """
        Handles cases where a field can be:
        - list[dict]
        - int / float
        - None
        """
        if isinstance(value, list):
            if value and isinstance(value[0], dict):
                return cast(value[0].get(key, default))
            return cast(default)
        if isinstance(value, (int, float)):
            return cast(value)
        return cast(default)

    def chunk_invoice(self, invoice_json: Dict) -> List[Dict]:
        chunks = []

        invoice_num = str(invoice_json.get("invoiceNumber") or "")
        period_start = self._normalize_date(invoice_json.get("periodFrom") or "")
        period_end = self._normalize_date(invoice_json.get("periodTo") or "")
        invoice_date = self._normalize_date(invoice_json.get("invoiceDate") or "")
        currency = invoice_json.get("currency") or "USD"

        client_name, stakeholder_name = self._get_client_and_stakeholder(invoice_num)

        chunk_counter = 1
        service_categories = [
            ("processingServices", "Processing Services"),
            ("customerServices", "Customer Services"),
            ("otherServices", "Other Services"),
            ("clientProcessedAch", "Client Processed ACH"),
            ("initial3usersBundles", "Initial 3 Users Bundles")
        ]

        for json_key, category_name in service_categories:
            services = invoice_json.get(json_key) or []
            for service in services:
                desc = service.get("description", "Service")

                # Unit handling
                unit = service.get("unit")
                if isinstance(unit, list):
                    unit = unit[0].get("unit", "N/A") if unit and isinstance(unit[0], dict) else "N/A"
                if not unit:
                    unit = "N/A"

                # Robust numeric fields
                rate = self._normalize_field(service.get("rate"), "rate", 0.0, float)
                quantity = self._normalize_field(service.get("quantity"), "quantity", 0, int)
                amount = self._normalize_field(service.get("amountDue"), "amountDue", 0.0, float)

                text_parts = [
                    desc,
                    f"Billing code: {service.get('billingCode', 'N/A')}",
                    f"Product: {service.get('product', 'N/A')}",
                    f"Unit: {unit}",
                    f"Rate: ${rate:,.4f} per {unit.lower()}",
                    f"Quantity: {quantity:,} {unit.lower()}s",
                    f"Total amount: ${amount:,.2f}",
                    f"Category: {category_name}",
                    f"Client: {client_name}",
                    f"Instance: {stakeholder_name}",
                    f"Invoice period: {period_start} to {period_end}"
                ]

                if service.get("rangeNotes"):
                    text_parts.append(f"Pricing tiers: {service['rangeNotes']}")

                text = ". ".join(text_parts)

                metadata = {
                    "invoice_number": invoice_num,
                    "invoice_date": invoice_date,
                    "period_start": period_start,
                    "period_end": period_end,
                    "currency": currency,
                    "billing_code": service.get("billingCode") or "",
                    "service_name": desc,
                    "service_category": category_name,
                    "unit_type": unit,
                    "product": service.get("product") or "",
                    "rate": rate,
                    "quantity": quantity,
                    "amount": amount,
                    "client_name": client_name,
                    "stakeholder_name": stakeholder_name
                }

                chunks.append({
                    "chunk_id": f"inv_{invoice_num}_service_{chunk_counter}",
                    "text": text,
                    "metadata": metadata
                })
                chunk_counter += 1

        return chunks
