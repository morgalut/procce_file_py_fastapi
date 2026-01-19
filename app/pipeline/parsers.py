from __future__ import annotations
import io
from .base import Parser, ParsedDoc

class TextParser(Parser):
    def parse(self, raw: bytes, filename: str, mime_type: str | None) -> list[ParsedDoc]:
        text = raw.decode("utf-8", errors="ignore")
        return [ParsedDoc(text=text, meta={"type": "text"})]

class PDFParser(Parser):
    def parse(self, raw: bytes, filename: str, mime_type: str | None) -> list[ParsedDoc]:
        try:
            from pypdf import PdfReader
        except Exception:
            return TextParser().parse(raw, filename, mime_type)

        reader = PdfReader(io.BytesIO(raw))
        out: list[ParsedDoc] = []
        for i, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if txt:
                out.append(ParsedDoc(text=txt, meta={"type": "pdf", "page": i + 1}))
        return out or [ParsedDoc(text="", meta={"type": "pdf", "page": 1})]

class DocxParser(Parser):
    def parse(self, raw: bytes, filename: str, mime_type: str | None) -> list[ParsedDoc]:
        try:
            import docx  # python-docx
        except Exception:
            return TextParser().parse(raw, filename, mime_type)

        f = io.BytesIO(raw)
        d = docx.Document(f)
        paras = [p.text.strip() for p in d.paragraphs if p.text.strip()]
        text = "\n".join(paras)
        return [ParsedDoc(text=text, meta={"type": "docx"})]

class CSVParser(Parser):
    def parse(self, raw: bytes, filename: str, mime_type: str | None) -> list[ParsedDoc]:
        # Keep table context: headers + rows
        try:
            import pandas as pd
        except Exception:
            return TextParser().parse(raw, filename, mime_type)

        df = pd.read_csv(io.BytesIO(raw))
        # store as a text block preserving headers; chunker will split by rows later
        text = df.to_csv(index=False)
        return [ParsedDoc(text=text, meta={"type": "csv", "rows": [1, len(df)]})]

class XLSXParser(Parser):
    def parse(self, raw: bytes, filename: str, mime_type: str | None) -> list[ParsedDoc]:
        try:
            import pandas as pd
        except Exception:
            return TextParser().parse(raw, filename, mime_type)

        xls = pd.ExcelFile(io.BytesIO(raw))
        out: list[ParsedDoc] = []
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            text = df.to_csv(index=False)
            out.append(ParsedDoc(text=text, meta={"type": "xlsx", "sheet": sheet, "rows": [1, len(df)]}))
        return out or [ParsedDoc(text="", meta={"type": "xlsx"})]

class ParserRouter:
    def pick(self, filename: str, mime_type: str | None) -> Parser:
        fn = (filename or "").lower()
        mt = (mime_type or "").lower()

        if fn.endswith(".pdf") or "pdf" in mt:
            return PDFParser()
        if fn.endswith(".docx") or "word" in mt:
            return DocxParser()
        if fn.endswith(".csv") or "csv" in mt:
            return CSVParser()
        if fn.endswith(".xlsx") or "spreadsheet" in mt or "excel" in mt:
            return XLSXParser()
        return TextParser()
