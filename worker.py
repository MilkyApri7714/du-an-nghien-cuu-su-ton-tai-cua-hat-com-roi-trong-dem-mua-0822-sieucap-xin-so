import base64
import datetime
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

GEMINI_LIGHT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
]

GEMINI_HEAVY_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3-flash-preview",
]

DEFAULT_MAX_OUTPUT_TOKENS = 8192
DEFAULT_THINKING_LEVEL = "medium"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
}


def fetch_remote_blob_b64(file_id: str) -> str:
    relay_url = os.environ.get("MILKY_BLOB_RELAY_URL", "").strip().rstrip("/")
    relay_token = os.environ.get("MILKY_BLOB_RELAY_TOKEN", "").strip()
    if not file_id.startswith("http") and not relay_url:
        raise RuntimeError("MILKY_BLOB_RELAY_URL secret is missing for remote blob (>50KB payload)")
    target_url = file_id if file_id.startswith("http") else f"{relay_url}/{file_id.lstrip('/')}"
    headers = {"Authorization": f"Bearer {relay_token}"} if relay_token else {}
    resp = requests.get(target_url, headers=headers, timeout=60)
    resp.raise_for_status()
    data_b64 = resp.text.strip()
    try:
        requests.delete(target_url, headers=headers, timeout=15)
    except Exception:
        pass
    return data_b64


def _b64_decode_field(name: str, val: str) -> bytes:
    cleaned = "".join((val or "").split())
    if not cleaned:
        raise RuntimeError(f"Missing required input/secret: {name}")
    pad = (-len(cleaned)) % 4
    if pad:
        cleaned += "=" * pad
    return base64.b64decode(cleaned)


def decrypt_envelope() -> tuple[dict, bytes]:
    priv_b64 = os.environ.get("MILKY_X25519_PRIV_KEY", "").strip()
    if not priv_b64:
        raise RuntimeError("MILKY_X25519_PRIV_KEY secret is missing in GitHub Actions Secrets")
    priv_bytes = _b64_decode_field("MILKY_X25519_PRIV_KEY", priv_b64)
    if len(priv_bytes) != 32:
        raise RuntimeError(f"MILKY_X25519_PRIV_KEY must be 32 bytes (got {len(priv_bytes)})")
    server_priv = x25519.X25519PrivateKey.from_private_bytes(priv_bytes)
    server_pub_bytes = server_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    eph_pub_bytes = _b64_decode_field("INPUT_EPH_PUB", os.environ.get("INPUT_EPH_PUB", ""))
    wrap_iv = _b64_decode_field("INPUT_WRAP_IV", os.environ.get("INPUT_WRAP_IV", ""))
    wrapped_key = _b64_decode_field("INPUT_WRAPPED_KEY", os.environ.get("INPUT_WRAPPED_KEY", ""))
    payload_iv = _b64_decode_field("INPUT_PAYLOAD_IV", os.environ.get("INPUT_PAYLOAD_IV", ""))

    eph_pub = x25519.X25519PublicKey.from_public_bytes(eph_pub_bytes)
    shared_secret = server_priv.exchange(eph_pub)
    wrap_key = hashlib.sha256(shared_secret + eph_pub_bytes + server_pub_bytes).digest()

    try:
        session_key = AESGCM(wrap_key).decrypt(wrap_iv, wrapped_key, None)
    except Exception as exc:
        raise RuntimeError(
            "Key unwrap failed (InvalidTag): MILKY_X25519_PRIV_KEY on GitHub does not match server_x25519_pub_b64 in the app"
        ) from exc

    file_id = os.environ.get("INPUT_FILE_ID", "").strip()
    if file_id:
        payload_ct = _b64_decode_field("remote_blob", fetch_remote_blob_b64(file_id))
    else:
        payload_ct = _b64_decode_field("INPUT_PAYLOAD_CT", os.environ.get("INPUT_PAYLOAD_CT", ""))

    plaintext_bytes = AESGCM(session_key).decrypt(payload_iv, payload_ct, None)
    return json.loads(plaintext_bytes.decode("utf-8")), session_key


def get_gemini_keys() -> list[str]:
    keys = []
    seen = set()
    for name in (
        "Milky_gemini_key_1",
        "MILKY_GEMINI_KEY_1_ALT",
        "Milky_gemini_key_2",
        "MILKY_GEMINI_KEY_2_ALT",
        "GEMINI_API_KEY",
    ):
        val = os.environ.get(name, "").strip()
        if val and val not in seen:
            seen.add(val)
            keys.append(val)
    return keys


def _extract_gemini_err_msg(resp) -> str:
    try:
        msg = (resp.json().get("error") or {}).get("message") or ""
        return " ".join(msg.split())[:140]
    except Exception:
        return ""


def call_gemini_rest(payload: dict, heavy: bool = False) -> dict:
    keys = get_gemini_keys()
    if not keys:
        raise RuntimeError("Missing Milky_gemini_key_1 / Milky_gemini_key_2 in GitHub Secrets")

    req_payload = dict(payload)
    gen_cfg = dict(req_payload.get("generationConfig") or {})
    gen_cfg["maxOutputTokens"] = max(int(gen_cfg.get("maxOutputTokens") or 0), DEFAULT_MAX_OUTPUT_TOKENS)
    if "thinkingConfig" not in gen_cfg:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": DEFAULT_THINKING_LEVEL}
    req_payload["generationConfig"] = gen_cfg

    models = GEMINI_HEAVY_MODELS if heavy else GEMINI_LIGHT_MODELS
    attempts = []
    last_detail = ""
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for key in keys:
            try:
                resp = requests.post(url, params={"key": key}, json=req_payload, timeout=90)
                if resp.status_code == 200:
                    return resp.json()

                detail = _extract_gemini_err_msg(resp)
                if detail:
                    last_detail = detail

                # Free-tier / quota-0 google_search grounding có thể trả 429 hoặc 400 -> thử bỏ tools
                if resp.status_code in (400, 429) and "tools" in req_payload:
                    retry_payload = {k: v for k, v in req_payload.items() if k != "tools"}
                    resp2 = requests.post(url, params={"key": key}, json=retry_payload, timeout=90)
                    if resp2.status_code == 200:
                        return resp2.json()
                    if resp2.status_code == 400 and "thinkingConfig" in (retry_payload.get("generationConfig") or {}):
                        gc2 = {k: v for k, v in retry_payload["generationConfig"].items() if k != "thinkingConfig"}
                        retry_payload["generationConfig"] = gc2
                        resp3 = requests.post(url, params={"key": key}, json=retry_payload, timeout=90)
                        if resp3.status_code == 200:
                            return resp3.json()
                        attempts.append(f"{model}:HTTP{resp3.status_code}")
                    else:
                        attempts.append(f"{model}:HTTP{resp2.status_code}")
                elif resp.status_code == 400 and "thinkingConfig" in (req_payload.get("generationConfig") or {}):
                    retry_payload = dict(req_payload)
                    retry_payload["generationConfig"] = {
                        k: v for k, v in req_payload["generationConfig"].items() if k != "thinkingConfig"
                    }
                    resp2 = requests.post(url, params={"key": key}, json=retry_payload, timeout=90)
                    if resp2.status_code == 200:
                        return resp2.json()
                    attempts.append(f"{model}:HTTP{resp2.status_code}")
                else:
                    attempts.append(f"{model}:HTTP{resp.status_code}")
                    if resp.status_code == 429:
                        time.sleep(2)

                if resp.status_code in (400, 404):
                    break
            except Exception as exc:
                attempts.append(f"{model}:{type(exc).__name__}")
    summary = ", ".join(dict.fromkeys(attempts))
    if last_detail:
        raise RuntimeError(f"All Gemini attempts failed ({summary}) | {last_detail}")
    raise RuntimeError(f"All Gemini attempts failed ({summary})")


def _parse_json_response(text: str) -> dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            return json.loads(m.group(0))
        raise


def extract_text_and_sources(resp_json: dict) -> tuple[str, list[dict]]:
    candidates = resp_json.get("candidates") or []
    if not candidates:
        return "", []
    cand = candidates[0]
    parts = cand.get("content", {}).get("parts") or []
    text = "\n".join(
        p.get("text", "") for p in parts if p.get("text") and not p.get("thought")
    ).strip()

    sources = []
    seen = set()
    gm = cand.get("groundingMetadata") or {}
    for chunk in gm.get("groundingChunks") or []:
        web = chunk.get("web") or {}
        uri = web.get("uri", "").strip()
        title = web.get("title", "").strip() or uri
        if uri and uri not in seen:
            seen.add(uri)
            sources.append({"title": title, "url": uri})
    return text, sources


def bm25_filter_chunks(query: str, chunks: list[str], top_k: int = 18) -> list[str]:
    if len(chunks) <= top_k:
        return chunks
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [re.findall(r"\w+", c.lower()) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    q_tokens = re.findall(r"\w+", query.lower())
    scores = bm25.get_scores(q_tokens)
    ranked_idx = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
    ranked_idx.sort()
    return [chunks[i] for i in ranked_idx]


def _playwright_fetch_text(url: str) -> str:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            ctx = browser.new_context(
                user_agent=BROWSER_HEADERS["User-Agent"],
                locale="vi-VN",
                viewport={"width": 1280, "height": 800},
            )
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=20000)
            page.wait_for_timeout(1800)
            txt = page.evaluate("() => (document.body ? document.body.innerText : '')") or ""
            browser.close()
            return txt.strip()
    except Exception:
        return ""


def scrape_and_filter_urls(urls: list[str], query: str, use_playwright_fallback: bool = True) -> tuple[str, list[dict]]:
    import trafilatura
    from bs4 import BeautifulSoup

    collected_chunks = []
    sources = []
    pw_used = 0
    for url in urls[:8]:
        try:
            extracted = ""
            try:
                r = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
                if r.status_code < 400:
                    extracted = trafilatura.extract(
                        r.text,
                        include_tables=True,
                        include_comments=False,
                        output_format="markdown",
                    ) or ""
                    if not extracted:
                        soup = BeautifulSoup(r.text, "html.parser")
                        for tag in soup(["script", "style", "nav", "footer", "header"]):
                            tag.decompose()
                        extracted = "\n".join(
                            line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
                        )
            except Exception:
                extracted = ""

            if len(extracted.strip()) < 220 and use_playwright_fallback and pw_used < 2:
                pw_txt = _playwright_fetch_text(url)
                pw_used += 1
                if len(pw_txt) > len(extracted):
                    extracted = pw_txt

            if extracted and len(extracted.strip()) >= 80:
                sources.append({"title": url, "url": url})
                paragraphs = [p.strip() for p in re.split(r"\n{2,}|\n(?=[#*-])", extracted) if len(p.strip()) > 30]
                if not paragraphs:
                    paragraphs = [extracted[:2000]]
                for p in paragraphs[:15]:
                    collected_chunks.append(f"[Nguồn: {url}]\n{p[:1200]}")
        except Exception:
            continue

    if not collected_chunks:
        return "", []
    filtered = bm25_filter_chunks(query, collected_chunks, top_k=18)
    return "\n\n".join(filtered)[:32000], sources


def _decode_ddg_url(href: str) -> str:
    from urllib.parse import urlparse, parse_qs, unquote
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/?" in href:
        qs = parse_qs(urlparse(href).query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return href if href.startswith("http") else ""


def multi_tier_web_search(query: str, max_results: int = 8) -> tuple[str, list[dict]]:
    """
    Kết hợp cả 3 lớp tìm kiếm web cho Free Tier:
    1) Serper / Tavily API (nếu có key trong GitHub Secrets)
    2) DuckDuckGo HTML/Lite + Google News RSS (miễn phí, không cần key)
    3) Cào nội dung sâu + Playwright Chromium fallback
    """
    from urllib.parse import quote_plus
    import xml.etree.ElementTree as ET
    from bs4 import BeautifulSoup

    hits = []
    seen_urls = set()

    def _add_hit(title: str, url: str, snippet: str, origin: str):
        u = (url or "").strip()
        if not u.startswith("http") or u in seen_urls:
            return
        seen_urls.add(u)
        hits.append({
            "title": (title or u).strip(),
            "url": u,
            "snippet": (snippet or "").strip(),
            "origin": origin,
        })

    # Cách 1A: Serper.dev (nếu có SERPER_API_KEY)
    serper_key = os.environ.get("SERPER_API_KEY", "").strip()
    if serper_key:
        try:
            r = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                json={"q": query, "gl": "vn", "hl": "vi", "num": max_results},
                timeout=12,
            )
            if r.status_code == 200:
                for item in (r.json().get("organic") or [])[:max_results]:
                    _add_hit(item.get("title", ""), item.get("link", ""), item.get("snippet", ""), "Serper")
        except Exception:
            pass

    # Cách 1B: Tavily (hỗ trợ nhiều key: TAVILY_API_KEY, TAVILY_API_KEY_2, TAVILY_API_KEY_3 hoặc ngăn cách dấu phẩy)
    tavily_keys = []
    for env_name in ("TAVILY_API_KEY", "TAVILY_API_KEY_1", "TAVILY_API_KEY_2", "TAVILY_API_KEY_3", "TAVILY_API_KEY_4"):
        raw_val = os.environ.get(env_name, "").strip()
        if raw_val:
            for part in re.split(r"[,\n\s]+", raw_val):
                k = part.strip()
                if k and k not in tavily_keys:
                    tavily_keys.append(k)
    if tavily_keys and len(hits) < max_results:
        for t_key in tavily_keys:
            try:
                r = requests.post(
                    "https://api.tavily.com/search",
                    json={"api_key": t_key, "query": query, "max_results": max_results},
                    timeout=15,
                )
                if r.status_code == 200:
                    for item in (r.json().get("results") or [])[:max_results]:
                        _add_hit(item.get("title", ""), item.get("url", ""), item.get("content", ""), "Tavily")
                    break
            except Exception:
                continue

    # Cách 2A: DuckDuckGo HTML/Lite (miễn phí, không cần key)
    if len(hits) < max_results:
        for ddg_url in (
            f"https://html.duckduckgo.com/html/?q={quote_plus(query)}",
            f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}",
        ):
            try:
                r = requests.get(ddg_url, headers=BROWSER_HEADERS, timeout=12)
                if r.status_code == 200 and r.text:
                    soup = BeautifulSoup(r.text, "html.parser")
                    for res in soup.select(".result, tr"):
                        a = res.select_one("a.result__a, a.result-link")
                        if not a:
                            continue
                        link = _decode_ddg_url(a.get("href", ""))
                        title = a.get_text(" ", strip=True)
                        snip_el = res.select_one(".result__snippet, .result-snippet")
                        snip = snip_el.get_text(" ", strip=True) if snip_el else ""
                        _add_hit(title, link, snip, "DuckDuckGo")
                        if len(hits) >= max_results:
                            break
                if hits:
                    break
            except Exception:
                continue

    # Cách 2B: Google News RSS (miễn phí, tin tức mới)
    if len(hits) < max_results:
        try:
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=vi&gl=VN&ceid=VN:vi"
            r = requests.get(rss_url, headers=BROWSER_HEADERS, timeout=10)
            if r.status_code == 200 and r.text:
                root = ET.fromstring(r.text)
                for item in root.findall(".//item")[:5]:
                    t = (item.findtext("title") or "").strip()
                    l = (item.findtext("link") or "").strip()
                    pub = (item.findtext("pubDate") or "").strip()
                    _add_hit(t, l, f"Ngày đăng: {pub}" if pub else "", "GoogleNewsRSS")
        except Exception:
            pass

    # Cách 3: Playwright Chromium fallback trên Bing nếu các nguồn trên đều trống
    if not hits:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
                page = browser.new_page(user_agent=BROWSER_HEADERS["User-Agent"], locale="vi-VN")
                page.goto(f"https://www.bing.com/search?q={quote_plus(query)}", wait_until="domcontentloaded", timeout=20000)
                page.wait_for_timeout(1500)
                items = page.evaluate(
                    """() => Array.from(document.querySelectorAll('li.b_algo')).slice(0, 6).map(el => ({
                        title: el.querySelector('h2 a')?.innerText || '',
                        url: el.querySelector('h2 a')?.href || '',
                        snippet: el.querySelector('.b_caption p')?.innerText || ''
                    }))"""
                )
                browser.close()
                for it in (items or []):
                    _add_hit(it.get("title", ""), it.get("url", ""), it.get("snippet", ""), "PlaywrightBing")
        except Exception:
            pass

    if not hits:
        return "", []

    blocks = []
    sources = []
    for h in hits[:max_results]:
        sources.append({"title": h["title"], "url": h["url"]})
        blocks.append(f"[{h['origin']}] {h['title']}\nURL: {h['url']}\nTóm tắt: {h['snippet']}")

    crawl_urls = [h["url"] for h in hits if "news.google.com/rss/" not in h["url"]][:4]
    if crawl_urls:
        scraped_txt, _ = scrape_and_filter_urls(crawl_urls, query, use_playwright_fallback=True)
        if scraped_txt:
            blocks.append("--- NỘI DUNG CHI TIẾT ĐÃ CÀO ---\n" + scraped_txt)

    return "\n\n".join(blocks)[:36000], sources


def extract_uploaded_file_text(file_name: str, file_b64: str, query: str) -> str:
    raw = base64.b64decode(file_b64)
    ext = os.path.splitext(file_name.lower())[1]
    chunks = []

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                chunks.append(f"[Trang {idx}]\n{txt}")
        if sum(len(c) for c in chunks) < 120:
            try:
                from pdf2image import convert_from_bytes
                import pytesseract

                images = convert_from_bytes(raw, dpi=200, first_page=1, last_page=35)
                ocr_chunks = []
                for idx, img in enumerate(images, start=1):
                    ocr_txt = (pytesseract.image_to_string(img, lang="vie+eng") or "").strip()
                    if ocr_txt:
                        ocr_chunks.append(f"[OCR Trang {idx}]\n{ocr_txt}")
                if ocr_chunks:
                    chunks = ocr_chunks
            except Exception:
                pass
    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        try:
            from PIL import Image
            import pytesseract

            img = Image.open(io.BytesIO(raw))
            ocr_txt = (pytesseract.image_to_string(img, lang="vie+eng") or "").strip()
            if ocr_txt:
                chunks.append(f"[OCR Ảnh {file_name}]\n{ocr_txt}")
        except Exception:
            pass
    elif ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(raw))
        for p in doc.paragraphs:
            if p.text.strip():
                chunks.append(p.text.strip())
        for t_idx, tbl in enumerate(doc.tables, start=1):
            rows_txt = [" | ".join(c.text.strip() for c in row.cells) for row in tbl.rows]
            chunks.append(f"[Bảng {t_idx}]\n" + "\n".join(rows_txt))
    elif ext in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(io.BytesIO(raw), data_only=True, read_only=True)
        for name in wb.sheetnames[:5]:
            ws = wb[name]
            lines = []
            for r_i, row in enumerate(ws.iter_rows(values_only=True)):
                if r_i >= 300:
                    break
                vals = [str(v) if v is not None else "" for v in row]
                if any(vals):
                    lines.append(" | ".join(vals))
            if lines:
                chunks.append(f"[Sheet: {name}]\n" + "\n".join(lines))
    else:
        text = raw.decode("utf-8", errors="replace")
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]

    filtered = bm25_filter_chunks(query, chunks, top_k=24)
    return "\n\n".join(filtered)[:45000]


def research_and_structure(task: dict) -> dict:
    today_str = datetime.date.today().isoformat()
    title = str(task.get("title") or "Báo cáo Milky")
    user_request = str(task.get("content") or title)
    urls = task.get("urls") or []
    file_name = str(task.get("file_name") or "")
    file_b64 = str(task.get("file_b64") or "")

    sources = []
    context_blocks = []

    if file_b64 and file_name:
        doc_text = extract_uploaded_file_text(file_name, file_b64, user_request)
        if doc_text:
            context_blocks.append(f"NỘI DUNG TÀI LIỆU ({file_name}):\n{doc_text}")

    if isinstance(urls, list) and urls:
        scraped_text, scraped_sources = scrape_and_filter_urls(urls, user_request)
        if scraped_text:
            context_blocks.append(f"DỮ LIỆU ĐÃ CÀO & LỌC TỪ WEB:\n{scraped_text}")
            sources.extend(scraped_sources)

    if not context_blocks:
        search_txt, search_sources = multi_tier_web_search(user_request, max_results=8)
        if search_txt:
            context_blocks.append(f"KẾT QUẢ TÌM KIẾM & CÀO WEB THỰC TẾ:\n{search_txt}")
            sources.extend(search_sources)

    if context_blocks:
        stage1_prompt = (
            f"Hôm nay là {today_str}. Dựa trên tài liệu/dữ liệu thực tế dưới đây, "
            f"hãy tổng hợp và trả lời đầy đủ yêu cầu: {title} — {user_request}\n\n"
            + "\n\n".join(context_blocks)
        )
        resp1 = call_gemini_rest({
            "contents": [{"role": "user", "parts": [{"text": stage1_prompt}]}],
            "generationConfig": {"temperature": 0.3},
        }, heavy=True)
        researched_text, _ = extract_text_and_sources(resp1)
    else:
        research_prompt = (
            f"Hôm nay là {today_str}. Hãy tra cứu thông tin mới nhất, chính xác nhất để trả lời yêu cầu sau:\n"
            f"Tiêu đề: {title}\nYêu cầu: {user_request}\n\n"
            "Trình bày đầy đủ số liệu, ngày tháng, đơn vị tính, bảng so sánh nếu có và ghi chú rõ bối cảnh."
        )
        resp1 = call_gemini_rest({
            "contents": [{"role": "user", "parts": [{"text": research_prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0.4},
        }, heavy=True)
        researched_text, g_sources = extract_text_and_sources(resp1)
        sources.extend(g_sources)

    schema = {
        "type": "OBJECT",
        "properties": {
            "doc_title": {"type": "STRING"},
            "subtitle": {"type": "STRING"},
            "summary": {"type": "STRING"},
            "sections": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "heading": {"type": "STRING"},
                        "paragraphs": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "bullets": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "table": {
                            "type": "OBJECT",
                            "properties": {
                                "headers": {"type": "ARRAY", "items": {"type": "STRING"}},
                                "rows": {
                                    "type": "ARRAY",
                                    "items": {"type": "ARRAY", "items": {"type": "STRING"}},
                                },
                            },
                        },
                        "callout": {"type": "STRING"},
                    },
                    "required": ["heading"],
                },
            },
        },
        "required": ["doc_title", "summary", "sections"],
    }

    stage2_prompt = (
        "Chuyển nội dung nghiên cứu dưới đây thành cấu trúc JSON báo cáo chuyên nghiệp bằng tiếng Việt.\n"
        "- Nếu có số liệu so sánh hoặc danh sách giá, BẮT BUỘC đưa vào `table` (headers + rows).\n"
        "- Giữ số liệu trung thực 100% theo tài liệu nghiên cứu, không bịa thêm.\n\n"
        f"NỘI DUNG NGHIÊN CỨU:\n{researched_text}"
    )
    resp2 = call_gemini_rest({
        "contents": [{"role": "user", "parts": [{"text": stage2_prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }, heavy=True)
    json_text, _ = extract_text_and_sources(resp2)
    blueprint = _parse_json_response(json_text)
    blueprint["sources"] = sources
    blueprint["generated_date"] = today_str
    return blueprint


def _set_cell_shading(cell, fill_hex: str) -> None:
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=100, bottom=100, left=140, right=140) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def build_docx_bytes(bp: dict) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.table import WD_TABLE_ALIGNMENT

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

    p_title = doc.add_paragraph()
    r_title = p_title.add_run(bp.get("doc_title") or "Báo cáo tổng hợp Milky")
    r_title.bold = True
    r_title.font.size = Pt(20)
    r_title.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)

    subtitle = bp.get("subtitle") or f"Tổng hợp bởi Milky AI · Ngày {bp.get('generated_date', '')}"
    p_sub = doc.add_paragraph()
    r_sub = p_sub.add_run(subtitle)
    r_sub.font.size = Pt(10.5)
    r_sub.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    summary = bp.get("summary", "").strip()
    if summary:
        sum_tbl = doc.add_table(rows=1, cols=1)
        sum_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = sum_tbl.cell(0, 0)
        _set_cell_shading(cell, "EFF6FF")
        _set_cell_margins(cell, top=140, bottom=140, left=180, right=180)
        p = cell.paragraphs[0]
        r_lbl = p.add_run("Tóm tắt chính: ")
        r_lbl.bold = True
        r_lbl.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
        p.add_run(summary)
        doc.add_paragraph()

    for sec in bp.get("sections") or []:
        heading = sec.get("heading", "").strip()
        if heading:
            h = doc.add_heading(heading, level=2)
            for run in h.runs:
                run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
        for para in sec.get("paragraphs") or []:
            if para.strip():
                doc.add_paragraph(para.strip())
        for b in sec.get("bullets") or []:
            if b.strip():
                doc.add_paragraph(b.strip(), style="List Bullet")

        tbl_data = sec.get("table") or {}
        headers, rows = tbl_data.get("headers") or [], tbl_data.get("rows") or []
        if headers and rows:
            num_cols = len(headers)
            table = doc.add_table(rows=1 + len(rows), cols=num_cols)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for c_idx, h_text in enumerate(headers):
                cell = table.rows[0].cells[c_idx]
                _set_cell_shading(cell, "1E3A5F")
                _set_cell_margins(cell)
                run = cell.paragraphs[0].add_run(str(h_text))
                run.bold = True
                run.font.size = Pt(10)
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            for r_idx, row_vals in enumerate(rows):
                bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
                for c_idx in range(num_cols):
                    cell = table.rows[r_idx + 1].cells[c_idx]
                    _set_cell_shading(cell, bg)
                    _set_cell_margins(cell)
                    run = cell.paragraphs[0].add_run(str(row_vals[c_idx]) if c_idx < len(row_vals) else "")
                    run.font.size = Pt(10)
            doc.add_paragraph()

        callout = (sec.get("callout") or "").strip()
        if callout:
            c_tbl = doc.add_table(rows=1, cols=1)
            c_cell = c_tbl.cell(0, 0)
            _set_cell_shading(c_cell, "FEF3C7")
            _set_cell_margins(c_cell, top=110, bottom=110, left=160, right=160)
            c_cell.paragraphs[0].add_run(f"Lưu ý: {callout}").font.size = Pt(10)
            doc.add_paragraph()

    sources = bp.get("sources") or []
    if sources:
        h_src = doc.add_heading("Nguồn tham khảo", level=2)
        for run in h_src.runs:
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
        for idx, s in enumerate(sources[:12], start=1):
            p = doc.add_paragraph(f"[{idx}] {s.get('title', '')} — {s.get('url', '')}")
            p.runs[0].font.size = Pt(9.5)
            p.runs[0].font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _register_unicode_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for reg_path, bold_path in candidates:
        if os.path.exists(reg_path) and os.path.exists(bold_path):
            pdfmetrics.registerFont(TTFont("MilkyReg", reg_path))
            pdfmetrics.registerFont(TTFont("MilkyBold", bold_path))
            return "MilkyReg", "MilkyBold"
    return "Helvetica", "Helvetica-Bold"


def build_pdf_bytes(bp: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    reg_font, bold_font = _register_unicode_fonts()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=45, rightMargin=45, topMargin=45, bottomMargin=45)

    st_title = ParagraphStyle("Title", fontName=bold_font, fontSize=17, leading=22, textColor=colors.HexColor("#1E3A5F"))
    st_sub = ParagraphStyle("Sub", fontName=reg_font, fontSize=9.5, leading=13, textColor=colors.HexColor("#6B7280"))
    st_h2 = ParagraphStyle("H2", fontName=bold_font, fontSize=12.5, leading=17, textColor=colors.HexColor("#1E3A5F"), spaceBefore=10, spaceAfter=4)
    st_body = ParagraphStyle("Body", fontName=reg_font, fontSize=10, leading=14.5, textColor=colors.HexColor("#1F2937"))
    st_cell = ParagraphStyle("Cell", fontName=reg_font, fontSize=9, leading=12, textColor=colors.HexColor("#1F2937"))
    st_hdr = ParagraphStyle("Hdr", fontName=bold_font, fontSize=9, leading=12, textColor=colors.white)

    story = [
        Paragraph(bp.get("doc_title") or "Báo cáo Milky", st_title),
        Spacer(1, 4),
        Paragraph(bp.get("subtitle") or f"Ngày {bp.get('generated_date', '')}", st_sub),
        Spacer(1, 10),
    ]
    if bp.get("summary"):
        story.append(Paragraph(f"<b>Tóm tắt:</b> {bp['summary']}", st_body))
        story.append(Spacer(1, 10))

    for sec in bp.get("sections") or []:
        if sec.get("heading"):
            story.append(Paragraph(sec["heading"], st_h2))
        for p in sec.get("paragraphs") or []:
            if p.strip():
                story.append(Paragraph(p.strip(), st_body))
                story.append(Spacer(1, 4))
        for b in sec.get("bullets") or []:
            if b.strip():
                story.append(Paragraph(f"• {b.strip()}", st_body))
                story.append(Spacer(1, 2))
        tbl = sec.get("table") or {}
        headers, rows = tbl.get("headers") or [], tbl.get("rows") or []
        if headers and rows:
            data = [[Paragraph(str(h), st_hdr) for h in headers]]
            for r in rows:
                data.append([Paragraph(str(r[i]) if i < len(r) else "", st_cell) for i in range(len(headers))])
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(Spacer(1, 4))
            story.append(t)
            story.append(Spacer(1, 8))

    doc.build(story)
    return buf.getvalue()


def build_xlsx_bytes(bp: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment

    wb = Workbook()
    ws = wb.active
    ws.title = "BaoCao"
    ws.append([bp.get("doc_title") or "Báo cáo Milky"])
    ws["A1"].font = Font(bold=True, size=14, color="1E3A5F")
    if bp.get("summary"):
        ws.append([bp["summary"]])
    ws.append([])

    hdr_fill = PatternFill("solid", fgColor="1E3A5F")
    hdr_font = Font(bold=True, color="FFFFFF")

    for sec in bp.get("sections") or []:
        if sec.get("heading"):
            r_idx = ws.max_row + 1
            ws.cell(row=r_idx, column=1, value=sec["heading"]).font = Font(bold=True, size=12, color="1E3A5F")
        tbl = sec.get("table") or {}
        headers, rows = tbl.get("headers") or [], tbl.get("rows") or []
        if headers:
            ws.append(headers)
            hdr_row = ws.max_row
            for c_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=hdr_row, column=c_idx)
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for r in rows:
                ws.append([r[i] if i < len(r) else "" for i in range(len(headers))])
            ws.append([])

    for col in ws.columns:
        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 48)

    if bp.get("sources"):
        ws_src = wb.create_sheet("Nguon")
        ws_src.append(["STT", "Tiêu đề", "URL"])
        for idx, s in enumerate(bp["sources"], start=1):
            ws_src.append([idx, s.get("title", ""), s.get("url", "")])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_pptx_bytes(bp: dict) -> bytes:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # 1. Cover Slide (Dark Navy)
    s_cover = prs.slides.add_slide(blank_layout)
    bg = s_cover.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    tb = s_cover.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.3), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = bp.get("doc_title") or "Báo cáo Milky"
    p0.font.size = Pt(38)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    p1 = tf.add_paragraph()
    p1.text = bp.get("subtitle") or f"Tổng hợp bởi Milky AI · {bp.get('generated_date', '')}"
    p1.font.size = Pt(18)
    p1.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    # 2. Summary Slide
    if bp.get("summary"):
        s_sum = prs.slides.add_slide(blank_layout)
        t_box = s_sum.shapes.add_textbox(Inches(0.8), Inches(0.6), Inches(11.7), Inches(1.0))
        tp = t_box.text_frame.paragraphs[0]
        tp.text = "Tóm tắt chính"
        tp.font.size = Pt(28)
        tp.font.bold = True
        tp.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)

        b_box = s_sum.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(4.5))
        btf = b_box.text_frame
        btf.word_wrap = True
        bp_p = btf.paragraphs[0]
        bp_p.text = bp["summary"]
        bp_p.font.size = Pt(20)
        bp_p.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

    # 3. Section Slides
    for sec in bp.get("sections") or []:
        slide = prs.slides.add_slide(blank_layout)
        h_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(11.9), Inches(0.85))
        hp = h_box.text_frame.paragraphs[0]
        hp.text = sec.get("heading") or "Nội dung"
        hp.font.size = Pt(24)
        hp.font.bold = True
        hp.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)

        tbl = sec.get("table") or {}
        headers, rows = tbl.get("headers") or [], tbl.get("rows") or []
        if headers and rows:
            max_rows = min(len(rows), 8)
            shape = slide.shapes.add_table(1 + max_rows, len(headers), Inches(0.7), Inches(1.45), Inches(11.9), Inches(4.8))
            t = shape.table
            for c_idx, h_val in enumerate(headers):
                cell = t.cell(0, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
                p = cell.text_frame.paragraphs[0]
                p.text = str(h_val)
                p.font.size = Pt(13)
                p.font.bold = True
                p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            for r_idx in range(max_rows):
                for c_idx in range(len(headers)):
                    cell = t.cell(r_idx + 1, c_idx)
                    p = cell.text_frame.paragraphs[0]
                    p.text = str(rows[r_idx][c_idx]) if c_idx < len(rows[r_idx]) else ""
                    p.font.size = Pt(12)
        else:
            c_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.2))
            ctf = c_box.text_frame
            ctf.word_wrap = True
            items = list(sec.get("paragraphs") or []) + [f"• {b}" for b in (sec.get("bullets") or [])]
            for idx, txt in enumerate(items[:8]):
                p = ctf.paragraphs[0] if idx == 0 else ctf.add_paragraph()
                p.text = txt
                p.font.size = Pt(16)
                p.space_after = Pt(10)

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def encrypt_and_save_result(session_key: bytes, filename: str, mime: str, file_bytes: bytes, out_path: str) -> None:
    meta = json.dumps({"filename": filename, "mime": mime}, ensure_ascii=False).encode("utf-8")
    raw_blob = struct.pack(">I", len(meta)) + meta + file_bytes
    res_iv = os.urandom(12)
    ct = AESGCM(session_key).encrypt(res_iv, raw_blob, None)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(res_iv + ct)




def embed_text_768(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    import math

    keys = get_gemini_keys()
    if not keys:
        raise RuntimeError("Missing Gemini API key for embedding")
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": text[:8000]}]},
        "taskType": task_type,
        "outputDimensionality": 768,
    }
    for key in keys:
        resp = requests.post(url, params={"key": key}, json=payload, timeout=30)
        if resp.status_code == 200:
            vals = resp.json()["embedding"]["values"]
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            return [v / norm for v in vals]
    raise RuntimeError("Embedding request failed")


def _get_discord_webhook_base() -> str:
    raw_url = os.environ.get("MILKY_DISCORD_WEBHOOK_URL", "").strip()
    if not raw_url:
        return ""
    return raw_url.split("?", 1)[0].rstrip("/")


def upload_to_discord_vault(filename: str, raw_bytes: bytes) -> str:
    base_url = _get_discord_webhook_base()
    if not base_url or len(raw_bytes) > 19 * 1024 * 1024:
        return ""
    resp = requests.post(
        f"{base_url}?wait=true",
        data={"content": f"Milky Vault: {filename}"},
        files={"file": (filename, raw_bytes)},
        timeout=60,
    )
    if resp.status_code in (200, 201):
        msg_id = str(resp.json().get("id") or "").strip()
        return f"discord:{msg_id}" if msg_id else ""
    return ""


def fetch_from_discord_vault(file_ref: str) -> tuple[str, bytes]:
    if not file_ref.startswith("discord:"):
        return "", b""
    msg_id = file_ref.split(":", 1)[1].strip()
    base_url = _get_discord_webhook_base()
    if not msg_id or not base_url:
        return "", b""
    meta_resp = requests.get(f"{base_url}/messages/{msg_id}", timeout=30)
    if meta_resp.status_code != 200:
        return "", b""
    attachments = meta_resp.json().get("attachments") or []
    if not attachments:
        return "", b""
    att = attachments[0]
    att_url = att.get("url") or ""
    att_name = att.get("filename") or "vault_file"
    if not att_url:
        return "", b""
    file_resp = requests.get(att_url, timeout=60)
    if file_resp.status_code != 200:
        return "", b""
    return att_name, file_resp.content


def delete_from_discord_vault(file_ref: str) -> bool:
    if not file_ref.startswith("discord:"):
        return True
    msg_id = file_ref.split(":", 1)[1].strip()
    base_url = _get_discord_webhook_base()
    if not msg_id or not base_url:
        return False
    for attempt in range(3):
        resp = requests.delete(f"{base_url}/messages/{msg_id}", timeout=20)
        if resp.status_code in (200, 204, 404):
            return True
        if resp.status_code == 429:
            retry_after = float((resp.json() or {}).get("retry_after", 2.0))
            time.sleep(min(retry_after, 10.0) + 0.2)
            continue
        break
    return False


def _neon_connect():
    import psycopg2

    db_url = os.environ.get("MILKY_NEON_DB_URL", "").strip()
    if not db_url:
        raise RuntimeError("Chưa cấu hình MILKY_NEON_DB_URL trong GitHub Secrets")
    conn = psycopg2.connect(db_url)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS milky_memories (
                id SERIAL PRIMARY KEY,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                content TEXT NOT NULL,
                file_ref TEXT DEFAULT '',
                topic TEXT DEFAULT '',
                entities JSONB DEFAULT '[]'::jsonb,
                embedding vector(768) NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        cur.execute("ALTER TABLE milky_memories ADD COLUMN IF NOT EXISTS topic TEXT DEFAULT '';")
        cur.execute("ALTER TABLE milky_memories ADD COLUMN IF NOT EXISTS entities JSONB DEFAULT '[]'::jsonb;")
        cur.execute("ALTER TABLE milky_memories ADD COLUMN IF NOT EXISTS tsv tsvector;")
        cur.execute(
            """
            UPDATE milky_memories
            SET tsv = to_tsvector('simple', COALESCE(title, '') || ' ' || COALESCE(topic, '') || ' ' || COALESCE(content, ''))
            WHERE tsv IS NULL;
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_milky_memories_tsv ON milky_memories USING GIN (tsv);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_milky_memories_hnsw ON milky_memories USING hnsw (embedding vector_cosine_ops);")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_links (
                id SERIAL PRIMARY KEY,
                src_id INTEGER NOT NULL,
                dst_id INTEGER NOT NULL,
                relation TEXT NOT NULL,
                weight FLOAT DEFAULT 1.0,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
    conn.commit()
    return conn


def extract_topic_and_entities(title: str, content: str) -> tuple[str, list[str]]:
    if not get_gemini_keys():
        return "Chung", []
    schema = {
        "type": "OBJECT",
        "properties": {
            "topic": {"type": "STRING"},
            "entities": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["topic", "entities"],
    }
    prompt = (
        "Phân loại ghi chú sau vào ĐÚNG 1 chủ đề ngắn gọn bằng tiếng Việt "
        "(ví dụ: 'Dự án Milky', 'Tài chính', 'Sức khỏe', 'Công việc', 'Học tập', 'Mua sắm', 'Cá nhân') "
        "và trích xuất tối đa 6 thực thể/từ khóa chính (tên người, công cụ, địa điểm, dự án).\n\n"
        f"Tiêu đề: {title}\nNội dung: {content[:2500]}"
    )
    try:
        resp = call_gemini_rest({
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        })
        txt, _ = extract_text_and_sources(resp)
        parsed = _parse_json_response(txt)
        topic = str(parsed.get("topic") or "Chung").strip()[:60]
        entities = [str(e).strip()[:60] for e in (parsed.get("entities") or []) if str(e).strip()][:6]
        return topic or "Chung", entities
    except Exception:
        return "Chung", []


def rerank_memories_local(query: str, rows: list[tuple], top_k: int = 8) -> list[tuple]:
    if len(rows) <= 1:
        return rows
    try:
        from flashrank import Ranker, RerankRequest

        ranker = Ranker(model_name="ms-marco-MultiBERT-L-12", cache_dir="/tmp/flashrank_cache")
        passages = [
            {
                "id": idx,
                "text": f"[{r[4]} | {r[5]}] {r[0]}: {r[2][:1200]}",
            }
            for idx, r in enumerate(rows)
        ]
        results = ranker.rerank(RerankRequest(query=query, passages=passages))
        ordered = [rows[item["id"]] for item in results[:top_k]]
        return ordered
    except Exception:
        return rows[:top_k]


def handle_memory_save(task: dict, session_key: bytes) -> None:
    title = str(task.get("title") or "Ký ức Milky")
    content = str(task.get("content") or "").strip()
    file_name = str(task.get("file_name") or "").strip()
    file_b64 = str(task.get("file_b64") or "").strip()
    file_ref = ""

    if file_b64 and file_name:
        raw_bytes = base64.b64decode(file_b64)
        file_ref = upload_to_discord_vault(file_name, raw_bytes)
        extracted = extract_uploaded_file_text(file_name, file_b64, content or title)
        if extracted:
            content = f"{content}\n\n{extracted}".strip()

    if not content:
        raise ValueError("Empty content for memory_save")

    topic, entities = extract_topic_and_entities(title, content)
    vec = embed_text_768(f"[{topic}] {title}\n{content}", task_type="RETRIEVAL_DOCUMENT")
    vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"

    conn = _neon_connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO milky_memories (title, summary, content, file_ref, topic, entities, tsv, embedding)
                VALUES (
                    %s, %s, %s, %s, %s, %s::jsonb,
                    to_tsvector('simple', %s || ' ' || %s || ' ' || %s),
                    %s::vector
                )
                RETURNING id;
                """,
                (
                    title, content[:400], content[:20000], file_ref, topic,
                    json.dumps(entities, ensure_ascii=False),
                    title, topic, content[:20000],
                    vec_str,
                ),
            )
            new_id = cur.fetchone()[0]

            cur.execute(
                """
                SELECT id FROM milky_memories
                WHERE id <> %s AND (topic = %s OR entities ?| %s)
                ORDER BY created_at DESC
                LIMIT 6;
                """,
                (new_id, topic, entities or ["__none__"]),
            )
            related = cur.fetchall()
            for (rel_id,) in related:
                cur.execute(
                    "INSERT INTO memory_links (src_id, dst_id, relation, weight) VALUES (%s, %s, %s, %s);",
                    (new_id, rel_id, f"topic:{topic}", 1.0),
                )
        conn.commit()
    finally:
        conn.close()

    if task.get("silent"):
        return

    bp = {
        "doc_title": "Đã lưu vào Trí nhớ & Đồ thị tri thức",
        "subtitle": f"Chủ đề: {topic} · {datetime.date.today().isoformat()}",
        "summary": f"Đã lưu '{title}' vào chủ đề '{topic}' (liên kết: {', '.join(entities) or 'không'})."
        + (f" (File gốc: {file_ref})" if file_ref else ""),
        "sections": [{"heading": "Nội dung đã lưu", "paragraphs": [content[:1500]]}],
        "sources": [],
        "generated_date": datetime.date.today().isoformat(),
    }
    data = build_docx_bytes(bp)
    encrypt_and_save_result(
        session_key,
        "milky_memory_saved.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        data,
        "/tmp/milky_out/encrypted_result.bin",
    )


def handle_memory_search(task: dict, session_key: bytes) -> None:
    query = str(task.get("content") or task.get("title") or "").strip()
    vec = embed_text_768(query, task_type="RETRIEVAL_QUERY")
    vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"

    conn = _neon_connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH dense AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS r
                    FROM milky_memories
                    ORDER BY embedding <=> %s::vector
                    LIMIT 25
                ),
                fts AS (
                    SELECT id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(tsv, plainto_tsquery('simple', %s)) DESC
                    ) AS r
                    FROM milky_memories
                    WHERE tsv @@ plainto_tsquery('simple', %s)
                    LIMIT 25
                ),
                rrf AS (
                    SELECT id, SUM(score) AS total_score FROM (
                        SELECT id, 1.0 / (60 + r) AS score FROM dense
                        UNION ALL
                        SELECT id, 1.0 / (60 + r) AS score FROM fts
                    ) sub
                    GROUP BY id
                    ORDER BY total_score DESC
                    LIMIT 20
                )
                SELECT m.title, m.summary, m.content, m.file_ref, m.created_at::date, COALESCE(m.topic, 'Chung'), m.id
                FROM rrf
                JOIN milky_memories m ON m.id = rrf.id
                ORDER BY rrf.total_score DESC;
                """,
                (vec_str, vec_str, query, query),
            )
            vec_rows = cur.fetchall()

            seed_ids = [r[6] for r in vec_rows[:5]]
            neighbor_rows = []
            if seed_ids:
                cur.execute(
                    """
                    SELECT DISTINCT m.title, m.summary, m.content, m.file_ref, m.created_at::date, COALESCE(m.topic, 'Chung'), m.id
                    FROM memory_links l
                    JOIN milky_memories m ON (m.id = l.dst_id OR m.id = l.src_id)
                    WHERE (l.src_id = ANY(%s) OR l.dst_id = ANY(%s))
                      AND m.id <> ALL(%s)
                    LIMIT 8;
                    """,
                    (seed_ids, seed_ids, [r[6] for r in vec_rows]),
                )
                neighbor_rows = cur.fetchall()
    finally:
        conn.close()

    combined = vec_rows + neighbor_rows
    rows = rerank_memories_local(query, combined, top_k=8)

    if not rows:
        answer = "Chưa tìm thấy ký ức nào liên quan trong kho Neon."
        sections = [{"heading": "Kết quả", "paragraphs": [answer]}]
    else:
        chunks_ctx = []
        for r in rows:
            title_r, _, content_r, fref_r, date_r, topic_r, _ = r
            snippet_r = content_r[:1800]
            if fref_r and str(fref_r).startswith("discord:") and len(content_r) >= 19500:
                fname, fbytes = fetch_from_discord_vault(str(fref_r))
                if fbytes and fname:
                    fresh_txt = extract_uploaded_file_text(
                        fname, base64.b64encode(fbytes).decode("ascii"), query
                    )
                    if fresh_txt:
                        snippet_r = fresh_txt[:3500]
            chunks_ctx.append(f"[{date_r} | Chủ đề: {topic_r}] {title_r} (file_ref={fref_r}):\n{snippet_r}")
        context_txt = "\n\n".join(chunks_ctx)
        resp = call_gemini_rest({
            "contents": [{"role": "user", "parts": [{"text": f"Dựa vào các ký ức (đã lọc bằng Knowledge Graph & Reranker) dưới đây, hãy trả lời chi tiết câu hỏi: {query}\n\n{context_txt}"}]}],
            "generationConfig": {"temperature": 0.2},
        }, heavy=True)
        answer, _ = extract_text_and_sources(resp)
        sections = [
            {"heading": "Câu trả lời tổng hợp", "paragraphs": [answer]},
            {
                "heading": "Các ký ức khớp nhất (sau Rerank)",
                "table": {
                    "headers": ["Ngày", "Chủ đề", "Tiêu đề", "Mã file gốc"],
                    "rows": [[str(r[4]), str(r[5]), str(r[0]), str(r[3] or "-")] for r in rows],
                },
            },
        ]

    bp = {
        "doc_title": f"Tra cứu ký ức: {query[:60]}",
        "subtitle": f"Neon pgvector + Knowledge Graph + FlashRank · {datetime.date.today().isoformat()}",
        "summary": answer[:500],
        "sections": sections,
        "sources": [],
        "generated_date": datetime.date.today().isoformat(),
    }
    data = build_docx_bytes(bp)
    encrypt_and_save_result(
        session_key,
        "milky_memory_recall.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        data,
        "/tmp/milky_out/encrypted_result.bin",
    )


def handle_memory_graph(task: dict, session_key: bytes) -> None:
    conn = _neon_connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(NULLIF(topic, ''), 'Chung') AS t, COUNT(*), MAX(created_at::date)
                FROM milky_memories
                GROUP BY t
                ORDER BY COUNT(*) DESC;
                """
            )
            topic_stats = cur.fetchall()
            cur.execute(
                """
                SELECT COALESCE(NULLIF(topic, ''), 'Chung'), title, summary, created_at::date
                FROM milky_memories
                ORDER BY created_at DESC
                LIMIT 60;
                """
            )
            recent_items = cur.fetchall()
            cur.execute("SELECT COUNT(*) FROM memory_links;")
            link_count = cur.fetchone()[0]
    finally:
        conn.close()

    sections = [
        {
            "heading": "Tổng quan các cụm chủ đề",
            "table": {
                "headers": ["Chủ đề", "Số ký ức", "Cập nhật gần nhất"],
                "rows": [[str(t), str(c), str(d)] for t, c, d in topic_stats] or [["Trống", "0", "-"]],
            },
        }
    ]
    by_topic = {}
    for t, title_r, sum_r, d in recent_items:
        by_topic.setdefault(t, []).append(f"[{d}] {title_r}: {sum_r[:180]}")
    for t, items in by_topic.items():
        sections.append({"heading": f"Cụm: {t}", "bullets": items[:15]})

    bp = {
        "doc_title": "Bản đồ Đồ thị Tri thức Milky",
        "subtitle": f"Tổng {len(recent_items)} ký ức gần nhất · {link_count} liên kết · {datetime.date.today().isoformat()}",
        "summary": f"Hiện có {len(topic_stats)} cụm chủ đề và {link_count} liên kết ngữ nghĩa trong Neon.",
        "sections": sections,
        "sources": [],
        "generated_date": datetime.date.today().isoformat(),
    }
    data = build_docx_bytes(bp)
    encrypt_and_save_result(
        session_key,
        "milky_knowledge_graph.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        data,
        "/tmp/milky_out/encrypted_result.bin",
    )


def handle_web_agent(task: dict, session_key: bytes) -> None:
    from playwright.sync_api import sync_playwright

    title = str(task.get("title") or "So sánh dữ liệu web")
    query = str(task.get("content") or title).strip()
    urls = [u for u in (task.get("urls") or []) if isinstance(u, str) and u.startswith("http")]

    if not urls and get_gemini_keys():
        url_schema = {
            "type": "OBJECT",
            "properties": {"urls": {"type": "ARRAY", "items": {"type": "STRING"}}},
            "required": ["urls"],
        }
        try:
            r_url = call_gemini_rest({
                "contents": [{"role": "user", "parts": [{"text": f"Đề xuất 2-4 URL trang web/sàn TMĐT/cổng thông tin uy tín (ưu tiên Việt Nam nếu phù hợp) để mở trình duyệt tìm kiếm và so sánh cho yêu cầu: {query}"}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json", "responseSchema": url_schema},
            })
            txt, _ = extract_text_and_sources(r_url)
            urls = [u for u in (_parse_json_response(txt).get("urls") or []) if u.startswith("http")][:4]
        except Exception:
            urls = []
    if not urls:
        urls = [f"https://duckduckgo.com/?q={requests.utils.quote(query)}"]

    action_schema = {
        "type": "OBJECT",
        "properties": {
            "action": {"type": "STRING"},
            "selector": {"type": "STRING"},
            "text_to_type": {"type": "STRING"},
            "items": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING"},
                        "price": {"type": "STRING"},
                        "specs": {"type": "STRING"},
                        "source": {"type": "STRING"},
                        "note": {"type": "STRING"},
                    },
                    "required": ["name"],
                },
            },
        },
        "required": ["action"],
    }

    collected_items = []
    visited_sources = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=BROWSER_HEADERS["User-Agent"],
            viewport={"width": 1280, "height": 800},
            locale="vi-VN",
        )
        page = context.new_page()
        page.route(
            "**/*",
            lambda route: route.abort()
            if route.request.resource_type in ("image", "media", "font")
            else route.continue_(),
        )

        for target_url in urls[:4]:
            try:
                page.goto(target_url, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(1500)
                visited_sources.append({"title": page.title() or target_url, "url": target_url})

                for _step in range(4):
                    dom_info = page.evaluate(
                        """() => {
                            const inputs = Array.from(document.querySelectorAll('input[type="text"], input[type="search"], input:not([type])'))
                                .slice(0, 6).map(el => ({tag: 'input', placeholder: el.placeholder || '', name: el.name || '', id: el.id ? '#' + el.id : ''}));
                            const buttons = Array.from(document.querySelectorAll('button, a'))
                                .filter(el => (el.innerText || '').trim().length > 1)
                                .slice(0, 15).map(el => ({tag: el.tagName.toLowerCase(), text: el.innerText.trim().slice(0, 50)}));
                            const text = (document.body ? document.body.innerText : '').slice(0, 5000);
                            return {url: location.href, title: document.title, inputs, buttons, text};
                        }"""
                    )
                    prompt = (
                        f"Mục tiêu người dùng: {query}\n"
                        f"Trang hiện tại: {dom_info['url']} ({dom_info['title']})\n"
                        f"Ô nhập liệu: {json.dumps(dom_info['inputs'], ensure_ascii=False)}\n"
                        f"Nút/Link nổi bật: {json.dumps(dom_info['buttons'], ensure_ascii=False)}\n"
                        f"Nội dung trang:\n{dom_info['text']}\n\n"
                        "Chọn 1 hành động tiếp theo: 'type_and_enter' (nếu cần gõ từ khóa vào ô tìm kiếm), "
                        "'scroll_down' (nếu cần tải thêm), 'extract_done' (nếu đã thấy dữ liệu/sản phẩm để trích xuất vào items và chuyển trang tiếp). "
                        "Chỉ trích xuất số liệu/giá có thật trên trang."
                    )
                    resp = call_gemini_rest({
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json", "responseSchema": action_schema},
                    })
                    act_txt, _ = extract_text_and_sources(resp)
                    decision = _parse_json_response(act_txt)
                    for it in (decision.get("items") or []):
                        if not it.get("source"):
                            it["source"] = dom_info["url"]
                        collected_items.append(it)

                    act = decision.get("action", "extract_done")
                    if act == "type_and_enter" and decision.get("text_to_type"):
                        sel = decision.get("selector") or "input[type='search'], input[type='text'], input"
                        loc = page.locator(sel).first
                        loc.fill(decision["text_to_type"], timeout=5000)
                        loc.press("Enter")
                        page.wait_for_timeout(2000)
                    elif act == "scroll_down":
                        page.mouse.wheel(0, 1400)
                        page.wait_for_timeout(1500)
                    else:
                        break
            except Exception:
                continue
        browser.close()

    rows = [
        [
            it.get("name", ""),
            it.get("price", "-"),
            it.get("specs", "-"),
            it.get("note", "-"),
            it.get("source", "-"),
        ]
        for it in collected_items[:40]
    ]
    if not rows:
        rows = [["Không trích xuất được bảng tự động (trang chặn bot hoặc cần đăng nhập)", "-", "-", "-", urls[0]]]

    bp = {
        "doc_title": f"So sánh tự động: {title}",
        "subtitle": f"Playwright Web Agent · {datetime.date.today().isoformat()}",
        "summary": f"Đã tự động duyệt {len(visited_sources)} nguồn và gom được {len(collected_items)} mục theo tiêu chí: {query[:200]}.",
        "sections": [
            {
                "heading": "Bảng tổng hợp & so sánh",
                "table": {
                    "headers": ["Tên / Mục", "Giá / Giá trị", "Thông số chính", "Ghi chú", "Nguồn"],
                    "rows": rows,
                },
            }
        ],
        "sources": visited_sources,
        "generated_date": datetime.date.today().isoformat(),
    }
    data = build_xlsx_bytes(bp)
    encrypt_and_save_result(
        session_key,
        "milky_web_comparison.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        data,
        "/tmp/milky_out/encrypted_result.bin",
    )


def handle_transcribe_media(task: dict, session_key: bytes) -> None:
    import subprocess
    from faster_whisper import WhisperModel

    title = str(task.get("title") or "Bóc băng & Tóm tắt")
    prompt_note = str(task.get("content") or "").strip()
    file_name = str(task.get("file_name") or "").strip()
    file_b64 = str(task.get("file_b64") or "").strip()
    urls = [u for u in (task.get("urls") or []) if isinstance(u, str) and u.startswith("http")]

    work_dir = "/tmp/milky_media"
    os.makedirs(work_dir, exist_ok=True)
    in_path = ""
    file_ref = ""

    if file_b64 and file_name:
        raw_bytes = base64.b64decode(file_b64)
        in_path = os.path.join(work_dir, os.path.basename(file_name))
        with open(in_path, "wb") as f:
            f.write(raw_bytes)
        file_ref = upload_to_discord_vault(file_name, raw_bytes)
    elif urls:
        out_tmpl = os.path.join(work_dir, "downloaded.%(ext)s")
        subprocess.run(
            ["yt-dlp", "-x", "--audio-format", "mp3", "-o", out_tmpl, urls[0]],
            check=True,
            timeout=300,
        )
        for fn in os.listdir(work_dir):
            if fn.startswith("downloaded."):
                in_path = os.path.join(work_dir, fn)
                break

    if not in_path or not os.path.exists(in_path):
        raise ValueError("Không có file ghi âm/video hoặc URL hợp lệ để bóc băng.")

    wav_path = os.path.join(work_dir, "norm_16k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", in_path, "-ac", "1", "-ar", "16000", wav_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=300,
    )

    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    segments, info = model.transcribe(wav_path, vad_filter=True, beam_size=5)
    transcript_lines = []
    for seg in segments:
        mm, ss = divmod(int(seg.start), 60)
        hh, mm = divmod(mm, 60)
        ts = f"{hh:02d}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}"
        txt = (seg.text or "").strip()
        if txt:
            transcript_lines.append(f"[{ts}] {txt}")

    full_transcript = "\n".join(transcript_lines)
    if not full_transcript:
        full_transcript = "(Không phát hiện giọng nói rõ ràng trong file.)"

    summary_text = full_transcript[:2000]
    if get_gemini_keys():
        resp = call_gemini_rest({
            "contents": [{
                "role": "user",
                "parts": [{
                    "text": (
                        f"Ngôn ngữ nhận diện: {getattr(info, 'language', 'vi')}. Yêu cầu bổ sung: {prompt_note}\n"
                        "Hãy tóm tắt bản bóc băng cuộc họp/bài giảng dưới đây thành:\n"
                        "1. Tóm tắt tổng quan\n2. Các ý chính theo dòng thời gian\n3. Việc cần làm / Kết luận quan trọng\n\n"
                        f"BẢN BÓC BĂNG:\n{full_transcript[:35000]}"
                    )
                }],
            }],
            "generationConfig": {"temperature": 0.25},
        }, heavy=True)
        summary_text, _ = extract_text_and_sources(resp)

    # Auto-save vào Neon Knowledge Graph nếu đã cấu hình
    if os.environ.get("MILKY_NEON_DB_URL", "").strip():
        try:
            vec = embed_text_768(f"{title}\n{summary_text}", task_type="RETRIEVAL_DOCUMENT")
            vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
            conn = _neon_connect()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO milky_memories (title, summary, content, file_ref, topic, entities, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::vector);
                    """,
                    (title, summary_text[:400], f"{summary_text}\n\n--- TRANSCRIPT ---\n{full_transcript}"[:20000], file_ref, "Ghi âm & Video", "[]", vec_str),
                )
            conn.commit()
            conn.close()
        except Exception:
            pass

    bp = {
        "doc_title": f"Bóc băng & Tóm tắt: {title}",
        "subtitle": f"Faster-Whisper ({getattr(info, 'language', 'auto')}) + Gemini · {datetime.date.today().isoformat()}",
        "summary": summary_text[:600],
        "sections": [
            {"heading": "Tóm tắt & Ý chính", "paragraphs": [summary_text]},
            {"heading": "Toàn bộ lời thoại theo mốc thời gian", "paragraphs": transcript_lines[:250]},
        ],
        "sources": [{"title": urls[0], "url": urls[0]}] if urls else [],
        "generated_date": datetime.date.today().isoformat(),
    }
    data = build_docx_bytes(bp)
    encrypt_and_save_result(
        session_key,
        "milky_transcript_summary.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        data,
        "/tmp/milky_out/encrypted_result.bin",
    )


def cleanup_old_vault_files(months: int = 14) -> dict:
    months = max(1, int(months))
    conn = _neon_connect()
    deleted_count = 0
    failed_count = 0
    checked_count = 0
    deleted_titles = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, title, file_ref, created_at::date
                FROM milky_memories
                WHERE created_at < NOW() - (%s || ' months')::interval
                  AND file_ref LIKE 'discord:%%';
                """,
                (str(months),),
            )
            expired_rows = cur.fetchall()
            checked_count = len(expired_rows)
            for row_id, title_r, fref_r, created_r in expired_rows:
                ok = delete_from_discord_vault(str(fref_r))
                if ok:
                    cur.execute(
                        "UPDATE milky_memories SET file_ref = '' WHERE id = %s;",
                        (row_id,),
                    )
                    deleted_count += 1
                    deleted_titles.append(f"[{created_r}] {title_r}")
                    time.sleep(0.35)
                else:
                    failed_count += 1
        conn.commit()
    finally:
        conn.close()
    return {
        "months": months,
        "checked": checked_count,
        "deleted": deleted_count,
        "failed": failed_count,
        "titles": deleted_titles,
    }


def handle_cleanup_old_files(task: dict, session_key: bytes) -> None:
    months = int(task.get("months") or 14)
    res = cleanup_old_vault_files(months=months)
    summary = (
        f"Đã kiểm tra {res['checked']} file quá {res['months']} tháng: "
        f"xóa thành công {res['deleted']} file trên Discord (giữ lại tóm tắt trên Neon), "
        f"lỗi {res['failed']}."
    )
    bp = {
        "doc_title": f"Dọn dẹp kho file quá {res['months']} tháng",
        "subtitle": f"Discord Vault + Neon · {datetime.date.today().isoformat()}",
        "summary": summary,
        "sections": [
            {
                "heading": "Danh sách file đã dọn",
                "bullets": res["titles"][:50] or ["Không có file nào quá hạn."],
            }
        ],
        "sources": [],
        "generated_date": datetime.date.today().isoformat(),
    }
    data = build_docx_bytes(bp)
    encrypt_and_save_result(
        session_key,
        "milky_vault_cleanup.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        data,
        "/tmp/milky_out/encrypted_result.bin",
    )


def run_task(task: dict, session_key: bytes) -> None:
    task_type = task.get("type", "ping")
    out_path = "/tmp/milky_out/encrypted_result.bin"

    if task_type == "memory_save":
        handle_memory_save(task, session_key)
        print("[MilkyWorker] Saved to Neon pgvector.")
        return

    if task_type == "memory_search":
        handle_memory_search(task, session_key)
        print("[MilkyWorker] Searched Neon pgvector.")
        return

    if task_type == "cleanup_old_files":
        handle_cleanup_old_files(task, session_key)
        print("[MilkyWorker] Cleaned up expired vault files.")
        return

    if task_type == "memory_graph":
        handle_memory_graph(task, session_key)
        print("[MilkyWorker] Exported Knowledge Graph.")
        return

    if task_type in ("web_agent", "web_shop_compare"):
        handle_web_agent(task, session_key)
        print("[MilkyWorker] Completed Playwright web agent.")
        return

    media_exts = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".mp4", ".mkv", ".webm", ".mov")
    fn_lower = str(task.get("file_name") or "").lower()
    if task_type == "transcribe_media" or fn_lower.endswith(media_exts):
        handle_transcribe_media(task, session_key)
        print("[MilkyWorker] Transcribed media with Faster-Whisper.")
        return

    if task_type == "ping":
        print("[MilkyWorker] E2E decrypt OK (ping task).")
        return

    if get_gemini_keys():
        blueprint = research_and_structure(task)
    else:
        title = str(task.get("title") or "Báo cáo Milky")
        content = str(task.get("content") or title)
        blueprint = {
            "doc_title": title,
            "subtitle": "Chưa cấu hình Gemini Key trên GitHub Secrets",
            "summary": content,
            "sections": [{"heading": "Nội dung", "paragraphs": [content]}],
            "sources": [],
            "generated_date": datetime.date.today().isoformat(),
        }

    if task_type == "export_pdf":
        data = build_pdf_bytes(blueprint)
        encrypt_and_save_result(session_key, "milky_report.pdf", "application/pdf", data, out_path)
    elif task_type == "export_xlsx":
        data = build_xlsx_bytes(blueprint)
        encrypt_and_save_result(
            session_key,
            "milky_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            data,
            out_path,
        )
    elif task_type == "export_pptx":
        data = build_pptx_bytes(blueprint)
        encrypt_and_save_result(
            session_key,
            "milky_slides.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            data,
            out_path,
        )
    else:
        data = build_docx_bytes(blueprint)
        encrypt_and_save_result(
            session_key,
            "milky_report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            data,
            out_path,
        )

    print(f"[MilkyWorker] Encrypted result ready for {task_type}.")


def main() -> None:
    if "--cleanup-old-files" in sys.argv:
        months = int(os.environ.get("CLEANUP_MONTHS", "14") or "14")
        res = cleanup_old_vault_files(months=months)
        print(
            f"[MilkyWorker] Cleanup >={res['months']}m: "
            f"checked={res['checked']}, deleted={res['deleted']}, failed={res['failed']}"
        )
        return
    try:
        task, session_key = decrypt_envelope()
        run_task(task, session_key)
    except Exception as exc:
        msg = str(exc)
        for sec_name in (
            "MILKY_X25519_PRIV_KEY",
            "Milky_gemini_key_1",
            "MILKY_GEMINI_KEY_1_ALT",
            "Milky_gemini_key_2",
            "MILKY_GEMINI_KEY_2_ALT",
            "GEMINI_API_KEY",
            "MILKY_BLOB_RELAY_TOKEN",
            "MILKY_NEON_DB_URL",
            "MILKY_DISCORD_WEBHOOK_URL",
        ):
            sec_val = os.environ.get(sec_name, "").strip()
            if sec_val and sec_val in msg:
                msg = msg.replace(sec_val, "***")
        print(f"[MilkyWorker] Error: {type(exc).__name__}: {msg[:300]}")
        raise


if __name__ == "__main__":
    main()
