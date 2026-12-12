import gradio as gr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

with open("hafez.txt", "r", encoding="utf-8") as f:
    content = f.read()

# build poems and chunks with poem index
poems = [p.strip() for p in content.split("---") if p.strip()]
chunks = []
chunk_to_poem = []  # tracks which poem each chunk belongs to

for poem_idx, poem in enumerate(poems):
    for line in poem.split("\n"):
        line = line.strip()
        if line:
            chunks.append(line)
            chunk_to_poem.append(poem_idx)

SYNONYM_GROUPS = [
    {"شراب", "باده", "می", "صهبا", "مِی", "خمر", "جام", "ساغر"},
    {"یار", "معشوق", "دوست", "حبیب", "دلبر", "جانان", "محبوب"},
    {"دل", "قلب", "جان", "روح", "سینه"},
    {"چشم", "دیده", "نظر", "نگاه", "چشمان"},
    {"شب", "شام", "تاریکی", "ظلمت", "لیل"},
    {"عشق", "مهر", "محبت", "وداد", "الفت"},
    {"ساقی", "پیر", "مغان", "میفروش"},
    {"رخ", "چهره", "رو", "وجه", "جمال", "حسن"},
    {"زلف", "موی", "گیسو", "کاکل"},
    {"باد", "نسیم", "صبا", "هوا"},
    {"آتش", "شعله", "آذر", "سوز"},
    {"اشک", "گریه", "سرشک", "آب دیده"},
    {"هجر", "فراق", "جدایی", "دوری"},
    {"وصل", "وصال", "پیوند", "ملاقات"},
    {"جهان", "دنیا", "عالم", "گیتی", "روزگار"},
    {"گل", "ورد", "شکوفه", "لاله"},
    {"بلبل", "هزار", "عندلیب"},
    {"خورشید", "آفتاب", "شمس", "مهر"},
    {"درد", "غم", "اندوه", "حزن", "ملال"},
    {"لب", "دهان", "لعل", "دهن"},
]

def expand_query(word):
    for group in SYNONYM_GROUPS:
        if word in group:
            return group
    return {word}

def is_wine_mey(chunk):
    if "می‌" in chunk:
        return False
    if re.search(r'\bمی\b', chunk):
        return True
    return False

def search(query_word):
    if not query_word.strip():
        return "<p style='color:#666;text-align:center;padding:40px'>یک کلمه جستجو کنید</p>"

    expanded = expand_query(query_word.strip())
    query_embedding = model.encode(query_word.strip())

    results = []
    for idx, chunk in enumerate(chunks):
        match = False
        matched_word = ""
        for word in expanded:
            if word == "می":
                if is_wine_mey(chunk):
                    match = True
                    matched_word = word
                    break
            else:
                if word in chunk:
                    match = True
                    matched_word = word
                    break
        if match:
            chunk_embedding = model.encode(chunk)
            score = cosine_similarity([query_embedding], [chunk_embedding])[0][0]
            poem_idx = chunk_to_poem[idx]
            results.append((chunk, score, matched_word, poem_idx))

    results.sort(key=lambda x: x[1], reverse=True)

    synonyms_html = "".join([
        f"<span style='background:rgba(212,175,55,0.15);color:#d4af37;border:1px solid rgba(212,175,55,0.3);padding:4px 12px;border-radius:20px;margin:3px;display:inline-block;font-size:13px'>{w}</span>"
        for w in expanded
    ])

    html = f"""
    <div style='font-family:Tahoma,Arial;direction:rtl;padding:10px'>
        <div style='background:rgba(212,175,55,0.08);border:1px solid rgba(212,175,55,0.2);padding:16px 20px;border-radius:16px;margin-bottom:20px'>
            <p style='margin:0 0 10px;color:#e0e0e0;font-size:15px'>🔍 جستجو برای: <strong style='color:#d4af37'>{query_word}</strong></p>
            <p style='margin:0 0 10px;color:#aaa;font-size:13px'>مترادف‌ها: {synonyms_html}</p>
            <p style='margin:0;color:#aaa;font-size:13px'>✦ <strong style='color:#d4af37'>{len(results)}</strong> بیت یافت شد</p>
        </div>
    """

    for i, (chunk, score, matched_word, poem_idx) in enumerate(results[:20]):
        if score > 0.7:
            score_color = "#4caf50"
            score_label = "عالی"
        elif score > 0.5:
            score_color = "#d4af37"
            score_label = "خوب"
        else:
            score_color = "#888"
            score_label = "متوسط"

        # full poem lines
        full_poem_lines = poems[poem_idx].split("\n")
        full_poem_lines = [l.strip() for l in full_poem_lines if l.strip()]
        full_poem_html = "<br>".join(full_poem_lines)

        html += f"""
        <div style='background:#1e1e2e;border:1px solid rgba(212,175,55,0.15);border-radius:16px;padding:18px 20px;margin-bottom:12px'>
            <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px'>
                <div style='display:flex;gap:8px;flex-wrap:wrap'>
                    <span style='background:rgba(212,175,55,0.1);color:#d4af37;border:1px solid rgba(212,175,55,0.2);padding:3px 12px;border-radius:20px;font-size:12px'>✦ {matched_word}</span>
                    <span style='background:rgba(255,255,255,0.05);color:#888;padding:3px 12px;border-radius:20px;font-size:12px'>بیت {i+1}</span>
                </div>
                <span style='color:{score_color};border:1px solid {score_color};padding:3px 12px;border-radius:20px;font-size:12px'>{score_label} {score:.2f}</span>
            </div>

            <p style='margin:0 0 14px;font-size:17px;color:#e8e8e8;line-height:2;text-align:right'>{chunk}</p>

            <details style='cursor:pointer'>
                <summary style='color:#d4af37;font-size:13px;list-style:none;outline:none;cursor:pointer;opacity:0.8'>
                    ✦سفر به این شعر
                </summary>
                <div style='margin-top:14px;padding:16px;background:#13131f;border-radius:12px;border:1px solid rgba(212,175,55,0.1)'>
                    <p style='margin:0;font-size:15px;color:#ccc;line-height:2.2;text-align:right'>{full_poem_html}</p>
                </div>
            </details>
        </div>
        """

    html += "</div>"
    return html

css = """
* { box-sizing: border-box; }
body, .gradio-container {
    background: #0f0f1a !important;
    font-family: Tahoma, Arial, sans-serif !important;
}
.gradio-container {
    max-width: 900px !important;
    margin: 0 auto !important;
}
input, textarea {
    background: #1e1e2e !important;
    border: 1px solid rgba(212,175,55,0.3) !important;
    color: #e0e0e0 !important;
    border-radius: 12px !important;
    font-family: Tahoma !important;
    font-size: 15px !important;
}
input:focus, textarea:focus {
    border-color: #d4af37 !important;
    box-shadow: 0 0 0 2px rgba(212,175,55,0.1) !important;
}
button.primary {
    background: linear-gradient(135deg, #d4af37, #c49a2a) !important;
    border: none !important;
    border-radius: 12px !important;
    color: #0f0f1a !important;
    font-weight: bold !important;
    font-size: 15px !important;
}
label { color: #aaa !important; font-family: Tahoma !important; }
details summary::-webkit-details-marker { display: none; }
"""

with gr.Blocks(css=css, title="حافظ‌یاب") as app:
    gr.HTML("""
    <div style='text-align:center;padding:40px 20px 24px;direction:rtl'>
        <div style='font-size:36px;margin-bottom:12px'>🌹</div>
        <h1 style='color:#d4af37;font-family:Tahoma;font-size:32px;margin:0;font-weight:300;letter-spacing:2px'>حافظ‌یاب</h1>
        <p style='color:#666;font-size:14px;margin-top:10px'>جستجوی هوشمند در اشعار حافظ</p>
        <div style='width:60px;height:1px;background:linear-gradient(90deg,transparent,#d4af37,transparent);margin:16px auto'></div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=4):
            query = gr.Textbox(
                placeholder="ساقی، شراب، دل، عشق، یار ...",
                label="جستجو",
                rtl=True
            )
        with gr.Column(scale=1, min_width=100):
            btn = gr.Button("جستجو ✦", variant="primary")

    output = gr.HTML()
    btn.click(fn=search, inputs=query, outputs=output)
    query.submit(fn=search, inputs=query, outputs=output)

app.launch()