import math
from google import genai

client = genai.Client()
TOP_K = 2  # 検索で選ぶ数

# (質問, 見つけてほしいメモの言葉, 回答に入ってほしい言葉)
tests = [
    ("好きな食べ物は？", "寿司", "寿司"),
    ("どんな運動をしている？", "ダンス", "ダンス"),
    ("RAGとAIは関係している？", "RAG", None),
    ("プログラミング言語で好きな言語は？", "Python", "Python"),
    ("誕生日はいつ？", None, "分かりません"),
]

def embed(text):
    result = client.models.embed_content(model="gemini-embedding-2", contents=text)
    return result.embeddings[0].values

def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a))
    size_b = math.sqrt(sum(y * y for y in b))
    return dot / (size_a * size_b)

def mark(word, text):
    if word is None:
        return "-（対象外か目で確認）"
    return "○" if word in text else "×"

with open("note.txt", encoding="utf-8") as f:
    chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]

# メモの埋め込みは最初に1回だけ作る
vectors = [embed(f"title: none | text: {c}") for c in chunks]

for question, chunk_word, answer_word in tests:
    q = embed(f"task: question answering | query: {question}")
    scored = sorted(
        ((similarity(q, v), c) for c, v in zip(chunks, vectors)), reverse=True
    )
    context = "\n".join(c for score, c in scored[:TOP_K])

    prompt = f"""次のメモをもとに答えてください。
直接書かれていなくても、推測できる場合は「推測ですが」と付けて答えてください。
手がかりがまったくない場合は「分かりません」と答えてください。

メモ:
{context}

質問: {question}
"""
    answer = client.interactions.create(
        model="gemini-3.5-flash-lite", input=prompt
    ).output_text

    print("質問:", question)
    print("回答:", answer)
    print("検索:", mark(chunk_word, context), " 回答:", mark(answer_word, answer))
    for score, c in scored:
        print("   ", round(score, 3), c)
    print()