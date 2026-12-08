import math
from google import genai

client = genai.Client()

# 文章を数値の列に変える
def embed(text):
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text
    )
    return result.embeddings[0].values

# 2つの数値の列の「向きの近さ」を計算する（コサイン類似度）
def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a))
    size_b = math.sqrt(sum(y * y for y in b))
    return dot / (size_a * size_b)

with open("note.txt", encoding="utf-8") as f:
    note = f.read()

chunks = note.split("\n\n")

question = input("質問: ")
question_vector = embed(question)

# 全部のチャンクに点数を付ける
scored = []
for chunk in chunks:
    score = similarity(question_vector, embed(chunk))
    scored.append((score, chunk))

# 点数が高い順に並べて、上の2つを選ぶ
scored.sort(reverse=True)
top = scored[:2]

context = "\n".join(chunk for score, chunk in top)

prompt = f"""次のメモだけをもとに答えてください。
直接書かれていなくても、推測できる場合は「推測ですが」を付けて答えてください。手がかりが全くない場合は
「分かりません」と答えてください。

メモ:
{context}

質問: {question}
"""

interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=prompt
)
print("回答:", interaction.output_text)

print("--- 参考にしたメモ ---")
for score, chunk in top:
    print(round(score, 3), chunk)