from google import genai

client = genai.Client()

with open("note.txt", encoding="utf-8") as f:
    note = f.read()

question = input("質問: ")

prompt = f"""次のメモだけをもとに答えてください。
メモに書いていないことは「わかりません」と答えてください。

メモ:
{note}

質問: {question}
"""

interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=prompt
)
print(interaction.output_text)
