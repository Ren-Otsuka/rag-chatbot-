with open("note.txt", encoding="utf-8") as f:
    note = f.read()

chunks = note.split("\n\n")

for i, chunk in enumerate(chunks):
    print(i, "：", chunk)