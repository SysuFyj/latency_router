
from OpenAIClient import RemoteOpenAIClient

cli = RemoteOpenAIClient(model="starlight/DeepSeek-R1-671B", temperature=0.2, max_tokens=256)

# 非流式
text = cli.chat([
    {"role":"system","content":"You are a helpful assistant."},
    {"role":"user","content":"Give me one fun fact about Singapore."}
])
print("non-stream:", text)

# 流式
print("stream:", end=" ")
for delta in cli.chat([
    {"role":"system","content":"You are a helpful assistant."},
    {"role":"user","content":"Write 1 sentence about large language models."}
], stream=True):
    print(delta, end="")
print()

# Embedding
# vecs = cli.embed(["routing llm", "graph bfs"])
# print("emb dims:", len(vecs), len(vecs[0]))
