"""课程知识库问答（RAG）：提问 -> 检索相关笔记片段 -> 带出处回答。

启动：python3 app.py，打开 http://127.0.0.1:8002/
把自己的笔记放进 data/ 目录（.md/.txt），重启即纳入知识库。
"""
import glob, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from src.retriever import chunk_text, TfidfRetriever

chunks = []
for path in sorted(glob.glob("data/*.md") + glob.glob("data/*.txt")):
    chunks += chunk_text(open(path, encoding="utf-8").read())
retriever = TfidfRetriever(chunks)
HTML = open("src/index.html", encoding="utf-8").read()


def answer(question):
    hits = retriever.search(question, top_k=3)
    if not hits:
        return {"answer": "知识库里没有找到相关内容，换个问法试试。",
                "sources": []}
    # 抽取式回答：拼接最相关片段；接大模型 API 时改为生成式回答
    text = " ".join(h["chunk"] for h in hits[:2])
    return {"answer": text, "sources": hits}


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        q = parse_qs(urlparse(self.path).query)
        if "q" in q:
            body = json.dumps(answer(q["q"][0]), ensure_ascii=False).encode()
            ctype = "application/json; charset=utf-8"
        else:
            body, ctype = HTML.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"已启动，端口 8002，知识库片段 {len(chunks)} 个")
    ThreadingHTTPServer(("0.0.0.0", 8002), H).serve_forever()
